# Next task: QLoRA trainer for Mistral 5 NemoChonk (preview) on 6x RTX 3090

Written 2026-12-18. Reference implementation: vLLM fork github.com/mistral/Mistral5-NemoChonk-Preview
(commit 16916ca, 2026-12-17), package `vllm/models/nemotron_shortcut/`; config remap in
`vllm/transformers_utils/configs/mistral.py` (`_remap_mistral_large_5`-style code around lines 500-700).

Owner decisions (2026-12-18): base frozen; plain LoRA on **attention, GDP mixers (incl. the `w_beta` /
`w_decay` gate projections), shared experts, the dense MLPs and the latent MoE projections
(`routed_expert_down_proj` / `routed_expert_up_proj`)**; no LoRA on routed experts, router, indexer, embedding
or output head. Start with every target on; if it does not fit, drop targets one at a time during fitting
(each target group is a config switch).

## The model (from params.json + the fork)

72 sublayers, pattern `M-M-M*EMEMEM*EMEMEMEM*...EMEM-M-` (32 `M`, 8 `*`, 28 `E`, 4 `-`), hidden 3072,
vocab 262144 (tekken v15, untied head), ~105B total / ~10-11B active.

| char | block | trainable (LoRA) | frozen |
|---|---|---|---|
| `M` | Gated DeltaProduct mixer: 24 heads, qk 128 / v 64, 3 Householder steps, conv1d k=4 + SiLU, decay `exp(-exp(A_log) * softplus(a + dt_bias))`, beta = sigmoid(b), l2-normed q/k, mamba2-style output gate + `o_norm` | wq wk wv w_beta w_decay wo_gate wo | A_log dt_bias conv o_norm |
| `*` | SDSA: 16 q heads, 1 kv head, head_dim 256, **no RoPE**; DSA indexer (4 heads x 128, top-2048, own index per layer: sharing `full`) | wq wk wv wo | whole indexer |
| `E` | "shortcut" MoE fused with the next mixer (`ShortcutMoELayer`): the routed branch reads the block input **before** the mixer writes; the shared expert reads after | shared_experts w1 w2, routed_expert_down_proj / up_proj | gate, router_biases, latent norm, 512 routed experts (MXFP4) |
| `-` | dense squared-ReLU MLP (tanh clamp 16) | ffn w1 w2 | |

Wide residual: 3 streams; each branch reads `norm(sigmoid(read_logit) @ streams)` and writes
`streams * (1 - 0.1*sigmoid(-retention_logit)) + 2*sigmoid(write_logit) * update`
(`NemotronShortcutWideResidualConnection`, model.py:247). Final read `wide_residual_readout`. Plain torch.

MoE routing: sigmoid scores + load-balancing bias for selection, normalized, x3.16 (`routed_scale`),
top-10 of 512, experts work in a 768-dim latent (`routed_expert_down_proj` 3072->768 + RMSNorm,
experts 768->4096->768 squared ReLU, `routed_expert_up_proj` back). Router reference: `torch_route` in
tests/models/nemotron_shortcut/moe/test_router.py.

Drop for text training: vision encoder, patch merger, MTP layers.

## Weights

- Trunk: FP8 E4M3, block 1x32, UE8M0 scales (`qscale_weight`) = MXFP8. **Upcast to bf16 is exact.**
- Routed experts: packed MXFP4 (`PackMxfp4RoutedExperts`), and the model was trained with MXFP4 fake-quant
  (`experts_fake_quant: mxfp4`), so these ARE the weights. **Keep them packed; never requantize to NF4**
  (same size, extra error, and bnb has no grouped-expert path anyway).
- Converter (new `convert_nemochonk.py`): bf16 trunk + untouched MXFP4 experts, drop vision/MTP, keep the
  Mistral names (no HF config exists).

Memory per GPU (FSDP2, 6 ranks): experts ~49.6 GB + trunk bf16 ~18 GB + embed/head 3.2 GB ≈ 71 GB / 6 ≈
**~12 GB**, plus LoRA + Adam (small), activations (hidden 3072 x 3 streams, per-layer checkpointing) and
the unsharded layer being computed (an `E` block is ~1.7 GB of MXFP4 when gathered).

## The hardware problem

The fork runs **only on Blackwell** (SM100: NVFP4/MXFP8 experts raise `require SM100 or newer`, GDP/SDSA run
on FlashInfer/NVRTC kernels). It cannot serve as a GPU reference on 3090s. Verification plan:

1. Per-module CPU tests against the fork's own torch references: GDP `_step` (test_gdp_kernels.py:65),
   `torch_route`, `ref_gnorm` / `ref_relu2` (test_resid_quant.py), SDSA reference in
   `SdsaFixture.check` (sdsa/test_sdsa_backend.py:324).
2. End to end on the real weights: loss on held-out prose/chat must be low (a wiring bug gives loss ~8+),
   and greedy generation must be coherent.
3. **GPU reference: upstream llama.cpp** (arch `nemochonk`, src/models/nemochonk.cpp + conversion/nemochonk.py,
   present at 87a9305, 2026-12-18). Its converter reads the Mistral-native folder (params.json, dequantizes
   `qscale_weight` trunks) and writes the experts as native GGUF MXFP4 (lossless). It runs on the 3090s:
   compare per-token logprobs of our forward against llama-perplexity / llama-server on the same text
   (expect the usual ~1e-2 drift seen with Gemma 4; llama.cpp folds the residual write/retention into a
   stream-mix matrix, so compare outputs, not internals).

## Kernels needed on Ampere (all with backward)

| piece | plan |
|---|---|
| GDP mixer | `fla` (flash-linear-attention) `chunk_gated_delta_product`: same recurrence as `_step` (decay once per token, then `num_householder` delta updates with l2-normed keys, scale 1/sqrt(K)), Triton, cu_seqlens for packed docs. Verify against `_step` on CPU/GPU. |
| conv1d | `causal-conv1d` package or torch `F.conv1d` with per-doc padding (packed rows must not leak). |
| SDSA | indexer under `no_grad` (frozen, top-k is discrete) in bf16 (the fork quantizes the indexer to fp8: selection may differ at ties; accept). Attention over the selected keys with gradient: v1 = dense masked attention (exact; rows <= 2048 tokens are plain causal), v2 = gather-based sparse kernel if the 8 layers are too slow at 8k. |
| routed experts | frozen MXFP4: forward and input-gradient only (no weight grad). v1 = unpack only the experts that the batch routes to into bf16 + torch grouped mm; v2 = fused Triton MXFP4 grouped GEMM if the profiler says so. |
| LoRA | plain bf16 LoRA on bf16 frozen trunk weights (no bnb needed: the trunk fits in bf16). |

## Phases

1. Converter + CPU model on a tiny random config (same block types) + per-module tests vs the fork refs.
2. Load real weights on 6x3090, eval loss + greedy generation (forward only). Go/no-go.
3. Training: LoRA injection, FSDP2, gradient checkpointing, reuse `micro_engram.train` loop/data/loss
   (vocab-parallel head + chunked loss apply as is). Profile one step.
4. Kernel v2s only where the profiler points.
5. Export: merge LoRA into the bf16 trunk, write a Mistral-native folder (bf16 trunk without `qscale_weight`,
   original MXFP4 experts byte-for-byte, original params.json/tekken.json) -> llama.cpp's converter -> GGUF.
   Check that the converter takes a bf16 trunk with no qscale tensors (line ~108 only dequantizes when one is
   present). Optional: MXFP8 re-quant of the trunk for the Blackwell vLLM fork.

## Open questions for the owner

- Chat format: use mistral-common's tekken template (the `chat_template.jinja` next to the files is a
  Llama 3 template, probably unrelated).
- Serving: llama.cpp (upstream support confirmed 2026-12-18).
