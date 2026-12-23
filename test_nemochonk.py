"""
NemoChonk (Mistral 5 preview) model, CPU tests:  python test_nemochonk.py [/path/to/checkpoint]

References are ports of the vLLM fork's own (github.com/mistral/Mistral5-NemoChonk-Preview):
GDP `_step` (tests/models/nemotron_shortcut/test_gdp_kernels.py), `sigmoid_bias_routing` and
`clamped_relu2` (vllm/models/mistral/mistral_large5/nvidia/moe.py), `WideResidualConnection.write`
(wide_residual.py), `dequantize_fp8_weight_to_bf16` (model.py). The checkpoint path (default:
the folder holding this repo's untracked params.json) adds a name check against the real index:
every checkpoint tensor must land on a parameter of the full-size model (built on `meta`).
"""
import copy
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.checkpoint import (  # noqa: E402
    ckpt_to_module, load_checkpoint, module_to_ckpt, save_checkpoint, sublayer_to_block)
from micro_engram.nemochonk.config import NemoChonkConfig, parse_pattern  # noqa: E402
from micro_engram.nemochonk.gdp import (  # noqa: E402
    causal_conv_silu, delta_rule_recurrent, doc_starts_from_positions, expand_householder, gdp_recurrent)
from micro_engram.nemochonk.lora import GROUPS, add_lora, lora_targets  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk, WideConnection, clamped_relu2  # noqa: E402
from micro_engram.nemochonk.quant import (  # noqa: E402
    E2M1, dequant_fp8_block, dequant_mxfp4, mxfp4_linear, quant_mxfp4)
from micro_engram.nemochonk.testing import assert_close, init_random, tiny_params  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))


def check_close(name, a, b, tol):
    RESULTS.append(assert_close(name, a, b, tol))


# ---------------------------------------------------------------- vLLM reference ports
def vllm_gdp_step(A_log, dt_bias, R, K, state, q, k, v, a, b):
    """test_gdp_kernels.py `_step`: state [rows, heads, V, K]; k [rows, R, heads, K]."""
    def norm(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    decay = (-A_log.exp() * F.softplus(a.float() + dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(R):
        key = norm(k[:, j])
        residual = v[:, j].float() - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].float().sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * norm(q)[:, :, None]).sum(-1) / K ** 0.5


def vllm_routing(logits, bias, top_k, routed_scale, space="score"):
    logits = logits.float()
    scores = torch.sigmoid(logits)
    keys = logits + bias if space == "logit" else scores + bias
    ids = torch.topk(keys, k=top_k, dim=-1).indices
    w = scores.gather(1, ids)
    return w / w.sum(dim=-1, keepdim=True) * routed_scale, ids


def vllm_wide_write(streams, update, write_logit, retention_logit, max_forget):
    residuals = streams  # [T, S, D]
    write = (2 * torch.sigmoid(write_logit.float())).to(residuals.dtype).view(-1, 1)
    retention = (1 - max_forget * torch.sigmoid(-retention_logit.float())).to(residuals.dtype).view(-1, 1)
    return torch.addcmul(residuals * retention, update.to(residuals.dtype).unsqueeze(-2), write)


def vllm_dequant_fp8(weight, scale):
    scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32) if scale.dtype == torch.uint8 else scale.float()
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


# ---------------------------------------------------------------- tests
def test_pattern():
    real = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    blocks = parse_pattern(real)
    kinds = {}
    for b in blocks:
        kinds[(b.mixer, b.ffn)] = kinds.get((b.mixer, b.ffn), 0) + 1
    check("pattern: 40 blocks from 72 sublayers", len(blocks) == 40, str(len(blocks)))
    check("pattern: block kinds", kinds == {("gdp", "dense"): 4, ("gdp", None): 8, ("attn", "moe"): 8, ("gdp", "moe"): 20},
          str(kinds))
    check("pattern: 28 MoE, 4 dense, 8 attention",
          sum(b.ffn == "moe" for b in blocks) == 28 and sum(b.ffn == "dense" for b in blocks) == 4
          and sum(b.mixer == "attn" for b in blocks) == 8)
    try:
        parse_pattern("M*-E")
        check("pattern: rejects an FFN without a mixer", False)
    except ValueError:
        check("pattern: rejects an FFN without a mixer", True)


def test_quant():
    # hand-made MXFP4 block: codes 0..15 then 15..0, scale 2^1
    codes = list(range(16)) + list(range(15, -1, -1))
    packed = torch.tensor([[codes[2 * i] | (codes[2 * i + 1] << 4) for i in range(16)]], dtype=torch.uint8)
    scale = torch.tensor([[128]], dtype=torch.uint8)
    want = torch.tensor([[E2M1[c] * 2.0 for c in codes]])
    check("mxfp4: low nibble = even element, E8M0 scale", torch.equal(dequant_mxfp4(packed, scale, torch.float32), want))
    w = torch.randn(64, 96, generator=torch.Generator().manual_seed(0))
    p, s = quant_mxfp4(w)
    deq = dequant_mxfp4(p, s, torch.float32)
    p2, s2 = quant_mxfp4(deq)
    check("mxfp4: quantize(dequantize(x)) is lossless", torch.equal(p, p2) and torch.equal(s, s2))
    # OCP scale 2^(floor(log2 amax) - 2): the block max can clip from <8 to 6 (25% of the block max)
    bmax = w.abs().reshape(64, 3, 32).amax(-1, keepdim=True)
    check("mxfp4: test quantizer error within the OCP bound", bool(((deq - w).abs().reshape(64, 3, 32) <= 0.25 * bmax + 1e-6).all()))
    # frozen MXFP4 matmul: input gradient only, equal to the dense one
    x = torch.randn(5, 96, requires_grad=True)
    y = mxfp4_linear(x, p, s)
    y.square().sum().backward()
    xd = x.detach().clone().requires_grad_(True)
    (xd @ deq.t()).square().sum().backward()
    check_close("mxfp4 matmul: forward", y, xd @ deq.t(), 1e-6)
    check_close("mxfp4 matmul: input gradient", x.grad, xd.grad, 1e-6)
    # fp8 block 1x32, E8M0 uint8 and fp32 scales
    wf = (torch.randn(8, 64) * 3).to(torch.float8_e4m3fn)
    sc = torch.randint(120, 130, (8, 2), dtype=torch.uint8)
    check("fp8: dequant == vLLM (E8M0)", torch.equal(dequant_fp8_block(wf, sc), vllm_dequant_fp8(wf, sc)))
    scf = (sc.to(torch.int32) << 23).view(torch.float32)
    check("fp8: dequant == vLLM (fp32 scale)", torch.equal(dequant_fp8_block(wf, scf), vllm_dequant_fp8(wf, scf)))
    exact = dequant_fp8_block(wf, sc).float() == wf.float() * scf.repeat_interleave(32, 1)
    check("fp8: upcast to bf16 is exact", bool(exact.all()))


def test_gdp():
    torch.manual_seed(0)
    T, H, R, K, V = 13, 3, 3, 16, 8
    q, k, v = torch.randn(T, H, K), torch.randn(T, H, R, K), torch.randn(T, H, R, V)
    a, b = torch.randn(T, H), torch.randn(T, H, R)
    A_log, dt_bias = torch.rand(H) * 2, torch.randn(H) * 0.5
    g = -A_log.exp() * F.softplus(a + dt_bias)
    beta = b.sigmoid()
    cu = torch.tensor([0, T], dtype=torch.int32)
    ours = gdp_recurrent(q, k, v, g, beta, cu)
    state = torch.zeros(1, H, V, K)
    ref = torch.stack([vllm_gdp_step(A_log, dt_bias, R, K, state, q[t:t + 1], k[t:t + 1].transpose(1, 2),
                                     v[t:t + 1].transpose(1, 2), a[t:t + 1], b[t:t + 1].transpose(1, 2))[0]
                       for t in range(T)])
    check_close("gdp: recurrence == vLLM _step", ours, ref, 1e-5)
    exp = delta_rule_recurrent(*expand_householder(q, k, v, g, beta), cu * R)[0].unflatten(0, (-1, R))[:, -1]
    check_close("gdp: R-step expansion (fla / vLLM layout) == product form", exp, ours, 1e-5)
    cu2 = torch.tensor([0, 5, T], dtype=torch.int32)
    sep = torch.cat([gdp_recurrent(q[:5], k[:5], v[:5], g[:5], beta[:5], torch.tensor([0, 5])),
                     gdp_recurrent(q[5:], k[5:], v[5:], g[5:], beta[5:], torch.tensor([0, T - 5]))])
    check_close("gdp: packed documents restart the state", gdp_recurrent(q, k, v, g, beta, cu2), sep, 1e-6)
    # conv: restarts at documents, matches F.conv1d per document
    x, w = torch.randn(T, 6), torch.randn(6, 4)
    pos = torch.cat([torch.arange(5), torch.arange(T - 5)])
    out = causal_conv_silu(x, w, pos)
    ref = torch.cat([F.silu(F.conv1d(F.pad(seg.t()[None], (3, 0)), w[:, None], groups=6)[0].t())
                     for seg in (x[:5], x[5:])])
    check_close("conv: causal depthwise + SiLU, restarted per document", out, ref, 1e-6)
    check("doc starts from positions", doc_starts_from_positions(pos).tolist() == [0, 5, T])


def test_small_ops():
    torch.manual_seed(1)
    logits, bias = torch.randn(7, 16), torch.randn(16) * 0.1
    w, ids = vllm_routing(logits, bias, 4, 3.16)
    from micro_engram.nemochonk.model import Block  # noqa: F401  (route() is tested on the model below)
    cfg = NemoChonkConfig.from_params(tiny_params())
    model = NemoChonk(cfg)
    blk = next(b for b in model.layers if b.spec.ffn == "moe")
    with torch.no_grad():
        blk.gate.copy_(torch.randn_like(blk.gate))
        blk.router_biases.copy_(torch.randn_like(blk.router_biases) * 0.1)
    x = torch.randn(7, cfg.dim)
    ids2, w2 = blk.route(x)
    w3, ids3 = vllm_routing(F.linear(x, blk.gate), blk.router_biases, cfg.top_k, cfg.routed_scale)
    check("router: ids == vLLM sigmoid_bias_routing", torch.equal(ids2, ids3))
    check_close("router: weights == vLLM", w2, w3, 1e-6)
    x = torch.randn(50) * 30
    ref = torch.relu((16 * torch.tanh(x.float() / 16)).to(x.dtype)).square()
    check("clamped relu^2 == vLLM", torch.equal(clamped_relu2(x, 16.0), ref))
    con = WideConnection(3, 0.1)
    with torch.no_grad():
        for p in con.parameters():
            p.copy_(torch.randn_like(p))
    s, u = torch.randn(5, 3, 8), torch.randn(5, 8)
    check_close("wide residual write == vLLM (fp32)", con.write(s, u), vllm_wide_write(s, u, con.write_logit,
                                                                                    con.retention_logit, 0.1), 1e-6)


def tiny_model(vocab=512, topk=8, seed=0):
    cfg = NemoChonkConfig.from_params(tiny_params(vocab, index_topk=topk))
    torch.manual_seed(seed)
    return init_random(NemoChonk(cfg), seed).float()


def test_model():
    m = tiny_model()
    m.eval()
    g = torch.Generator().manual_seed(3)
    toks = torch.randint(0, 512, (40,), generator=g)
    pos = torch.cat([torch.arange(15), torch.arange(25)])
    with torch.no_grad():
        packed = m(toks, pos)
        sep = torch.cat([m(toks[:15], torch.arange(15)), m(toks[15:], torch.arange(25))])
    check("model: logits finite", bool(torch.isfinite(packed).all()))
    check_close("model: packed row == documents run alone (GDP, conv, attention, indexer)", packed, sep, 1e-5)
    # sparse attention: the indexer keeps top_k keys per query (25 > top_k 8)
    blk = next(b for b in m.layers if b.spec.mixer == "attn")
    x = torch.randn(25, m.cfg.dim)
    idx = torch.arange(25)
    allowed = idx[None, :] <= idx[:, None]
    keep = blk.attention.indexer.select(x, allowed, 8)
    ind = blk.attention.indexer
    with torch.no_grad():
        qi = ind.wq_b(ind.q_input_norm(x)).view(25, ind.Hi, ind.Di)
        ki = ind.k_norm(ind.wk(x))
        wi = ind.weights_proj(x) * (ind.Di * ind.Hi) ** -0.5
        sc = torch.einsum("th,ths->ts", wi, torch.einsum("thd,sd->ths", qi, ki).relu())
    ok = True
    for t in range(25):
        n = min(t + 1, 8)
        want = set(torch.sort(sc[t, :t + 1], descending=True, stable=True).indices[:n].tolist())
        ok &= set(torch.nonzero(keep[t]).flatten().tolist()) == want
    check("indexer: keeps exactly the top_k causal keys per query (stable ties)", ok)

    # LoRA: zero-init B leaves the output unchanged; gradients reach only LoRA params
    m2 = copy.deepcopy(m)
    targets = add_lora(m2, GROUPS, r=4, alpha=8)
    moe_experts = [blk.experts for blk in m2.layers if blk.spec.ffn == "moe"]
    check("lora: every group has targets", all(len(lora_targets(m2, [gname])) > 0 for gname in GROUPS if gname != "experts")
          and moe_experts and all(ex.has_lora() for ex in moe_experts))
    m2.train()
    with torch.no_grad():
        check_close("lora: B = 0 leaves logits unchanged", m2(toks, pos), packed, 1e-6)
    for lin in targets.values():
        torch.nn.init.normal_(lin.lora_B, std=0.02)
    for ex in moe_experts:
        torch.nn.init.normal_(ex.lora_B1, std=0.02)
        torch.nn.init.normal_(ex.lora_B2, std=0.02)
    loss = F.cross_entropy(m2(toks[:-1], pos[:-1]), toks[1:])
    loss.backward()
    trainable = [n for n, p in m2.named_parameters() if p.requires_grad]
    check("lora: only LoRA params are trainable", all(".lora_" in n for n in trainable)
          and len(trainable) == 2 * len(targets) + 4 * len(moe_experts), f"{len(trainable)} trainable")
    check("lora: every adapter gets a gradient", all(p.grad is not None and p.grad.abs().sum() > 0
                                                    for n, p in m2.named_parameters() if p.requires_grad))
    grads = {n: p.grad.clone() for n, p in m2.named_parameters() if p.requires_grad}
    m2.zero_grad()
    m2.gradient_checkpointing = True
    F.cross_entropy(m2(toks[:-1], pos[:-1]), toks[1:]).backward()
    worst = max(float((p.grad - grads[n]).abs().max() / grads[n].abs().max().clamp_min(1e-12))
                for n, p in m2.named_parameters() if p.requires_grad)
    check("gradient checkpointing: same gradients", worst < 1e-5, f"{worst:.1e}")

    # checkpoint round trip: Mistral format, LoRA merged, an fp8 trunk tensor, experts byte-exact
    with tempfile.TemporaryDirectory() as d:
        m3 = copy.deepcopy(m2)
        m3.to(torch.bfloat16)
        for p in m3.parameters():
            p.requires_grad_(False)
        tensors = module_to_ckpt(m3)
        name = next(n for n in tensors if n.endswith("shared_experts.w1.weight"))
        w = tensors[name].float()
        sc = (w.abs().reshape(w.shape[0], -1, 32).amax(-1) / 448).log2().ceil().clamp(-126, 127)
        w8 = (w / (2 ** sc).repeat_interleave(32, 1)).to(torch.float8_e4m3fn)
        e8 = (sc + 127).to(torch.uint8)
        save_checkpoint(m3, d, tiny_params(), extra={name: w8, name.replace(".weight", ".qscale_weight"): e8})
        fresh = NemoChonk(m.cfg)
        load_checkpoint(fresh, d)
        back = module_to_ckpt(fresh)
        tensors[name] = dequant_fp8_block(w8, e8)
        same = [torch.equal(back[n], tensors[n].to(back[n].dtype)) for n in tensors]
        same.append(set(back) == set(tensors))
        check("checkpoint: save -> load restores every tensor (LoRA merged, fp8 dequant, MXFP4 bytes)", all(same),
              f"{sum(same)}/{len(same)}")


def test_real_index(path):
    pj = os.path.join(path, "params.json")
    ij = os.path.join(path, "consolidated.safetensors.index.json")
    if not (os.path.exists(pj) and os.path.exists(ij)):
        print(f"[SKIP] real checkpoint names: no params.json + index in {path}")
        return
    params = json.load(open(pj))
    cfg = NemoChonkConfig.from_params(params)
    with torch.device("meta"):
        model = NemoChonk(cfg)
    pdict = dict(model.named_parameters())
    s2b = sublayer_to_block(cfg)
    names = json.load(open(ij))["weight_map"]
    hit, bad, expert_rows = set(), [], {}
    for n in names:
        t = ckpt_to_module(n, s2b)
        if t is None:
            continue
        pname, slot = t
        if pname not in pdict:
            bad.append((n, pname))
            continue
        if slot:
            expert_rows.setdefault(pname, set()).add(slot[0])
        hit.add(pname)
    missing = [n for n in pdict if n not in hit]
    check("real index: every text tensor maps to a parameter", not bad, str(bad[:5]))
    check("real index: every parameter is in the checkpoint", not missing, str(missing[:5]))
    check("real index: 512 experts per MoE layer (w1/w2, packed + scale)",
          all(len(v) == cfg.n_experts for v in expert_rows.values()) and len(expert_rows) == 4 * 28)
    qs = [n for n in names if n.endswith("qscale_weight") and not n.startswith("mtp_")]
    check("real index: every qscale has its weight", all(n.replace("qscale_weight", "weight") in names for n in qs))
    # the saver writes the release's own names (MoE under the mixer's index, dense MLP under its own):
    # merge outputs and llama.cpp's converter see the same layout as the release
    from micro_engram.nemochonk.checkpoint import SKIP_PREFIXES
    saved = set(module_to_ckpt(model))
    text = {n for n in names if not n.startswith(SKIP_PREFIXES) and not n.endswith(".qscale_weight")}
    check("real index: the saver's tensor names == the release's (text part)", saved == text,
          f"only saved {sorted(saved - text)[:3]}, only in release {sorted(text - saved)[:3]}")
    total = sum(p.numel() for p in pdict.values())
    experts = sum(p.numel() for n, p in pdict.items() if "_packed" in n) * 2
    trunk = sum(p.numel() for n, p in pdict.items() if "experts.w" not in n and n not in ("tok_embeddings", "output"))
    print(f"       params: routed experts {experts / 1e9:.1f}B, trunk {trunk / 1e9:.2f}B, "
          f"embedding+head {(cfg.vocab_size * cfg.dim * 2) / 1e9:.2f}B; storage {total * 1 / 1e9:.1f}G elements")
    lora = add_lora(model, GROUPS, r=16)
    n_lora = sum(lin.lora_A.numel() + lin.lora_B.numel() for lin in lora.values())
    print(f"       LoRA r=16 on every group: {len(lora)} linears, {n_lora / 1e6:.1f}M params")


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    for fn in (test_pattern, test_quant, test_gdp, test_small_ops, test_model):
        fn()
    test_real_index(os.path.abspath(ckpt))
    bad = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        bad += not ok
    sys.exit(1 if bad else 0)
