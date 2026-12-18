"""Tiny NemoChonk fixtures for tests: a params.json with every block type, random weights."""
import math

import torch

from .quant import quant_mxfp4

TINY_PATTERN = "M-M*EME*-ME*"  # blocks: M-  M  *E  ME  *-  ME  *


def tiny_params(vocab_size: int = 512, pattern: str = TINY_PATTERN, index_topk: int = 8) -> dict:
    """Same keys as the release params.json. GDP head sizes are the release's (128 / 64):
    llama.cpp only accepts those."""
    return {
        "dim": 128, "n_layers": len(pattern), "head_dim": 64, "hidden_dim": 256, "n_heads": 2,
        "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": vocab_size,
        "tied_embeddings": False, "max_position_embeddings": 4096, "nope": "nope",
        "dsa": {"topk": index_topk, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0,
                "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-6,
                "sharing": ",".join("full" if c == "*" else "off" for c in pattern),
                "fp8_indexer": False, "fp8_kv_cache": False},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "num_experts": 8, "num_experts_per_tok": 2,
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
                "expert_hidden_dim": 64, "num_shared_experts": 1, "expert_latent_dim": 64,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64,
                "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False,
                                       "write_init_scale": 0.01,
                                       "retention": {"init": 0.999, "max_forget": 0.1}}},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


@torch.no_grad()
def init_random(model, seed: int = 0, scale: float = 1.0):
    """Random weights with sane magnitudes (activations stay O(1) through the blocks)."""
    g = torch.Generator().manual_seed(seed)

    def rn(*shape):
        return torch.randn(*shape, generator=g)

    for name, p in model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if "experts.w" in name and name.endswith("_packed"):
            E, rows, half = p.shape
            w = rn(E, rows, half * 2) * (half * 2) ** -0.5 * scale
            packed, sc = quant_mxfp4(w)
            p.copy_(packed)
            getattr_path = name.replace("_packed", "_scale")
            dict(model.named_parameters())[getattr_path].copy_(sc)
        elif name.endswith("_scale") and "experts.w" in name:
            continue  # written with its packed partner
        elif leaf in ("read_logit", "write_logit", "retention_logit"):
            p.copy_(rn(*p.shape))
        elif leaf == "A_log":
            p.copy_(torch.log(1 + 15 * torch.rand(*p.shape, generator=g)))
        elif leaf == "dt_bias":
            p.copy_(rn(*p.shape) * 0.5)
        elif leaf == "router_biases":
            p.copy_(rn(*p.shape) * 0.1)
        elif leaf.endswith("_conv1d"):
            p.copy_(rn(*p.shape) * 0.4)
        elif leaf == "bias":
            p.copy_(rn(*p.shape) * 0.1)
        elif name == "tok_embeddings":
            p.copy_(rn(*p.shape))
        elif p.ndim == 1 or leaf == "o_norm":
            p.copy_(1 + 0.1 * rn(*p.shape))
        else:  # [out, in] linear / gate / output head
            p.copy_(rn(*p.shape) * p.shape[1] ** -0.5 * scale)
    return model


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def assert_close(name, a, b, tol):
    err = max_rel(a, b)
    ok = err <= tol and math.isfinite(err)
    return name, ok, f"max rel err {err:.2e} (tol {tol:.0e})"
