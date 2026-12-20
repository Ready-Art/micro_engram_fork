"""LoRA targets of NemoChonk, as switchable groups (owner decision 2026-12-18: all on to start,
then drop groups one at a time if memory does not fit).

  attn            sparse MQA wq wk wv wo                       (8 layers)
  gdp             GDP wq wk wv wo_gate wo                      (32 layers)
  gdp_gates       GDP w_beta w_decay (beta / decay logits)     (32 layers)
  shared_experts  MoE shared expert w1 w2                      (28 layers)
  dense_mlp       dense MLP w1 w2                              (4 layers)
  latent          MoE routed_expert_down_proj / up_proj        (28 layers)

Never adapted: routed experts (frozen MXFP4), router, DSA indexer, norms, wide-residual logits,
embedding and output head.
"""
import os

import torch

from .model import DenseFFN, GDPMixer, Linear, SparseMQA

ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"

GROUPS = ("attn", "gdp", "gdp_gates", "shared_experts", "dense_mlp", "latent")


def lora_targets(model, groups) -> dict[str, Linear]:
    groups = set(groups)
    unknown = groups - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown LoRA groups {sorted(unknown)}; choose from {GROUPS}")
    out = {}
    for b, block in enumerate(model.layers):
        pre = f"layers.{b}."
        a = block.attention
        if isinstance(a, SparseMQA) and "attn" in groups:
            out.update({pre + f"attention.{n}": getattr(a, n) for n in ("wq", "wk", "wv", "wo")})
        if isinstance(a, GDPMixer):
            if "gdp" in groups:
                out.update({pre + f"attention.{n}": getattr(a, n) for n in ("wq", "wk", "wv", "wo_gate", "wo")})
            if "gdp_gates" in groups:
                out.update({pre + f"attention.{n}": getattr(a, n) for n in ("w_beta", "w_decay")})
        if block.spec.ffn == "moe":
            if "shared_experts" in groups:
                out.update({pre + f"shared_experts.{n}": getattr(block.shared_experts, n) for n in ("w1", "w2")})
            if "latent" in groups:
                out[pre + "routed_expert_down_proj"] = block.routed_expert_down_proj
                out[pre + "routed_expert_up_proj"] = block.routed_expert_up_proj
        if block.spec.ffn == "dense" and "dense_mlp" in groups:
            ffn: DenseFFN = block.ffn
            out.update({pre + f"ffn.{n}": getattr(ffn, n) for n in ("w1", "w2")})
    return out


def add_lora(model, groups=GROUPS, r: int = 16, alpha: float = 32, dropout: float = 0.0,
             rslora: bool = False) -> dict[str, Linear]:
    targets = lora_targets(model, groups)
    for lin in targets.values():
        lin.add_lora(r, alpha, dropout, rslora)
    return targets


def lora_state_dict(model) -> dict:
    return {n: p.detach() for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))}


def load_adapter_into(named_params, folder):
    """Copy an adapter file into LoRA parameters (names must match exactly)."""
    from safetensors.torch import load_file

    sd = load_file(os.path.join(folder, ADAPTER_FILE))
    params = dict(named_params)
    if set(sd) != set(params):
        miss, extra = sorted(set(params) - set(sd)), sorted(set(sd) - set(params))
        raise ValueError(f"adapter {folder} does not match this model's LoRA targets: "
                         f"missing {miss[:5]} ({len(miss)}), unexpected {extra[:5]} ({len(extra)})")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(sd[n].to(p.dtype))
