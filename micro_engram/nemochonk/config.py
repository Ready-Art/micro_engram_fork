"""NemoChonk (Mistral 5 preview) configuration, read from the checkpoint's params.json.

The checkpoint lists 72 *sublayers* in `hybrid_layer_pattern`: `M` (Gated DeltaProduct mixer),
`*` (sparse MQA attention with a DSA indexer), `E` (latent "shortcut" MoE), `-` (dense
squared-ReLU MLP). Each mixer owns the FFN that follows it, so the model runs 40 *blocks*:
`M`, `M-`, `ME`, `*`, `*E`, ... (the same grouping as vLLM's MistralLarge5 and llama.cpp's
nemochonk). Checkpoint tensors keep their sublayer index (`layers.<sublayer>.`).
"""
import json
import os
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BlockSpec:
    mixer: str              # "gdp" or "attn"
    ffn: str | None         # None, "dense" or "moe"
    mixer_sublayer: int     # checkpoint index of the mixer sublayer
    ffn_sublayer: int | None


@dataclass
class NemoChonkConfig:
    dim: int
    vocab_size: int
    norm_eps: float
    pattern: str
    tied_embeddings: bool
    # sparse MQA
    n_heads: int
    n_kv_heads: int
    head_dim: int
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    index_norm_eps: float
    # GDP
    gdp_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_conv: int
    gdp_householder: int
    gdp_decay_lower_bound: float | None
    # FFN / MoE
    hidden_dim: int
    clamp: float
    n_experts: int
    top_k: int
    expert_hidden: int
    latent_dim: int
    routed_scale: float
    router_bias_space: str
    # wide residual
    n_streams: int
    max_forget: float
    blocks: list[BlockSpec] = field(default_factory=list)

    @classmethod
    def from_params(cls, p: dict) -> "NemoChonkConfig":
        moe, gdp, dsa = p["moe"], p["gdp"], p["dsa"]
        wide = p["residual"]["wide_residual"]
        checks = {
            "ffn_type": (p.get("ffn_type"), "squared_relu"),
            "gdp.output_gate": (gdp.get("output_gate"), "mamba2"),
            "gdp.decay.activation": ((gdp.get("decay") or {}).get("activation", "softplus"), "softplus"),
            "gdp heads": (gdp["n_v_heads"], gdp["n_qk_heads"]),
            "moe.renorm_strategy": (moe.get("renorm_strategy", "NORMALIZED_SIGMOID"), "NORMALIZED_SIGMOID"),
            "moe.shortcut_moe_pos1": (moe.get("shortcut_moe_pos1"), True),
            "moe.expert_latent_rms_norm": (moe.get("expert_latent_rms_norm"), True),
            "moe.num_shared_experts": (moe.get("num_shared_experts", 1), 1),
            "moe.num_expert_groups": (moe.get("num_expert_groups", 1), 1),
            "nope": (p.get("nope"), "nope"),
            "dsa.rope_head_dim": (dsa.get("rope_head_dim", 0), 0),
            "dsa.ssmax_scaling": (dsa.get("ssmax_scaling", False), False),
        }
        bad = {k: v for k, (v, want) in checks.items() if v != want}
        if bad:
            raise ValueError(f"unsupported NemoChonk params: {bad}")
        if dsa.get("sharing") and any(s not in ("off", "full") for s in dsa["sharing"].split(",")):
            raise ValueError("shared DSA indexers ('shared' in dsa.sharing) are not supported")
        cfg = cls(
            dim=p["dim"], vocab_size=p["vocab_size"], norm_eps=p["norm_eps"],
            pattern=p["hybrid_layer_pattern"], tied_embeddings=bool(p.get("tied_embeddings", False)),
            n_heads=p["n_heads"], n_kv_heads=p["n_kv_heads"], head_dim=p["head_dim"],
            index_topk=dsa["topk"], index_n_heads=dsa["n_heads"], index_head_dim=dsa["head_dim"],
            index_norm_eps=dsa.get("norm_eps", 1e-6),
            gdp_heads=gdp["n_qk_heads"], gdp_qk_dim=gdp["qk_head_dim"], gdp_v_dim=gdp["v_head_dim"],
            gdp_conv=gdp["conv_kernel_size"], gdp_householder=gdp["num_householder"],
            gdp_decay_lower_bound=(gdp.get("decay") or {}).get("lower_bound"),
            hidden_dim=p["hidden_dim"], clamp=float(p["squared_relu_tanh_clamp_scale"]),
            n_experts=moe["num_experts"], top_k=moe["num_experts_per_tok"],
            expert_hidden=moe["expert_hidden_dim"], latent_dim=moe["expert_latent_dim"],
            routed_scale=float(moe.get("routed_scale", 1.0)),
            router_bias_space=moe.get("router_bias_space", "score"),
            n_streams=wide["num_residuals"], max_forget=float(wide["retention"]["max_forget"]),
        )
        if p["n_layers"] != len(cfg.pattern):
            raise ValueError(f"n_layers {p['n_layers']} != pattern length {len(cfg.pattern)}")
        if cfg.n_kv_heads != 1:
            raise ValueError("sparse MQA expects one KV head")
        cfg.blocks = parse_pattern(cfg.pattern)
        return cfg

    @classmethod
    def from_dir(cls, path: str) -> "NemoChonkConfig":
        with open(os.path.join(path, "params.json")) as f:
            return cls.from_params(json.load(f))


def parse_pattern(pattern: str) -> list[BlockSpec]:
    blocks, pos = [], 0
    for m in re.finditer(r"[M*][-E]?", pattern):
        if m.start() != pos:
            break
        pos = m.end()
        mixer = "gdp" if m.group()[0] == "M" else "attn"
        ffn = {"": None, "-": "dense", "E": "moe"}[m.group()[1:]]
        blocks.append(BlockSpec(mixer, ffn, m.start(), m.start() + 1 if ffn else None))
    if pos != len(pattern):
        raise ValueError(f"invalid hybrid_layer_pattern at {pos}: {pattern!r}")
    return blocks
