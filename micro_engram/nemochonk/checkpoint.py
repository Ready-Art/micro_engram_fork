"""Mistral-format checkpoint (params.json + consolidated*.safetensors) <-> NemoChonk module.

Checkpoint tensors are per sublayer (`layers.<sublayer>.`); the module groups a mixer and its
FFN into one block (`layers.<block>.`). Loading:
  * fp8 trunk weights + `qscale_weight` -> bf16 (exact);
  * `experts.<e>.w{1,2}.weight` / `weight_scale` (packed MXFP4) -> rows of the stacked
    `experts.w{1,2}_packed` / `_scale` buffers, bytes untouched;
  * vision encoder, multimodal adapter and MTP layers are skipped (text training).
Saving writes the same format with a bf16 trunk (no qscale tensors) and the experts' original
bytes, which llama.cpp's converter (conversion/nemochonk.py) reads as is.
"""
import json
import math
import os
import re

import torch

from .config import NemoChonkConfig
from .quant import dequant_fp8_block

SKIP_PREFIXES = ("mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
_EXPERT = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
_RENAME = (
    ("attention_connection.reader.read_logit", "attention_connection.read_logit"),
    ("attention_connection.writer.write_logit", "attention_connection.write_logit"),
    ("attention_connection.writer.discount.retention_logit", "attention_connection.retention_logit"),
    ("ffn_connection.reader.read_logit", "ffn_connection.read_logit"),
    ("ffn_connection.writer.write_logit", "ffn_connection.write_logit"),
    ("ffn_connection.writer.discount.retention_logit", "ffn_connection.retention_logit"),
    ("attention.decay.A_log", "attention.A_log"),
    ("attention.decay.dt_bias", "attention.dt_bias"),
    ("attention.o_norm.weight", "attention.o_norm"),
    ("attention.q_conv1d.weight", "attention.q_conv1d"),
    ("attention.k_conv1d.weight", "attention.k_conv1d"),
    ("attention.v_conv1d.weight", "attention.v_conv1d"),
    ("gate.weight", "gate"),
)
_RENAME_FWD = dict(_RENAME)
_RENAME_BWD = {b: a for a, b in _RENAME}


def sublayer_to_block(cfg: NemoChonkConfig) -> dict[int, int]:
    out = {}
    for b, spec in enumerate(cfg.blocks):
        out[spec.mixer_sublayer] = b
        if spec.ffn_sublayer is not None:
            out[spec.ffn_sublayer] = b
    return out


def ckpt_to_module(name: str, sub2block: dict[int, int]):
    """Checkpoint name -> (module param name, expert slot or None), or None to skip.
    Expert slot = (expert id, 'w1'|'w2', 'packed'|'scale')."""
    if name.startswith(SKIP_PREFIXES) or name.endswith(".qscale_weight"):
        return None
    if name in ("tok_embeddings.weight", "output.weight"):
        return name.removesuffix(".weight"), None
    if not name.startswith("layers."):
        return name, None
    _, idx, rest = name.split(".", 2)
    prefix = f"layers.{sub2block[int(idx)]}."
    m = _EXPERT.match(rest)
    if m:
        e, w, kind = m.groups()
        return prefix + f"experts.{w}_{'packed' if kind == 'weight' else 'scale'}", (int(e), w, kind)
    if rest.startswith("ffn.ffn."):
        rest = "ffn." + rest.removeprefix("ffn.ffn.")
    return prefix + _RENAME_FWD.get(rest, rest), None


def _shards(path: str) -> dict[str, list[str]]:
    """shard file -> tensor names, from the index (or every consolidated*.safetensors)."""
    idx = os.path.join(path, "consolidated.safetensors.index.json")
    if os.path.exists(idx):
        out: dict[str, list[str]] = {}
        for name, f in json.load(open(idx))["weight_map"].items():
            out.setdefault(f, []).append(name)
        return out
    from safetensors import safe_open
    out = {}
    for f in sorted(os.listdir(path)):
        if f.startswith("consolidated") and f.endswith(".safetensors"):
            with safe_open(os.path.join(path, f), "pt") as h:
                out[f] = list(h.keys())
    return out


def iter_checkpoint(path: str, cfg: NemoChonkConfig, wanted=None):
    """Every text tensor of the checkpoint as (checkpoint name, module param name, expert slot,
    load), shard by shard. `load()` reads the tensor (fp8 already dequantized to bf16); a caller
    that does not need it never calls it, so nothing is read. `wanted(param_name, slot)` filters
    before anything is yielded."""
    from safetensors import safe_open

    s2b = sublayer_to_block(cfg)
    for shard, names in _shards(path).items():
        with safe_open(os.path.join(path, shard), "pt", device="cpu") as h:
            keys = set(h.keys())
            for name in names:
                target = ckpt_to_module(name, s2b)
                if target is None:
                    continue
                pname, slot = target
                if wanted is not None and not wanted(pname, slot):
                    continue

                def load(name=name, h=h, keys=keys):
                    t = h.get_tensor(name)
                    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                        q = name.removesuffix("weight") + "qscale_weight"
                        if q not in keys:
                            raise KeyError(f"{name} is fp8 but {q} is not in the same shard")
                        t = dequant_fp8_block(t, h.get_tensor(q))
                    return t

                yield name, pname, slot, load


def fit_tensor(name: str, pname: str, t: torch.Tensor, shape) -> torch.Tensor:
    """The checkpoint tensor in the parameter's shape (conv weights may come as [C, 1, W])."""
    if tuple(t.shape) == tuple(shape):
        return t
    if t.numel() == math.prod(shape) and pname.endswith("_conv1d"):
        return t.reshape(shape)
    raise ValueError(f"{name}: shape {tuple(t.shape)} != {pname} {tuple(shape)}")


@torch.no_grad()
def load_checkpoint(model, path: str, wanted=None, device="cpu", strict: bool = True):
    """Copy the checkpoint into `model`'s parameters (already allocated, any device).
    `wanted(param_name) -> bool` restricts loading (e.g. to one rank's blocks)."""
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    expert_rows: dict[str, int] = {}
    want = None if wanted is None else (lambda n, slot: wanted(n))
    for name, pname, slot, load in iter_checkpoint(path, model.cfg, want):
        if pname not in params:
            if strict:
                raise KeyError(f"checkpoint tensor {name} -> {pname} has no parameter")
            continue
        p = params[pname]
        t = load()
        if slot is not None:
            if t.dtype != torch.uint8:
                raise TypeError(f"{name}: routed experts must be packed MXFP4 (uint8), got {t.dtype}")
            p[slot[0]].copy_(t)
            expert_rows[pname] = expert_rows.get(pname, 0) + 1
            continue
        p.copy_(fit_tensor(name, pname, t, p.shape).to(p.dtype))
        loaded.add(pname)
    for pname, n in expert_rows.items():
        if n != params[pname].shape[0]:
            raise ValueError(f"{pname}: {n} experts loaded, expected {params[pname].shape[0]}")
        loaded.add(pname)
    if strict:
        missing = [n for n, p in params.items() if not ".lora_" in n
                   and n not in loaded and (wanted is None or wanted(n))]
        if missing:
            raise KeyError(f"{len(missing)} parameters missing from the checkpoint, e.g. {missing[:5]}")
    return loaded


def module_to_ckpt(model) -> dict[str, torch.Tensor]:
    """The module as Mistral-format tensors: bf16 trunk (LoRA merged), MXFP4 experts per expert."""
    cfg = model.cfg
    out: dict[str, torch.Tensor] = {}
    block2sub = []
    for spec in cfg.blocks:
        block2sub.append((spec.mixer_sublayer, spec.ffn_sublayer))
    mixer_side = ("attention_norm", "attention_connection", "attention.")
    lin_weights = {}
    for mname, mod in model.named_modules():
        if hasattr(mod, "merged_weight"):
            lin_weights[mname + ".weight"] = mod.merged_weight()
    for pname, p in model.named_parameters():
        if ".lora_" in pname:
            continue
        t = lin_weights.get(pname, p.detach())
        if pname in ("tok_embeddings", "output"):
            out[pname + ".weight"] = t.contiguous()
            continue
        if not pname.startswith("layers."):
            out[pname] = t.contiguous()
            continue
        _, b, rest = pname.split(".", 2)
        mix, ffn = block2sub[int(b)]
        # the release keeps a mixer and the MoE after it under the MIXER's index (the E index is empty);
        # only a dense MLP ("-") has its own index
        moe = cfg.blocks[int(b)].ffn == "moe"
        sub = mix if moe or rest.startswith(mixer_side) else ffn
        if rest.startswith("experts.") and kind_has_lora(model, b) and rest.endswith("_packed"):
            t = merged_experts(model.layers[int(b)].experts, rest.removeprefix("experts.").split("_")[0])
        if rest.startswith("experts."):
            w, kind = rest.removeprefix("experts.").split("_")
            suffix = "weight" if kind == "packed" else "weight_scale"
            for e in range(t.shape[0]):
                out[f"layers.{sub}.experts.{e}.{w}.{suffix}"] = t[e].contiguous()
            continue
        if rest.startswith("ffn."):
            rest = "ffn.ffn." + rest.removeprefix("ffn.")
        rest = _RENAME_BWD.get(rest, rest)
        out[f"layers.{sub}.{rest}"] = t.contiguous()
    return out


def kind_has_lora(model, b) -> bool:
    ex = getattr(model.layers[int(b)], "experts", None)
    return ex is not None and ex.has_lora()


@torch.no_grad()
def merged_experts(ex, w: str, rounding: str = "nearest", generator=None) -> torch.Tensor:
    """Packed MXFP4 of every expert's w1 or w2 with its LoRA merged, on the ORIGINAL block scales."""
    from .quant import dequant_mxfp4, requant_mxfp4

    packed, scale = getattr(ex, f"{w}_packed"), getattr(ex, f"{w}_scale")
    A, B = (ex.lora_A1, ex.lora_B1) if w == "w1" else (ex.lora_A2, ex.lora_B2)
    v = dequant_mxfp4(packed, scale, torch.float32) + torch.bmm(B.float(), A.float()) * ex.lora_scale
    return requant_mxfp4(v, scale, rounding, generator)


def save_checkpoint(model, path: str, params: dict, shard_bytes: int = 5 << 30, extra: dict | None = None):
    """Write params.json + consolidated-NNNNN.safetensors (+ index). `params` is the original
    params.json dict; its `quantization` block is dropped (the trunk is bf16 now)."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    tensors = module_to_ckpt(model)
    if extra:
        tensors.update(extra)
    p = dict(params)
    p.pop("quantization", None)
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(p, f, indent=2)
    shards, cur, size = [], {}, 0
    for name in sorted(tensors):
        t = tensors[name].cpu()
        n = t.numel() * t.element_size()
        if cur and size + n > shard_bytes:
            shards.append(cur)
            cur, size = {}, 0
        cur[name], size = t, size + n
    if cur:
        shards.append(cur)
    weight_map, total = {}, 0
    for i, sh in enumerate(shards):
        fname = f"consolidated-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, os.path.join(path, fname))
        for name, t in sh.items():
            weight_map[name] = fname
            total += t.numel() * t.element_size()
    with open(os.path.join(path, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
