"""
llama.cpp + a NemoChonk LoRA GGUF (nemochonk_lora_to_gguf.py) == our model with the adapter unmerged:

    python llama_cpp/test/compare_nemochonk_lora.py --llama-cpp /path/to/llama.cpp --driver /path/to/engram_logits

Tiny model with the real tekken vocabulary (tekken.json next to the repo or NEMOCHONK_TEKKEN), every LoRA group
on (GROUP=<group> keeps one), base GGUF from llama.cpp's stock converter, adapter through our converter; the
driver (engram_logits.cpp, LORA=adapter.gguf) gives llama.cpp's logits. Checks that llama.cpp's change from the
adapter matches ours within the noise of two runs (llama.cpp's CPU MXFP4 matmul quantizes activations to q8_0;
INIT_SCALE=0.5 keeps the tiny model calm enough to see it). Measured 2026-12-21 (upstream 7a4bee9): floor 3.1e-2,
effect error 4.4e-2 of the logits (= sqrt(2) x floor), cosine 0.9988; per group no outlier.
"""
import argparse
import os, sys, json, subprocess, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, numpy as np
from safetensors.torch import save_file
from micro_engram.nemochonk.config import NemoChonkConfig
from micro_engram.nemochonk.model import NemoChonk
from micro_engram.nemochonk.lora import add_lora, GROUPS
from micro_engram.nemochonk.testing import init_random, tiny_params
from micro_engram.nemochonk.checkpoint import save_checkpoint
ap = argparse.ArgumentParser()
ap.add_argument("--llama-cpp", required=True)
ap.add_argument("--driver", required=True)
_a = ap.parse_args()
LC, DRV, PY = _a.llama_cpp, _a.driver, sys.executable
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEKKEN = os.environ.get("NEMOCHONK_TEKKEN", os.path.join(os.path.dirname(REPO.split("/.claude/")[0] + "/"), "tekken.json"))
root = tempfile.mkdtemp()
params = tiny_params(vocab_size=262144)
m = init_random(NemoChonk(NemoChonkConfig.from_params(params)), seed=3, scale=float(os.environ.get("INIT_SCALE", "1.0")))
add_lora(m, GROUPS, r=4, alpha=8, expert_r=3, expert_alpha=6)
g = torch.Generator().manual_seed(11)
with torch.no_grad():
    for n, p in m.named_parameters():
        if ".lora_B" in n: p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        elif ".lora_A" in n: p.copy_(torch.randn(p.shape, generator=g) * p.shape[-1] ** -0.5)
ONLY = os.environ.get("GROUP")
if ONLY:  # keep one group's LoRA, zero the others' B
    from micro_engram.nemochonk.lora import lora_targets
    keep = set(lora_targets(m, [ONLY]).keys()) if ONLY != "experts" else set()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if ".lora_B" in n:
                mod = n.rsplit(".", 1)[0]
                if not (mod in keep or (ONLY == "experts" and ".experts." in n)):
                    p.zero_()
lora = {n: p.detach().clone() for n, p in m.named_parameters() if ".lora_" in n}
rel = os.path.join(root, "rel")
with torch.no_grad():
    zero = {n: p.detach().clone() for n, p in m.named_parameters() if ".lora_B" in n}
    for n, p in m.named_parameters():
        if ".lora_B" in n: p.zero_()
    save_checkpoint(m, rel, params)
    for n, p in m.named_parameters():
        if ".lora_B" in n: p.copy_(zero[n])
shutil.copy(TEKKEN, rel)
ad = os.path.join(root, "ad"); os.makedirs(ad)
save_file({k: v.float().contiguous() for k, v in lora.items()}, os.path.join(ad, "adapter_model.safetensors"))
json.dump({"format": "micro_engram.nemochonk.lora", "lora_groups": list(GROUPS), "r": 4, "alpha": 8, "rslora": False,
           "expert_r": 3, "expert_alpha": 6}, open(os.path.join(ad, "adapter_config.json"), "w"))
base_gguf, lora_gguf = os.path.join(root, "base.gguf"), os.path.join(root, "lora.gguf")
r = subprocess.run([PY, os.path.join(LC, "convert_hf_to_gguf.py"), rel, "--mistral-format", "--no-mtp", "--outtype", "f32", "--outfile", base_gguf], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
r = subprocess.run([PY, os.path.join(REPO, "nemochonk_lora_to_gguf.py"), "--llama-cpp", LC, "--base", rel, "--adapter", ad, "--outfile", lora_gguf, "--outtype", "f32",
                    "--expert-outtype", os.environ.get("EXPERT_OUTTYPE", "q8_0")], capture_output=True, text=True)
print(r.stdout.strip()[-400:]); assert r.returncode == 0, r.stderr[-2500:]
toks = torch.randint(1000, 262144, (24,), generator=g); toks[0] = 1
def drv(lora_file=None):
    out = os.path.join(root, "o.bin"); env = dict(os.environ)
    if lora_file: env["LORA"] = lora_file
    rr = subprocess.run([DRV, base_gguf, out, "full", "512", "0", *map(str, toks.tolist())], env=env, capture_output=True, text=True)
    assert rr.returncode == 0, rr.stderr[-1500:]
    return torch.from_numpy(np.fromfile(out, dtype=np.float32).reshape(len(toks), -1))
pos = torch.arange(len(toks))
with torch.no_grad():
    ours_lora = m(toks, pos).float()
    scales = {}
    for mod in m.modules():
        if hasattr(mod, "lora_scale"): scales[mod] = mod.lora_scale; mod.lora_scale = 0.0
    ours_base = m(toks, pos).float()
    for mod, s in scales.items(): mod.lora_scale = s
llm_base, llm_lora = drv(), drv(lora_gguf)
def rel_med(a, b): return float(((a - b).norm(dim=-1) / b.norm(dim=-1)).median())
print(f"base:  llama.cpp vs ours, median token rel {rel_med(llm_base, ours_base):.2e}; argmax agree {float((llm_base.argmax(-1) == ours_base.argmax(-1)).float().mean()):.2f}")
print(f"lora:  llama.cpp vs ours, median token rel {rel_med(llm_lora, ours_lora):.2e}; argmax agree {float((llm_lora.argmax(-1) == ours_lora.argmax(-1)).float().mean()):.2f}")
print(f"noise floor (full norm): base {float((llm_base - ours_base).norm() / ours_base.norm()):.3e}, lora {float((llm_lora - ours_lora).norm() / ours_lora.norm()):.3e}")
dl, do = llm_lora - llm_base, ours_lora - ours_base
print(f"the adapter's effect: |ours| / |ours base| = {float(do.norm() / ours_base.norm()):.3f}; llama.cpp's effect vs ours: rel err {float((dl - do).norm() / do.norm()):.3e}, cosine {float((dl * do).sum() / (dl.norm() * do.norm())):.5f}")
