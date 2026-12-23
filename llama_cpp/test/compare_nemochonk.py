"""
NemoChonk in PyTorch (micro_engram.nemochonk) against upstream llama.cpp, on a tiny random model.

    python llama_cpp/test/compare_nemochonk.py --llama-cpp /path/to/llama.cpp \
        --driver /path/to/engram_logits --tekken /path/to/tekken.json --work /tmp/nemochonk_cmp

The tiny model has every block type (GDP, GDP + dense MLP, GDP + MoE, sparse MQA + MoE, sparse
MQA + dense, sparse MQA alone), the release's GDP head sizes and the real tekken vocabulary. It
is written in the Mistral format by micro_engram's saver, converted by llama.cpp's own
converter (convert_hf_to_gguf.py --mistral-format, f32), and both sides compute the logits of
the same tokens. Rows longer than index_topk exercise the DSA indexer's top-k.

llama.cpp's CPU MXFP4 matmul quantizes its activations to q8_0 (blocks of 32, fp16 scale); the
PyTorch side emulates it exactly (--no-q8 turns that off). Then a block agrees to ~1e-4 when its
inputs agree, but after a few blocks the q8 rounding amplifies the ~1e-4 differences of other
layers (a 1e-5 input nudge moves our own logits by up to ~5e-3 through three MoE blocks).
So there are three models:
  no-moe     every block type but MoE (M-, M, *, *-), strict: every token within 5e-4
  moe-first  *E M- *: the MoE block sees identical inputs on both sides, strict
  full       every block type, three MoE blocks in series: median token within 5e-3,
             argmax agreement >= 90% (a wiring error is ~1e-1 and up)
Rows longer than index_topk (16) exercise the DSA indexer's top-k.

Needs upstream llama.cpp with the nemochonk architecture (87a9305, 2026-12-18) built for CPU,
the driver built from engram_logits.cpp (it works with stock llama.cpp), and a Python with
torch, safetensors, transformers, mistral-common for the converter.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from micro_engram.nemochonk.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from micro_engram.nemochonk.config import NemoChonkConfig  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk  # noqa: E402
from micro_engram.nemochonk.testing import TINY_PATTERN, init_random, tiny_params  # noqa: E402

VOCAB = 262144


def emulate_q8_0(x):
    """ggml quantize_row_q8_0: d = amax / 127, q = roundf(x / d), dequantized with fp16(d)."""
    xb = x.reshape(*x.shape[:-1], -1, 32)
    d = xb.abs().amax(-1, keepdim=True) / 127
    v = xb * torch.where(d > 0, 1.0 / d.clamp_min(1e-38), torch.zeros_like(d))
    q = torch.sign(v) * torch.floor(v.abs() + 0.5)
    return (q * d.half().float()).reshape(x.shape)


def build(work: str, tekken: str, topk: int, seed: int, pattern: str = TINY_PATTERN):
    params = tiny_params(VOCAB, pattern=pattern, index_topk=topk)
    params["dsa"]["n_heads"] = 4
    cfg = NemoChonkConfig.from_params(params)
    model = init_random(NemoChonk(cfg), seed)
    with torch.no_grad():
        for blk in model.layers:
            if blk.spec.mixer == "attn":
                # positive indexer dot products: no exact score ties at 0 (relu), whose
                # tie-breaking is implementation-defined
                ind = blk.attention.indexer
                ind.q_input_norm.bias.fill_(2.0)
                ind.k_norm.bias.fill_(2.0)
                ind.wq_b.weight.add_(0.1)
    ckpt = os.path.join(work, "ckpt")
    shutil.rmtree(ckpt, ignore_errors=True)
    save_checkpoint(model.to(torch.bfloat16), ckpt, params)
    shutil.copy(tekken, os.path.join(ckpt, "tekken.json"))
    ref = NemoChonk(cfg)
    load_checkpoint(ref, ckpt)
    return ref.float().eval(), ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", required=True)
    ap.add_argument("--driver", required=True)
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--work", default="/tmp/nemochonk_cmp")
    ap.add_argument("--python", default=sys.executable, help="Python for llama.cpp's converter")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--no-q8", action="store_true", help="do not emulate llama.cpp's q8_0 activations")
    args = ap.parse_args()
    if not args.no_q8:
        import micro_engram.nemochonk.model as nm
        from micro_engram.nemochonk.quant import mxfp4_linear
        nm.mxfp4_linear = lambda x, p, s: mxfp4_linear(emulate_q8_0(x), p, s)
    os.makedirs(args.work, exist_ok=True)

    models = [("no-moe", "M-M*-M*", True), ("moe-first", "*EM-*", True), ("full", TINY_PATTERN, False)]
    g = torch.Generator().manual_seed(1)
    bad = 0
    for mname, pattern, strict in models:
        work = os.path.join(args.work, mname)
        model, ckpt = build(work, args.tekken, args.topk, 0, pattern)
        gguf = os.path.join(work, "tiny.gguf")
        subprocess.run([args.python, os.path.join(args.llama_cpp, "convert_hf_to_gguf.py"), ckpt, "--mistral-format",
                        "--no-mtp", "--outtype", "f32", "--outfile", gguf], check=True, stdout=subprocess.DEVNULL,
                       stderr=None if os.environ.get("VERBOSE") else subprocess.DEVNULL)
        for n in (12, args.topk, 3 * args.topk + 5):
            toks = torch.randint(1000, VOCAB, (n,), generator=g)
            out = os.path.join(work, "logits.bin")
            subprocess.run([args.driver, gguf, out, "full", "512", "0", *map(str, toks.tolist())], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            theirs = torch.from_numpy(np.fromfile(out, dtype=np.float32).reshape(n, VOCAB))
            with torch.no_grad():
                ours = model(toks, torch.arange(n))
            tok_err = (ours - theirs).abs().amax(-1) / theirs.abs().amax(-1)
            med, worst = float(tok_err.median()), float(tok_err.max())
            lp = float((ours.log_softmax(-1) - theirs.log_softmax(-1)).abs().amax(-1).max())
            agree = float((ours.argmax(-1) == theirs.argmax(-1)).float().mean())
            ok = worst <= 5e-4 if strict else (med <= 5e-3 and agree >= 0.9)
            bad += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] {mname} ({pattern}), {n} tokens{' (indexer top-k)' if n > args.topk else ''}: "
                  f"rel logit err per token median {med:.1e}, worst {worst:.1e}; max |dlogprob| {lp:.1e}; "
                  f"argmax agree {agree:.0%}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
