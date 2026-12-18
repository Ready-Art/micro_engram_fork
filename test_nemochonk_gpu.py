"""
NemoChonk GPU kernels against the CPU-tested references (one GPU):  python test_nemochonk_gpu.py

  * GDP: flash-linear-attention's chunk_gated_delta_rule (with the R-step expansion) vs the
    token-by-token recurrence: outputs and the gradients of q, k, v, g, beta, at the release's
    head sizes (24 heads, k 128, v 64, 3 Householder steps), with packed documents.
  * Sparse MQA: SDPA with a boolean [T, T] mask + enable_gqa (what model.py runs) vs fp32 math.
  * Frozen MXFP4 expert matmul on GPU vs CPU.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.gdp import _fla_chunk, gdp_chunked, gdp_recurrent  # noqa: E402
from micro_engram.nemochonk.quant import dequant_mxfp4, mxfp4_linear, quant_mxfp4  # noqa: E402

RESULTS = []


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def check(name, err, tol):
    RESULTS.append((name, err <= tol, f"max rel err {err:.1e} (tol {tol:.0e})"))


def test_gdp(dev="cuda", fast=gdp_chunked):
    T, H, R, K, V = 300, 24, 3, 128, 64
    g0 = torch.Generator(device="cpu").manual_seed(0)
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g0) * sc)  # noqa: E731
    q, k, v = mk(T, H, K), mk(T, H, R, K), mk(T, H, R, V)
    g = -(torch.rand(T, H, generator=g0) * 0.5)
    beta = torch.rand(T, H, R, generator=g0)
    cu = torch.tensor([0, 37, 200, T], dtype=torch.int32)
    grad_out = mk(T, H, V)

    def run(fn, device, dtype):
        ts = [t.detach().to(device, dtype if i < 3 else torch.float32).clone().requires_grad_(True)
              for i, t in enumerate((q, k, v, g, beta))]
        o = fn(*ts, cu.to(device))
        (o.float() * grad_out.to(device)).sum().backward()
        return o.float().cpu(), [t.grad.float().cpu() for t in ts]

    o_ref, gr_ref = run(gdp_recurrent, "cpu", torch.float32)
    o_fla, gr_fla = run(fast, dev, torch.bfloat16)
    check("gdp fla: output (bf16 inputs)", rel(o_fla, o_ref), 2e-2)
    for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta"), gr_fla, gr_ref):
        check(f"gdp fla: {name}", rel(a, b), 5e-2)


def test_attention():
    torch.manual_seed(0)
    T, Hq, hd = 700, 16, 256
    q = torch.randn(1, Hq, T, hd, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 1, T, hd, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 1, T, hd, device="cuda", dtype=torch.bfloat16)
    idx = torch.arange(T, device="cuda")
    mask = (idx[None] <= idx[:, None]) & (torch.rand(T, T, device="cuda") < 0.5)
    mask |= torch.eye(T, dtype=torch.bool, device="cuda")
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    s = (q.float() @ k.float().transpose(-1, -2)) / hd ** 0.5
    ref = s.masked_fill(~mask, float("-inf")).softmax(-1) @ v.float()
    check("sparse MQA: SDPA bool mask + enable_gqa", rel(o, ref), 2e-2)


def test_mxfp4():
    w = torch.randn(4096, 768)
    p, s = quant_mxfp4(w)
    x = torch.randn(33, 768)
    ref = x @ dequant_mxfp4(p, s, torch.float32).t()
    y = mxfp4_linear(x.cuda().bfloat16(), p.cuda(), s.cuda())
    check("mxfp4 expert matmul on GPU", rel(y, ref), 2e-2)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        sys.exit("needs a GPU")
    if not _fla_chunk():
        sys.exit("flash-linear-attention is not importable (pip install flash-linear-attention)")
    import fla
    print(f"torch {torch.__version__}, fla {getattr(fla, '__version__', '?')}, {torch.cuda.get_device_name()}")
    for fn in (test_gdp, test_attention, test_mxfp4):
        fn()
    bad = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
        bad += not ok
    sys.exit(1 if bad else 0)
