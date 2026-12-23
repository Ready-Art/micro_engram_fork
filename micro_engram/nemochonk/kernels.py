"""Fused clamped ReLU^2 for bf16 on CUDA (Triton), forward and backward.

model.clamped_relu2 in eager PyTorch is five passes over [rows, 4096] (x.float(), / clamp, tanh, * clamp,
.to(bf16), relu, square) and autograd keeps two fp32 copies for the backward. In the routed experts it runs
on every (token, expert) row, three times per micro-batch: ~1/5 of the step's GPU time in small
elementwise kernels (profile 2026-12-19). Here one kernel each way, the same rounding points as eager:

  forward   c = bf16(clamp * tanh(x / clamp))   fp32 math, IEEE division, round-to-nearest-even
            y = bf16(relu(c)^2)                 the square rounded once (eager: bf16 op, fp32 inside)
  backward  g_r = bf16(g * 2 relu(c))           square backward, a bf16 op in eager
            g_c = g_r if c > 0 else 0           relu backward
            dx  = bf16((g_c * clamp) * (1 - t^2) / clamp)   fp32, t = tanh(x / clamp)

Only the input is saved (bf16): the backward recomputes t and c. `reference_backward` is the same formula
in PyTorch (CPU tests check it against autograd of the eager function; the GPU test checks the kernels).
"""
import torch

try:  # module level: Triton resolves `tl` / `libdevice` through the kernel's globals
    import triton
    import triton.language as tl
    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:  # older Triton
        from triton.language.extra import libdevice

    @triton.jit
    def _fwd(X, Y, N, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        t = libdevice.tanh(libdevice.div_rn(x, CLAMP))
        c = (t * CLAMP).to(tl.bfloat16).to(tl.float32)
        r = tl.maximum(c, 0.0)
        tl.store(Y + offs, (r * r).to(tl.bfloat16), mask=m)

    @triton.jit
    def _bwd(X, G, DX, N, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
        t = libdevice.tanh(libdevice.div_rn(x, CLAMP))
        c = (t * CLAMP).to(tl.bfloat16).to(tl.float32)
        r = tl.maximum(c, 0.0)
        g_r = (g * (r * 2.0)).to(tl.bfloat16).to(tl.float32)
        g_c = tl.where(c > 0.0, g_r, 0.0)
        d = libdevice.div_rn((g_c * CLAMP) * (1.0 - t * t), CLAMP)
        tl.store(DX + offs, d.to(tl.bfloat16), mask=m)

    _TRITON = (_fwd, _bwd)
except Exception:  # noqa: BLE001  -- no Triton: eager path
    _TRITON = False


def _triton():
    return _TRITON


BLOCK = 2048


class _ClampedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, clamp):
        fwd, _ = _triton()
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        fwd[(triton_cdiv(n, BLOCK),)](x, y, n, CLAMP=float(clamp), BLOCK=BLOCK)
        ctx.save_for_backward(x)
        ctx.clamp = float(clamp)
        return y

    @staticmethod
    def backward(ctx, g):
        _, bwd = _triton()
        (x,) = ctx.saved_tensors
        g = g.contiguous().to(x.dtype)
        dx = torch.empty_like(x)
        n = x.numel()
        bwd[(triton_cdiv(n, BLOCK),)](x, g, dx, n, CLAMP=ctx.clamp, BLOCK=BLOCK)
        return dx, None


def triton_cdiv(a, b):
    return -(-a // b)


def fused_available(x):
    return x.is_cuda and x.dtype == torch.bfloat16 and bool(_triton())


def clamped_relu2_fused(x, clamp):
    return _ClampedRelu2.apply(x, clamp)


def reference_backward(x, g, clamp):
    """The kernel's backward formula in PyTorch (bf16 x and g -> bf16 dx)."""
    xf = x.float()
    t = torch.tanh(xf / clamp)
    c = (t * clamp).to(torch.bfloat16).float()
    r = c.clamp_min(0)
    g_r = (g.float() * (r * 2)).to(torch.bfloat16).float()
    g_c = torch.where(c > 0, g_r, torch.zeros_like(g_r))
    return ((g_c * clamp) * (1 - t * t) / clamp).to(torch.bfloat16)
