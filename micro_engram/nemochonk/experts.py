"""Routed experts for training: grouped compute + expert parallelism (phase 4).

Profile of the first 6x3090 run (2026-12-19, one step = 3 x 8192 tokens): 28% of GPU time in the
all-gathers of whole blocks (the MXFP4 experts are 48 of the 57 GB), ~35% in the per-expert Python
loop (~130k FrozenMXFP4Linear calls per step, over a million small kernels; the CPU was busy the
whole step). Here:

  expert parallelism  every rank keeps experts [r*per, (r+1)*per) of every MoE layer for good (never
                      gathered). A block sends each (token, expert) row to the expert's owner
                      (all_to_all), the owner computes, the rows come back (all_to_all); the backward
                      does the same with the gradients. ~120 MB per MoE block instead of a 1.8 GB gather.
  grouped compute     the owner sorts its rows by expert, cuts them into tiles of at most TILE_ROWS
                      rows (a hot expert gets tens of thousands of rows from 6 GPUs: padding whole
                      experts to the busiest one OOMed, 2026-12-19) and runs `chunk` tiles at a time
                      as two padded bmm's (dequantized together, with a 256-entry byte -> two-values
                      table): tens of kernels per layer instead of thousands.

The backward recomputes per chunk (dequant + first matmul) instead of keeping [rows, 4096]
activations. Routing weights stay outside (the combine is plain autograd), so the gradient that
flows through the router's weights to the residual streams is unchanged.
"""
import torch
import torch.distributed as dist

from .quant import E2M1, e8m0_to_float

_LUT: dict = {}


def _byte_lut(device, dtype):
    """[256, 2]: byte -> (value of the low nibble, value of the high nibble)."""
    key = (torch.device(device), dtype)
    if key not in _LUT:
        t = torch.tensor(E2M1, dtype=torch.float32)
        b = torch.arange(256)
        _LUT[key] = torch.stack((t[b & 15], t[b >> 4]), dim=-1).to(device=device, dtype=dtype)
    return _LUT[key]


def dequant_mxfp4_fast(packed, scale, dtype=torch.bfloat16):
    """Same values as quant.dequant_mxfp4 (E2M1 x power of two is exact in bf16), one lookup per byte."""
    *lead, rows, half = packed.shape
    cols = half * 2
    vals = _byte_lut(packed.device, dtype)[packed.int()]                 # [..., rows, half, 2]
    vals = vals.reshape(*lead, rows, cols // 32, 32)
    s = e8m0_to_float(scale).to(dtype).unsqueeze(-1)                     # powers of two: exact in bf16
    return (vals * s).reshape(*lead, rows, cols)


TILE_ROWS = 2048  # rows of one expert per bmm slot: a hot expert (tens of thousands of rows) is split


def _tiles(counts, tile_rows):
    """(expert, first row, end row) pieces of at most tile_rows rows of the expert-sorted rows,
    longest first (so a group of consecutive tiles pads little)."""
    out, start = [], 0
    for e, c in enumerate(counts):
        for s in range(start, start + c, tile_rows):
            out.append((e, s, min(s + tile_rows, start + c)))
        start += c
    out.sort(key=lambda t: t[1] - t[2])
    return out


def _tile_groups(counts, chunk, tile_rows, device):
    """Per group of up to `chunk` tiles: (expert ids [G], cap, row index [n] into the sorted rows,
    slot [n], position in slot [n]). Memory per group <= chunk x tile_rows rows, whatever the load."""
    import numpy as np

    tiles = _tiles(counts, tile_rows)
    for g in range(0, len(tiles), chunk):
        group = tiles[g:g + chunk]
        cap = max(e - s for _, s, e in group)
        rows = np.concatenate([np.arange(s, e) for _, s, e in group])
        slot = np.concatenate([np.full(e - s, j) for j, (_, s, e) in enumerate(group)])
        within = np.concatenate([np.arange(e - s) for _, s, e in group])
        idx = torch.from_numpy(np.stack([rows, slot, within])).to(device, non_blocking=True)
        experts = torch.tensor([t[0] for t in group], device=device)
        yield experts, cap, idx[0], idx[1], idx[2]


def _chunk_forward(rows_x, slot, within, cap, W1, W2, clamp):
    from .model import clamped_relu2

    G = W1.shape[0]
    Xp = rows_x.new_zeros(G, cap, rows_x.shape[1])
    Xp[slot, within] = rows_x
    pre = torch.bmm(Xp, W1.transpose(1, 2))
    h = clamped_relu2(pre, clamp)
    del pre
    return Xp, torch.bmm(h, W2.transpose(1, 2))


def expert_mlp(x, eid, w, clamp, chunk=8, grad_y=None, tile_rows=TILE_ROWS):
    """Rows x [n, L] for local experts eid [n] (0 .. E_local-1), w = (w1_packed, w1_scale, w2_packed,
    w2_scale) of the local experts. Returns y [n, L]; with grad_y, returns dL/dx [n, L] instead
    (recomputing each group under autograd: the same ops as the forward)."""
    w1p, w1s, w2p, w2s = w
    E = w1p.shape[0]
    n = x.shape[0]
    out = torch.empty_like(x)
    if n == 0:
        return out
    order = torch.argsort(eid, stable=True)
    xs = x[order]
    gs = grad_y[order] if grad_y is not None else None
    counts = torch.bincount(eid, minlength=E).tolist()
    res = torch.empty_like(xs)
    for experts, cap, rows, slot, within in _tile_groups(counts, chunk, tile_rows, x.device):
        W1 = dequant_mxfp4_fast(w1p[experts], w1s[experts], x.dtype)
        W2 = dequant_mxfp4_fast(w2p[experts], w2s[experts], x.dtype)
        if grad_y is None:
            with torch.no_grad():
                _, Y = _chunk_forward(xs[rows], slot, within, cap, W1, W2, clamp)
            res[rows] = Y[slot, within]
        else:
            with torch.enable_grad():
                rx = xs[rows].detach().requires_grad_(True)
                _, Y = _chunk_forward(rx, slot, within, cap, W1, W2, clamp)
                gY = torch.zeros_like(Y)
                gY[slot, within] = gs[rows]
                (g_rows,) = torch.autograd.grad(Y, rx, gY)
            res[rows] = g_rows
        del W1, W2, Y
    out[order] = res
    return out


class EPContext:
    """This rank's experts of one MoE layer and how to reach the others."""

    def __init__(self, rank, world, n_experts, clamp, chunk=8):
        self.rank, self.world, self.clamp, self.chunk = rank, world, clamp, chunk
        self.per = -(-n_experts // world)
        self.lo = min(rank * self.per, n_experts)
        self.n_local = max(0, min(self.per, n_experts - self.lo))

    @property
    def group(self):
        from ..rows import _group
        return _group(self.world)


def _a2a(x, recv, send, group):
    if group is None:
        return x
    out = x.new_empty((sum(recv),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), recv, send, group=group)
    return out


class _ExpertParallel(torch.autograd.Function):
    """Rows x [N, L] (one per (token, expert) assignment) with global expert ids [N] -> expert outputs
    [N, L], computed by the experts' owners. Collective: every rank calls it at the same point."""

    @staticmethod
    def forward(ctx, x, eid, ep, w):
        group = ep.group if ep.world > 1 else None
        owner = eid // ep.per
        order = torch.argsort(owner, stable=True)
        send_t = torch.bincount(owner, minlength=ep.world)
        if group is not None:
            recv_t = torch.empty_like(send_t)
            dist.all_to_all_single(recv_t, send_t, group=group)
        else:
            recv_t = send_t
        send, recv = send_t.tolist(), recv_t.tolist()
        x_recv = _a2a(x[order], recv, send, group)
        e_recv = _a2a((eid - owner * ep.per)[order], recv, send, group)
        y_recv = expert_mlp(x_recv, e_recv, w, ep.clamp, ep.chunk)
        y_sorted = _a2a(y_recv, send, recv, group)
        y = torch.empty_like(x)
        y[order] = y_sorted
        ctx.ep, ctx.w, ctx.send, ctx.recv = ep, w, send, recv
        ctx.save_for_backward(x_recv, e_recv, order)
        return y

    @staticmethod
    def backward(ctx, gy):
        x_recv, e_recv, order = ctx.saved_tensors
        ep = ctx.ep
        group = ep.group if ep.world > 1 else None
        g_recv = _a2a(gy.to(x_recv.dtype)[order], ctx.recv, ctx.send, group)
        gx_recv = expert_mlp(x_recv, e_recv, ctx.w, ep.clamp, ep.chunk, grad_y=g_recv)
        gx_sorted = _a2a(gx_recv, ctx.send, ctx.recv, group)
        gx = torch.empty_like(gx_sorted)
        gx[order] = gx_sorted
        return gx, None, None, None


def routed_experts_ep(module, x, ids, weights):
    """RoutedExperts.forward with expert parallelism: x [T, L], ids [T, k], weights [T, k] fp32."""
    T, k = ids.shape
    tok = torch.arange(T, device=x.device).repeat_interleave(k)
    w = (module.w1_packed, module.w1_scale, module.w2_packed, module.w2_scale)
    y = _ExpertParallel.apply(x[tok], ids.reshape(-1), module.ep, w)
    out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=x.device)
    out = out.index_add(0, tok, y.float() * weights.reshape(-1, 1))
    return out.to(x.dtype)
