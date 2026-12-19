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
    w2_scale) of the local experts. Returns y [n, L]; with grad_y, returns (dL/dx [n, L], y [n, L])
    (recomputing each group under autograd: the same ops as the forward)."""
    w1p, w1s, w2p, w2s = w
    E = w1p.shape[0]
    n = x.shape[0]
    out = torch.empty_like(x)
    if n == 0:
        return out if grad_y is None else (out, torch.empty_like(x))
    order = torch.argsort(eid, stable=True)
    xs = x[order]
    gs = grad_y[order] if grad_y is not None else None
    counts = torch.bincount(eid, minlength=E).tolist()
    res = torch.empty_like(xs)
    res_y = torch.empty_like(xs) if grad_y is not None else None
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
            res_y[rows] = Y.detach()[slot, within]
        del W1, W2, Y
    out[order] = res
    if grad_y is None:
        return out
    y = torch.empty_like(x)
    y[order] = res_y
    return out, y


class EPContext:
    """This rank's experts of one MoE layer and how to reach the others."""

    def __init__(self, rank, world, n_experts, clamp, chunk=8, combine="fp32"):
        self.rank, self.world, self.clamp, self.chunk = rank, world, clamp, chunk
        # the owner's partial sums (its experts of a token, weighted) go back in fp32: exactly the plain
        # model's fp32 combine. bf16 halves that exchange but rounds each rank's share once more.
        if combine not in ("fp32", "bf16"):
            raise ValueError(f"expert_combine must be fp32 or bf16, not {combine!r}")
        self.combine_fp32 = combine == "fp32"
        self.per = -(-n_experts // world)
        self.lo = min(rank * self.per, n_experts)
        self.n_local = max(0, min(self.per, n_experts - self.lo))
        self.rows_received = 0  # (token, expert) rows this rank computed: load-imbalance stat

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
    """out [T, L] = sum_j weights[t, j] * expert_{ids[t, j]}(x[t]), the experts computed by their owners.

    One row per (token, owner rank), not per (token, expert): a token's k experts sit on ~5 of 6
    ranks, so this halves every exchange. The owner applies the routing weights and sums its
    experts in fp32 before sending back (fp32 by default: the plain model's exact combine; bf16 with
    expert_combine: bf16, half the bytes); in the backward it computes the
    gradient of the input rows and of the routing weights (<g, y_e>). Collective: every rank calls
    it at the same point."""

    @staticmethod
    def forward(ctx, x, ids, weights, ep, w):
        group = ep.group if ep.world > 1 else None
        T, k = ids.shape
        owner = ids // ep.per                                                   # [T, k]
        key = torch.arange(T, device=x.device)[:, None] * ep.world + owner
        uniq, inv = torch.unique(key.reshape(-1), return_inverse=True)          # (token, owner) pairs
        P = uniq.numel()
        pair_tok, pair_owner = uniq // ep.world, uniq % ep.world
        slot = torch.arange(k, device=x.device).repeat(T)
        meta = torch.full((P, 2 * k), -1.0, dtype=torch.float32, device=x.device)
        meta[inv, slot] = (ids - owner * ep.per).reshape(-1).float()           # local expert id per slot
        meta[inv, k + slot] = weights.reshape(-1).float()                      # its routing weight
        order = torch.argsort(pair_owner, stable=True)
        send_t = torch.bincount(pair_owner, minlength=ep.world)
        if group is not None:
            recv_t = torch.empty_like(send_t)
            dist.all_to_all_single(recv_t, send_t, group=group)
        else:
            recv_t = send_t
        send, recv = send_t.tolist(), recv_t.tolist()
        xr = _a2a(x[pair_tok[order]], recv, send, group)                       # [R, L]
        mr = _a2a(meta[order], recv, send, group)                              # [R, 2k]
        ar, aj = (mr[:, :k] >= 0).nonzero(as_tuple=True)                       # assignments on this rank
        e = mr[ar, aj].long()
        wa = mr[ar, k + aj]
        y = expert_mlp(xr[ar], e, w, ep.clamp, ep.chunk)
        yr = torch.zeros(xr.shape, dtype=torch.float32, device=x.device)
        yr.index_add_(0, ar, y.float() * wa[:, None])
        yb = _a2a(yr if ep.combine_fp32 else yr.to(x.dtype), send, recv, group)                           # back, in send order
        out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=x.device)
        out.index_add_(0, pair_tok[order], yb.float())
        ep.rows_received += int(ar.numel())
        ctx.ep, ctx.w, ctx.send, ctx.recv, ctx.k = ep, w, send, recv, k
        ctx.save_for_backward(xr, ar, aj, e, wa, order, pair_tok, inv, slot)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        xr, ar, aj, e, wa, order, pair_tok, inv, slot = ctx.saved_tensors
        ep, k = ctx.ep, ctx.k
        group = ep.group if ep.world > 1 else None
        gr = _a2a(g.to(xr.dtype)[pair_tok[order]], ctx.recv, ctx.send, group)  # [R, L]
        ga = gr[ar]                                                             # dL/d(out row) per assignment
        gy = (ga.float() * wa[:, None]).to(xr.dtype)                            # dL/dy_e = w_e g
        gx_a, y = expert_mlp(xr[ar], e, ctx.w, ep.clamp, ep.chunk, grad_y=gy)
        gxr = torch.zeros(xr.shape, dtype=torch.float32, device=xr.device)
        gxr.index_add_(0, ar, gx_a.float())
        gwr = torch.zeros(xr.shape[0], k, dtype=torch.float32, device=xr.device)
        gwr[ar, aj] = (ga.float() * y.float()).sum(-1)                         # dL/dw_e = <g, y_e>
        gxb = _a2a(gxr if ep.combine_fp32 else gxr.to(xr.dtype), ctx.send, ctx.recv, group)
        gwb = _a2a(gwr, ctx.send, ctx.recv, group)
        T = g.shape[0]
        gx = torch.zeros(T, xr.shape[1], dtype=torch.float32, device=xr.device)
        gx.index_add_(0, pair_tok[order], gxb.float())
        gw_pairs = torch.empty_like(gwb)
        gw_pairs[order] = gwb                                                   # back to pair order
        gw = gw_pairs[inv, slot].reshape(T, k)
        return gx.to(g.dtype), None, gw, None, None


def routed_experts_ep(module, x, ids, weights):
    """RoutedExperts.forward with expert parallelism: x [T, L], ids [T, k], weights [T, k] fp32."""
    w = (module.w1_packed, module.w1_scale, module.w2_packed, module.w2_scale)
    return _ExpertParallel.apply(x, ids, weights, module.ep, w)
