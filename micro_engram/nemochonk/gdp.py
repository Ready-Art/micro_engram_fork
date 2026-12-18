"""Gated DeltaProduct: the recurrence of NemoChonk's `M` mixers, for packed rows.

Per token t of a document, with state S [heads, v_dim, k_dim] (fp32, zero at document start):

    S <- exp(g_t) * S                                   (decay, once per token)
    for j in 0..R-1:  k = l2norm(k_tj)                  (R = num_householder = 3)
                      S <- S + beta_tj * (v_tj - S k) k^T
    o_t = S l2norm(q_t) / sqrt(k_dim)

(vLLM fork: tests/models/nemotron_shortcut/test_gdp_kernels.py `_step`; mistral_large5 gdp.py.)

Two implementations:
  `gdp_recurrent`  token by token in PyTorch. Exact reference; autograd works; CPU tests.
  `gdp_chunked`    flash-linear-attention's `chunk_gated_delta_rule` (Triton, with backward),
                   on the token's R updates laid out as R consecutive delta-rule steps, the
                   way vLLM runs it on GPUs without cuDNN: only the first step decays, only
                   the last one reads with q.
"""
import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def doc_starts_from_positions(pos: torch.Tensor) -> torch.Tensor:
    """cu_seqlens [docs+1] from per-token positions in their document (0 = document start)."""
    starts = torch.nonzero(pos == 0).flatten()
    if starts.numel() == 0 or starts[0] != 0:
        raise ValueError("a packed row must start a document at token 0")
    return torch.cat([starts, starts.new_tensor([pos.numel()])]).to(torch.int32)


def causal_conv_silu(x: torch.Tensor, weight: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv over tokens + SiLU, restarted at every document.

    x [T, C], weight [C, W] (tap W-1 = current token), pos [T] = position in the document.
    Matches causal_conv1d_fn (fp32 accumulation, output in x's dtype).
    """
    width = weight.shape[1]
    xf, wf = x.float(), weight.float()
    out = xf * wf[:, width - 1]
    for s in range(1, width):
        shifted = F.pad(xf[:-s], (0, 0, s, 0))
        shifted = shifted * (pos >= s).unsqueeze(-1)
        out = out + shifted * wf[:, width - 1 - s]
    return F.silu(out).to(x.dtype)


def gdp_recurrent(q, k, v, g, beta, cu_seqlens):
    """q [T,H,K], k [T,H,R,K], v [T,H,R,V], g [T,H] log decay, beta [T,H,R] -> o [T,H,V] fp32."""
    T, H, R, K = k.shape
    V = v.shape[-1]
    qn, kn = l2norm(q), l2norm(k)
    vf, gf, bf = v.float(), g.float(), beta.float()
    outs = []
    bounds = cu_seqlens.tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        S = q.new_zeros(H, V, K, dtype=torch.float32)
        for t in range(a, b):
            S = S * gf[t].exp()[:, None, None]
            for j in range(R):
                kj = kn[t, :, j]
                resid = vf[t, :, j] - torch.einsum("hvk,hk->hv", S, kj)
                S = S + (bf[t, :, j, None] * resid)[:, :, None] * kj[:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", S, qn[t]) / K ** 0.5)
    return torch.stack(outs)


def expand_householder(q, k, v, g, beta):
    """Each token's R updates as R consecutive gated delta-rule steps, [1, T*R, H, *]."""
    T, H, R, _ = k.shape
    eq = q.new_zeros(T, R, *q.shape[1:])
    eq[:, -1] = q
    eg = g.new_zeros(T, R, H)
    eg[:, 0] = g
    return (eq.flatten(0, 1)[None], k.transpose(1, 2).flatten(0, 1)[None],
            v.transpose(1, 2).flatten(0, 1)[None], eg.flatten(0, 1)[None],
            beta.transpose(1, 2).flatten(0, 1)[None])


def delta_rule_recurrent(q, k, v, g, beta, cu_seqlens):
    """Plain gated delta rule over [1, steps, H, *] (q/k l2-normed inside), for testing the
    expansion that `gdp_chunked` hands to fla."""
    q, k, v, g, beta = q[0], k[0], v[0], g[0], beta[0]
    H, K, V = q.shape[1], q.shape[2], v.shape[2]
    qn, kn = l2norm(q), l2norm(k)
    outs = []
    bounds = cu_seqlens.tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        S = q.new_zeros(H, V, K, dtype=torch.float32)
        for t in range(a, b):
            S = S * g[t].float().exp()[:, None, None]
            resid = v[t].float() - torch.einsum("hvk,hk->hv", S, kn[t])
            S = S + (beta[t].float()[:, None] * resid)[:, :, None] * kn[t][:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", S, qn[t]) / K ** 0.5)
    return torch.stack(outs)[None]


_FLA = None


def _fla_chunk():
    global _FLA
    if _FLA is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            _FLA = chunk_gated_delta_rule
        except ImportError:
            _FLA = False
    return _FLA


def gdp_chunked(q, k, v, g, beta, cu_seqlens):
    """GPU path through fla (bf16 q/k/v, fp32 g/beta, fp32 state inside the kernel)."""
    fn = _fla_chunk()
    if not fn:
        raise RuntimeError("flash-linear-attention is required for the GDP mixers on GPU (pip install flash-linear-attention)")
    R = k.shape[2]
    eq, ek, ev, eg, eb = expand_householder(q, k, v, g.float(), beta.float())
    o, _ = fn(q=eq, k=ek, v=ev, g=eg, beta=eb, output_final_state=False,
              cu_seqlens=cu_seqlens.long() * R,
              use_qk_l2norm_in_kernel=True)
    return o[0].unflatten(0, (-1, R))[:, -1]


def gdp(q, k, v, g, beta, cu_seqlens, impl: str = "auto"):
    if impl == "auto":
        impl = "chunked" if q.is_cuda and _fla_chunk() else "recurrent"
    if impl == "chunked":
        return gdp_chunked(q, k, v, g, beta, cu_seqlens)
    return gdp_recurrent(q, k, v, g, beta, cu_seqlens)
