"""AdamW for the replicated LoRA adapters with the optimizer state sharded over the ranks (ZeRO-1).

Every LoRA tensor is a view into one flat fp32 buffer (padded to a multiple of world), and its
.grad a view into one flat gradient buffer: autograd accumulates in place (the backward of every
micro-batch adds into the same views), so the step needs no copies. A step:

  1. reduce-scatter the flat gradient (sum): each rank gets the full gradient of its slice;
  2. clip by the global norm (slice norms all-reduced);
  3. AdamW on its slice only (exp_avg / exp_avg_sq exist for the slice only: 1/world of the
     memory a replicated AdamW would hold);
  4. all-gather the slices: every rank has the updated adapters again.

Same math as a replicated AdamW on the summed gradient, element for element (AdamW is
per-element, weight decay included). Checkpoints hold the FULL state (gathered), so a run
can resume on another number of GPUs.
"""
import math

import torch
import torch.distributed as dist


class ShardedAdamW:
    def __init__(self, named_params, rank, world, lr, betas, eps, weight_decay, device, local_named_params=(),
                 local_bf16_state=False):
        """local_named_params: tensors only this rank has and trains (its experts' LoRA under expert
        parallelism): their gradients are already complete here (the owner computes every row of its
        experts), so no reduction; their own AdamW; the clipping norm is global over both kinds."""
        self.rank, self.world, self.device = rank, world, device
        self.names = [n for n, _ in named_params]
        self.params = [p for _, p in named_params]
        n = sum(p.numel() for p in self.params)
        self.numel = n
        self.per = -(-n // world)
        total = self.per * world
        self.flat = torch.zeros(total, dtype=torch.float32, device=device)
        self.flat_grad = torch.zeros(total, dtype=torch.float32, device=device)
        k = 0
        for p in self.params:
            m = p.numel()
            self.flat[k:k + m].copy_(p.data.reshape(-1).float())
            p.data = self.flat[k:k + m].view(p.shape)
            p.grad = self.flat_grad[k:k + m].view(p.shape)
            k += m
        lo = rank * self.per
        self.shard = torch.nn.Parameter(self.flat[lo:lo + self.per])   # shares storage with self.flat
        self.opt = torch.optim.AdamW([self.shard], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                     **({"fused": True} if device.type == "cuda" else {}))
        self.local_names = [n for n, _ in local_named_params]
        self.local = [p for _, p in local_named_params]
        self.local_opt = None
        if self.local and local_bf16_state:
            self.local_opt = AdamWBf16State(self.local, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                            seed=1000 + rank)
        elif self.local:
            self.local_opt = torch.optim.AdamW(self.local, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                               **({"fused": True} if device.type == "cuda" else {}))
        self.param_groups = self.opt.param_groups

    # ------------------------------------------------------------------ step
    def zero_grad(self):
        self.flat_grad.zero_()
        for p in self.local:
            p.grad = None
        for p, view in zip(self.params, self._grad_views()):
            if p.grad is None or p.grad.data_ptr() != view.data_ptr():
                p.grad = view  # something replaced the view: put it back

    def _grad_views(self):
        k = 0
        for p in self.params:
            m = p.numel()
            yield self.flat_grad[k:k + m].view(p.shape)
            k += m

    def check_grads_in_place(self):
        """True when autograd accumulated into the flat buffer (it replaces .grad only if a view
        does not fit: then the gradient would be lost)."""
        return all(p.grad is not None and p.grad.data_ptr() == v.data_ptr()
                   for p, v in zip(self.params, self._grad_views()))

    @torch.no_grad()
    def step(self, max_norm=None):
        """Returns the global gradient norm (before clipping)."""
        if not self.check_grads_in_place():
            raise RuntimeError("a LoRA gradient left the flat buffer (autograd replaced .grad): not reduced")
        lo = self.rank * self.per
        if self.world > 1:
            g = torch.empty(self.per, dtype=torch.float32, device=self.device)
            dist.reduce_scatter_tensor(g, self.flat_grad)
        else:
            g = self.flat_grad[lo:lo + self.per]
        sq = g.square().sum()
        local_g = [p.grad for p in self.local if p.grad is not None]
        if self.local:  # every rank adds its own experts' share (zero if it has none)
            sq = sq + (sum(t.float().square().sum() for t in local_g) if local_g else torch.zeros((), device=sq.device))
        if self.world > 1:
            dist.all_reduce(sq)
        norm = sq.sqrt()
        if max_norm:
            coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
            g.mul_(coef)
            for t in local_g:
                t.mul_(coef)
        self.shard.grad = g
        self.opt.step()
        self.shard.grad = None
        if self.local_opt is not None:
            for p in self.local:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            for gl in self.local_opt.param_groups:  # the scheduler drives self.opt: same LR here
                gl["lr"] = self.opt.param_groups[0]["lr"]
            self.local_opt.step()
        if self.world > 1:
            mine = self.flat[lo:lo + self.per].clone()
            dist.all_gather_into_tensor(self.flat, mine)
        return norm

    # ------------------------------------------------------------------ checkpoints
    def _gather(self, t):
        if self.world == 1:
            return t.clone()
        full = torch.empty(self.per * self.world, dtype=t.dtype, device=self.device)
        dist.all_gather_into_tensor(full, t.contiguous())
        return full

    def state_dict(self):
        """Full state (every rank must call it: collective); meaningful on rank 0."""
        st = self.opt.state.get(self.shard, {})
        if not st:
            z = torch.zeros(self.per, dtype=torch.float32, device=self.device)
            st = {"step": torch.zeros(()), "exp_avg": z, "exp_avg_sq": z}
        out = {"names": self.names, "shapes": [tuple(p.shape) for p in self.params],
               "step": float(st["step"]),
               "exp_avg": self._gather(st["exp_avg"])[:self.numel].cpu(),
               "exp_avg_sq": self._gather(st["exp_avg_sq"])[:self.numel].cpu(),
               "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in self.opt.param_groups]}
        return out

    def local_state_dict(self):
        """This rank's experts' optimizer state (no collective); saved per rank."""
        if self.local_opt is None:
            return None
        st = self.local_opt.state_dict()
        out = {"names": self.local_names, "shapes": [tuple(p.shape) for p in self.local], "state": st}
        if isinstance(self.local_opt, AdamWBf16State):  # its stochastic rounding: resume draws the same bits
            out["sr_gen"] = {str(d): g.get_state() for d, g in self.local_opt._gen.items()}
        return out

    def load_local_state_dict(self, sd):
        if self.local_opt is None:
            return
        if sd["names"] != self.local_names or [tuple(s) for s in sd["shapes"]] != [tuple(p.shape) for p in self.local]:
            raise ValueError("this rank's expert-LoRA optimizer state does not match (another GPU count or "
                             "expert_lora_r?)")
        self.local_opt.load_state_dict(sd["state"])
        if isinstance(self.local_opt, AdamWBf16State):
            for d, st in sd.get("sr_gen", {}).items():
                self.local_opt._generator(torch.device(d)).set_state(st)

    def load_state_dict(self, sd):
        if sd["names"] != self.names or [tuple(s) for s in sd["shapes"]] != [tuple(p.shape) for p in self.params]:
            raise ValueError("optimizer state does not match this run's LoRA tensors (lora_r / lora_groups changed?)")
        lo = self.rank * self.per
        hi = min(lo + self.per, self.numel)

        def mine(full):
            out = torch.zeros(self.per, dtype=torch.float32, device=self.device)
            if hi > lo:
                out[:hi - lo].copy_(full[lo:hi])
            return out

        step = torch.tensor(sd["step"], dtype=torch.float32,
                            device=self.device if self.device.type == "cuda" else "cpu")
        self.opt.state[self.shard] = {"step": step, "exp_avg": mine(sd["exp_avg"]), "exp_avg_sq": mine(sd["exp_avg_sq"])}
        for g, saved in zip(self.opt.param_groups, sd["param_groups"]):
            for k, v in saved.items():
                if k in ("betas", "eps", "weight_decay"):
                    g[k] = v

    def state_bytes(self):
        st = self.opt.state.get(self.shard, {})
        n = sum(t.numel() * t.element_size() for t in st.values() if torch.is_tensor(t))
        if self.local_opt is not None:
            n += sum(t.numel() * t.element_size() for s in self.local_opt.state.values() for t in s.values()
                     if torch.is_tensor(t))
        return n


def bf16_stochastic(x: torch.Tensor, generator=None) -> torch.Tensor:
    """fp32 -> bf16 with stochastic rounding: random bits added below bf16's last bit, then truncated
    (unbiased: tiny updates survive on average instead of being rounded away)."""
    xi = x.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, xi.shape, dtype=torch.int32, device=x.device, generator=generator)
    return ((xi + noise) & -65536).view(torch.float32).to(torch.bfloat16)


class AdamWBf16State(torch.optim.Optimizer):
    """AdamW whose two moments are STORED in bf16 (half the memory), computed in fp32, written back with
    stochastic rounding: with beta2 = 0.999 the second moment moves 0.1% per step, under bf16's 0.4%
    step, so round-to-nearest would freeze it. Parameters and gradients stay fp32."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, seed=0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._seed = seed
        self._gen = {}

    def _generator(self, device):
        if device not in self._gen:
            self._gen[device] = torch.Generator(device=device).manual_seed(self._seed)
        return self._gen[device]

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.zeros((), dtype=torch.float32)
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                st["step"] += 1
                t = float(st["step"])
                g = p.grad.float()
                m = st["exp_avg"].float().mul_(b1).add_(g, alpha=1 - b1)
                v = st["exp_avg_sq"].float().mul_(b2).addcmul_(g, g, value=1 - b2)
                if wd:
                    p.mul_(1 - lr * wd)
                denom = (v.sqrt() / math.sqrt(1 - b2 ** t)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
                gen = self._generator(p.device)
                st["exp_avg"] = bf16_stochastic(m, gen)
                st["exp_avg_sq"] = bf16_stochastic(v, gen)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)  # casts the moments to the params' fp32: back to bf16
        for st in self.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                if k in st:
                    st[k] = st[k].to(torch.bfloat16)
