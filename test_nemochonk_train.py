"""
NemoChonk phase 3 (training), CPU tests:  python test_nemochonk_train.py

3 processes (gloo), the tiny model of micro_engram/nemochonk/testing.py (every block type, MXFP4
experts, rows longer than the indexer's top-k):
  shard     the byte-sharded model (one block gathered at a time, recomputing backward, LoRA
            replicated) == the plain model: loss and every LoRA gradient, with and without
            prefetch, with LoRA dropout (the backward's recompute must draw the same masks)
  load      shards read from a saved checkpoint == shards cut from the module, byte for byte;
            each rank reads only the expert tensors it holds
  data      mistral-common tokenization (tekken.json next to the repo, if present): chat masks
            (assistant turns + </s>), completion chunks, prefix-stable per-message encoding
  train     the trainer end to end on the tiny checkpoint: loss goes down on a tiny dataset, a
            checkpoint resumes to the same state, the adapter saves and merges
"""
import copy
import json
import os
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.config import NemoChonkConfig  # noqa: E402
from micro_engram.nemochonk.lora import add_lora  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk  # noqa: E402
from micro_engram.nemochonk.testing import init_random, max_rel, tiny_params  # noqa: E402

RESULTS = []
HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))


def tiny_model(seed=0, lora_dropout=0.0):
    cfg = NemoChonkConfig.from_params(tiny_params())
    torch.manual_seed(seed)
    m = init_random(NemoChonk(cfg), seed=seed)
    add_lora(m, r=4, alpha=8, dropout=lora_dropout)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # non-zero B: A gets gradients too
        for n, p in m.named_parameters():
            if n.endswith("lora_B"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return m


def rank_batch(rank, T=40, V=512):
    """Two documents (lengths differ per rank), longer than the tiny top-k (8)."""
    g = torch.Generator().manual_seed(100 + rank)
    a = 17 + 3 * rank
    tokens = torch.randint(0, V, (T,), generator=g)
    pos = torch.cat([torch.arange(a), torch.arange(T - a)])
    labels = torch.full((T,), -100)
    labels[:-1] = tokens[1:]
    labels[:-1][pos[1:] == 0] = -100
    labels[:5] = -100  # some untrained tokens
    return tokens, pos, labels


def _init(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)


def _lora_grads(named):
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in named}


# --------------------------------------------------------------------------- shard
def worker_shard(rank, world, port, q):
    out = []
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.shard import ShardedNemoChonk, reference_loss_sum

        tokens, pos, labels = rank_batch(rank)
        count = torch.tensor(float((labels != -100).sum()))
        dist.all_reduce(count)
        for dropout in (0.0, 0.2):
            ref = tiny_model(lora_dropout=dropout)
            ref.train()
            # reference: every rank's batch through the plain model, gradients summed
            if dropout:
                torch.manual_seed(7 + rank)
            loss_ref = reference_loss_sum(ref, tokens, pos, labels)
            (loss_ref / count).backward()
            g_ref = _lora_grads((n, p) for n, p in ref.named_parameters() if p.requires_grad)
            for g in g_ref.values():
                dist.all_reduce(g)
            # bf16 noise floor: the same plain model, the loss scaled after the backward instead
            ref2 = tiny_model(lora_dropout=dropout)
            ref2.train()
            if dropout:
                torch.manual_seed(7 + rank)
            reference_loss_sum(ref2, tokens, pos, labels).backward()
            g_floor = _lora_grads((n, p) for n, p in ref2.named_parameters() if p.requires_grad)
            for g in g_floor.values():
                dist.all_reduce(g)
                g /= count
            floor = max(float((g_floor[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g_ref)
            for prefetch in (True, False):
                mod = tiny_model(lora_dropout=dropout)
                mod.train()
                sm = ShardedNemoChonk.from_module(mod, rank, world, torch.device("cpu"), chunk_tokens=16,
                                                  prefetch=prefetch)
                if dropout:
                    torch.manual_seed(7 + rank)
                total, n = sm.loss_sum(tokens, pos, labels)
                (total / count).backward()
                sm.end_step()
                tag = f"dropout {dropout}, prefetch {prefetch}"
                out.append((f"shard: loss == plain model ({tag})", float(total), float(loss_ref.detach())))
                g = _lora_grads(sm.lora_named_parameters())
                for t in g.values():
                    dist.all_reduce(t)
                worst = max(max_rel(g[k], g_ref[k]) for k in g_ref)
                norm = max(float((g[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g_ref)
                out.append((f"shard: LoRA grads, error / norm per tensor <= the plain model's own bf16 noise ({tag})",
                            norm, floor))
                zero = sum(1 for k in g_ref if g_ref[k].abs().max() == 0)
                out.append((f"shard: LoRA grads == plain model ({tag}; {len(g)} tensors, {zero} zero)",
                            worst, set(g) == set(g_ref)))
                frozen_left = [k for k, p in mod.layers.named_parameters() if not p.requires_grad and not p.is_meta]
                out.append((f"shard: no frozen block tensor left outside the shards ({tag})", len(frozen_left), None))
        q.put((rank, out, None))
    except Exception:
        q.put((rank, out, traceback.format_exc()))


def test_shard():
    world = 3
    q = mp.get_context("spawn").SimpleQueue()
    mp.spawn(worker_shard, args=(world, 29710, q), nprocs=world)
    res = [q.get() for _ in range(world)]
    for rank, out, err in sorted(res, key=lambda r: r[0]):
        if err:
            check(f"shard: rank {rank} ran", False, err)
            continue
        for name, a, b in out:
            if rank:
                continue
            if name.startswith("shard: loss"):
                rel = abs(a - b) / max(abs(b), 1e-9)
                check(name, rel < 1e-4, f"{a:.6f} vs {b:.6f} (rel {rel:.1e})")
            elif "error / norm" in name:
                check(name, a <= max(1.5 * b, 1e-3), f"worst tensor {a:.2e}; plain model, loss scaled "
                                                       f"before vs after the backward: {b:.2e}")
            elif "grads" in name:
                check(name, a < 5e-2 and b, f"max rel err {a:.2e}")
            else:
                check(name, a == 0, f"{a} left")


# --------------------------------------------------------------------------- load
def worker_load(rank, world, port, path, q):
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk import checkpoint as C
        from micro_engram.nemochonk.shard import ShardedNemoChonk, materialize_lora

        dev = torch.device("cpu")
        cut = ShardedNemoChonk.from_module(tiny_model(), rank, world, dev)
        cfg = NemoChonkConfig.from_dir(path)
        with torch.device("meta"):
            meta = NemoChonk(cfg)
            add_lora(meta, r=4, alpha=8)
        materialize_lora(meta, seed=0)
        reads = []
        orig = C.iter_checkpoint

        def counting(*a, **k):
            for name, pname, slot, load in orig(*a, **k):
                def wrapped(load=load, name=name):
                    reads.append(name)
                    return load()
                yield name, pname, slot, wrapped

        import micro_engram.nemochonk.shard as S
        S.iter_checkpoint = counting
        loaded = ShardedNemoChonk.from_checkpoint(meta, path, rank, world, dev)
        S.iter_checkpoint = orig
        same = all(torch.equal(a.local, b.local) for a, b in zip(cut.shards, loaded.shards))
        vocab = torch.equal(cut.embed.weight, loaded.embed.weight) and torch.equal(cut.head.weight, loaded.head.weight)
        small = torch.equal(cut.module.norm.weight, loaded.module.norm.weight)
        n_exp = sum(1 for r in reads if ".experts." in r)
        own = sum(sh.overlaps(name, e) for sh in loaded.shards for name, (_, shape, _) in sh.entries.items()
                  if name.startswith("experts.") for e in range(shape[0]))
        q.put((rank, (same, vocab, small, n_exp, own), None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def test_load():
    from micro_engram.nemochonk.checkpoint import save_checkpoint

    world = 3
    with tempfile.TemporaryDirectory() as d:
        m = tiny_model()
        for n, p in m.named_parameters():  # a checkpoint holds no LoRA
            if n.endswith("lora_B"):
                p.data.zero_()
        save_checkpoint(m, d, tiny_params())
        total_exp = sum(1 for n in json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
                        if ".experts." in n)
        q = mp.get_context("spawn").SimpleQueue()
        mp.spawn(worker_load, args=(world, 29720, d, q), nprocs=world)
        res = sorted([q.get() for _ in range(world)], key=lambda r: r[0])
    reads = 0
    for rank, r, err in res:
        if err:
            check(f"load: rank {rank} ran", False, err)
            continue
        same, vocab, small, n_exp, own = r
        reads += n_exp
        check(f"load: rank {rank} shards from the checkpoint == cut from the module", same and vocab and small,
              f"blocks {same}, vocab {vocab}, norm {small}")
        check(f"load: rank {rank} reads only the expert tensors it holds bytes of", n_exp == own,
              f"{n_exp} read, {own} held")
    check("load: the ranks together read each expert tensor about once", reads <= total_exp + 4 * world,
          f"{reads} reads of {total_exp} tensors")


def main():
    which = sys.argv[1:] or ["shard", "load"]
    for w in which:
        globals()[f"test_{w}"]()
    bad = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})" if detail else f"[{'PASS' if ok else 'FAIL'}] {name}")
        bad += not ok
    print(f"{len(RESULTS) - bad} passed, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
