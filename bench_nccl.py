"""
NCCL bandwidth on this machine: all_gather (the block gathers) vs all_to_all (the expert exchange), at the
sizes the NemoChonk trainer uses. Isolates transport speed from waiting-for-the-slowest-GPU.

    NCCL_P2P_LEVEL=SYS torchrun --nproc-per-node 6 bench_nccl.py
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P NCCL_P2P_LEVEL=SYS torchrun --nproc-per-node 6 bench_nccl.py 2>&1 | grep -E "via|Channel|GB/s|bench"

Prints, per size: time per call and GB/s per GPU (bytes this GPU sends) for all_to_all_single (even
split), all_gather_into_tensor, and all_to_all with uneven splits like the expert rows. NCCL_DEBUG=INFO
shows the transport per GPU pair (P2P/direct, P2P/CUMEM, SHM = through host memory).
"""
import os
import time

import torch
import torch.distributed as dist


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        print(f"[bench] {world} GPUs: " + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())))
    for mb in (8, 64, 256):
        n = mb * 2**20 // 2                                   # bf16 elements this GPU sends in total
        n -= n % world
        x = torch.randn(n, device=dev, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        t_a2a = bench(lambda: dist.all_to_all_single(out, x))
        part = torch.randn(n // world, device=dev, dtype=torch.bfloat16)
        full = torch.empty(n, device=dev, dtype=torch.bfloat16)
        t_ag = bench(lambda: dist.all_gather_into_tensor(full, part))
        # uneven splits, as the expert rows (+-30% per destination)
        g = torch.Generator().manual_seed(rank)
        w = 1 + 0.6 * (torch.rand(world, generator=g) - 0.5)
        send = (w / w.sum() * n).long()
        send[-1] = n - send[:-1].sum()
        recv = torch.empty_like(send.to(dev))
        dist.all_to_all_single(recv, send.to(dev))
        out2 = torch.empty(int(recv.sum()), device=dev, dtype=torch.bfloat16)
        t_un = bench(lambda: dist.all_to_all_single(out2, x, recv.tolist(), send.tolist()))
        sent = n * 2 * (world - 1) / world / 1e9              # GB leaving this GPU per call
        got_ag = n * 2 * (world - 1) / world / 1e9            # GB arriving per all_gather
        res = torch.tensor([t_a2a, t_ag, t_un], device=dev)
        dist.all_reduce(res, op=dist.ReduceOp.MAX)
        if rank == 0:
            a, b, c = res.tolist()
            print(f"[bench] {mb:4d} MB per GPU: all_to_all {a * 1e3:7.1f} ms ({sent / a:5.1f} GB/s) | "
                  f"all_gather {b * 1e3:7.1f} ms ({got_ag / b:5.1f} GB/s) | "
                  f"all_to_all uneven {c * 1e3:7.1f} ms ({sent / c:5.1f} GB/s)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
