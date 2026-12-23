"""`keep_every_epochs: 0.2` -- the same key in the three trainers (micro_engram.nemochonk.train,
micro_engram.train, and any Axolotl model through the QLoRA port plugin).

Two kinds of saves with opposite needs:
  checkpoint-N   to resume after a crash: only the newest matters (save_steps small, save_total_limit: 2)
  kept/          to compare or ship: one per 20% of an epoch, for good, without optimizer state

At every mark the trainer saves a checkpoint-N (also between two save_steps) and `keep_checkpoint` puts its
weights in output_dir/kept/epoch-0.20-step-330/, which no rotation touches. Hard links: no extra space
while checkpoint-N exists, and the data stays when it is rotated away. `fsync_tree` puts a checkpoint on
disk before an older one is deleted: files still in the page cache are lost in a power cut.
"""
import fnmatch
import math
import os
import shutil

KEPT_DIR = "kept"
# what only resuming needs (HF / Axolotl incl. FSDP's optimizer_0/, and micro_engram.nemochonk.train)
RESUME_ONLY = ("optimizer*", "scheduler*", "rng_state*", "scaler.pt", "trainer_state.json")


def milestone(every, before, after):
    """The multiple of `every` epochs crossed when training went from `before` to `after` (epochs), or None."""
    if not every:
        return None
    k = math.floor(after / every + 1e-6)
    return k * every if k > math.floor(before / every + 1e-6) else None


def _fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(folder):
    """Every file and folder under `folder`, and its entry in the parent, onto the disk."""
    for d, _, files in os.walk(folder):
        for f in files:
            _fsync(os.path.join(d, f))
        _fsync(d)
    _fsync(os.path.dirname(os.path.abspath(folder)))


def keep_checkpoint(ckpt, output_dir, mark, step, resume_only=RESUME_ONLY):
    """The checkpoint without its resume-only top-level entries -> output_dir/kept/epoch-<mark>-step-<step>
    (hard links; copies where the filesystem has none). Returns that folder."""
    dest = os.path.join(output_dir, KEPT_DIR, f"epoch-{mark:.2f}-step-{step}")
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)

    def skip(folder, names):
        top = os.path.abspath(folder) == os.path.abspath(ckpt)
        return [n for n in names if top and any(fnmatch.fnmatch(n, p) for p in resume_only)]

    def link(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copytree(ckpt, tmp, ignore=skip, copy_function=link)
    fsync_tree(tmp)
    shutil.rmtree(dest, ignore_errors=True)  # the same step saved again (resumed from before it)
    os.replace(tmp, dest)
    _fsync(os.path.dirname(dest))
    return dest


def hf_callback(every, callback_base, log=None):
    """TrainerCallback for the HF Trainer (so Axolotl, whatever the model): saves at every mark and keeps it."""
    import torch.distributed as dist

    class KeepEveryEpochs(callback_base):
        def __init__(self):
            self.last = None    # epoch at the previous step
            self.mark = None    # mark reached at this step, waiting for its save

        def on_step_end(self, args, state, control, **kw):
            now, step = float(state.epoch or 0), int(state.global_step)
            before = self.last if self.last is not None else now * (step - 1) / max(1, step)  # start / resume
            self.last = now
            self.mark = milestone(every, before, now)
            if self.mark is not None:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kw):
            if dist.is_available() and dist.is_initialized():
                dist.barrier()  # every rank's shards are written
            if state.is_world_process_zero:
                ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                if os.path.isdir(ckpt):
                    fsync_tree(ckpt)
                    if self.mark is not None:
                        d = keep_checkpoint(ckpt, args.output_dir, self.mark, state.global_step)
                        if log:
                            log(f"kept for good (no optimizer state): {d}")
            self.mark = None
            if dist.is_available() and dist.is_initialized():
                dist.barrier()  # nobody starts rotating or rewriting while rank 0 links

    return KeepEveryEpochs()
