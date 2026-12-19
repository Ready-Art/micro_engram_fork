"""
Merge a NemoChonk LoRA adapter (micro_engram.nemochonk.train output) into the base, written as a
Mistral-format folder (bf16 trunk, the experts' original MXFP4 bytes) that llama.cpp's converter
reads as is:

    python merge_nemochonk_lora.py /path/to/NemoChonk-Nano-95B-A7B-Preview /path/to/run_or_checkpoint /path/to/out

merge_lora.py (the owner's usual merge command) detects a NemoChonk adapter and calls this, so
`python merge_lora.py <base> <adapter> <out> [--scale N]` works the same.

Needs the whole model in CPU RAM (~57 GB). tekken.json (and the other small files) are copied.
"""
import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from micro_engram.nemochonk.config import NemoChonkConfig  # noqa: E402
from micro_engram.nemochonk.lora import add_lora  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk  # noqa: E402
from micro_engram.nemochonk.train import ADAPTER_CONFIG, load_adapter_into  # noqa: E402


def merge(base, adapter, out, scale=1.0):
    """`scale`: extra multiplier on the LoRA update (merge_lora.py's --scale)."""
    with open(os.path.join(adapter, ADAPTER_CONFIG)) as f:
        ac = json.load(f)
    with open(os.path.join(base, "params.json")) as f:
        params = json.load(f)
    model = NemoChonk(NemoChonkConfig.from_params(params))
    load_checkpoint(model, base)
    add_lora(model, ac["lora_groups"], r=ac["r"], alpha=ac["alpha"], rslora=ac.get("rslora", False))
    load_adapter_into([(n, p) for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))], adapter)
    if scale != 1.0:
        for m in model.modules():
            if getattr(m, "lora_A", None) is not None:
                m.lora_scale *= scale
    with torch.no_grad():
        save_checkpoint(model, out, params)
    for f in os.listdir(base):
        if f.endswith((".json", ".jinja", ".model")) and not f.startswith(("params", "consolidated")):
            shutil.copy2(os.path.join(base, f), os.path.join(out, f))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("adapter", help="the run's output_dir or one of its checkpoint-N folders")
    ap.add_argument("out")
    a = ap.parse_args()
    merge(a.base, a.adapter, a.out)
    print(f"merged into {a.out}")


if __name__ == "__main__":
    main()
