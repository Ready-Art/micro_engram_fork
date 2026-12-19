"""
See exactly what a NemoChonk run trains on: the tokenized samples the trainer uses (same config,
same code, same cache), decoded with the special tokens visible and the trained tokens marked.

    python inspect_nemochonk_data.py configs/nemochonk_lora.yaml                  # 3 random samples, terminal
    python inspect_nemochonk_data.py configs/nemochonk_lora.yaml --n 20 --html masks.html
    python inspect_nemochonk_data.py configs/nemochonk_lora.yaml --index 0 5 17   # given samples

Terminal: trained text in green, untrained dim; HTML: trained text highlighted, token boundaries
on hover. Prints the summary first: samples, lengths, how many tokens are trained, and how many
samples have a [THINK] block. Needs no GPU and no weights (tekken.json from base_model only).
"""
import argparse
import html
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.data import Tekken, prepare  # noqa: E402
from micro_engram.nemochonk.train import load_config  # noqa: E402

GREEN, DIM, RESET = "\033[32m", "\033[2m", "\033[0m"


def runs(tok, ids, mask):
    """[(trained, text, [token texts])] over maximal runs of equal mask."""
    out, a = [], 0
    for b in range(1, len(ids) + 1):
        if b == len(ids) or mask[b] != mask[a]:
            pieces = [tok.raw.decode([int(t)], special_token_policy="keep") for t in ids[a:b]]
            out.append((bool(mask[a]), "".join(pieces), pieces))
            a = b
    return out


def summary(samples, think_id):
    lens = samples.lengths()
    trained = int(samples.trained.sum())
    total = int(len(samples.tokens))
    n_think = sum(1 for i in range(len(samples)) if think_id in samples.get(i)[0]) if think_id is not None else 0
    pct = np.percentile(lens, [50, 90, 99]).astype(int)
    return (f"{len(samples):,} samples, {total:,} tokens, {trained:,} trained ({100 * trained / max(1, total):.1f}%); "
            f"length median {pct[0]}, p90 {pct[1]}, p99 {pct[2]}, max {int(lens.max())}; "
            f"{n_think:,} samples with a [THINK] block")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--html")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tok = Tekken(cfg.base_model, cfg.reasoning_effort)
    samples = prepare(cfg, tok)
    try:
        think_id = tok.raw.get_special_token("[THINK]")
    except Exception:  # noqa: BLE001
        think_id = None
    print(summary(samples, think_id))
    idx = a.index if a.index else random.Random(a.seed).sample(range(len(samples)), min(a.n, len(samples)))

    if a.html:
        parts = ["<html><meta charset='utf-8'><style>body{font-family:monospace;white-space:pre-wrap;max-width:110ch;"
                 "margin:2em auto}.t{background:#cdeccd}.u{color:#888}span span:hover{outline:1px solid #555}"
                 "h3{font-family:sans-serif;border-top:1px solid #ccc;padding-top:1em}</style><body>",
                 f"<p>{html.escape(summary(samples, think_id))}</p><p>Highlighted = trained. "
                 "Hover shows token boundaries.</p>"]
        for i in idx:
            ids, mask = samples.get(i)
            parts.append(f"<h3>sample {i}: {len(ids)} tokens, {int(mask.sum())} trained</h3><div>")
            for trained, _, pieces in runs(tok, ids, mask):
                inner = "".join(f"<span>{html.escape(p)}</span>" for p in pieces)
                parts.append(f"<span class='{'t' if trained else 'u'}'>{inner}</span>")
            parts.append("</div>")
        with open(a.html, "w", encoding="utf-8") as f:
            f.write("".join(parts) + "</body></html>")
        print(f"wrote {a.html} ({len(idx)} samples)")
        return
    for i in idx:
        ids, mask = samples.get(i)
        print(f"\n===== sample {i}: {len(ids)} tokens, {int(mask.sum())} trained (green) =====")
        print("".join(f"{GREEN if t else DIM}{text}{RESET}" for t, text, _ in runs(tok, ids, mask)))


if __name__ == "__main__":
    main()
