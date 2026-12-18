"""
NemoChonk on the real weights with ONE GPU (phase 2 go / no-go): the model sits in CPU RAM
(~57 GB) and each block is copied to the GPU only while it runs. Slow, but it needs no free 3090s.

    python eval_nemochonk.py /path/to/NemoChonk-Nano-95B-A7B-Preview \
        [--text file.txt] [--max-tokens 2048] [--prompt "..."] [--gen 32]

Prints the loss / perplexity of the text (default: a short public-domain passage, which a good
model predicts well: loss well under 2 nats; a wiring error gives ~8+), then greedy-generates from
the prompt. Rows longer than 2048 tokens go through the DSA indexer's top-k.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.checkpoint import load_checkpoint  # noqa: E402
from micro_engram.nemochonk.config import NemoChonkConfig  # noqa: E402
from micro_engram.nemochonk.gdp import doc_starts_from_positions  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk  # noqa: E402

PASSAGE = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be "
    "in want of a wife. However little known the feelings or views of such a man may be on his first "
    "entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that "
    "he is considered as the rightful property of some one or other of their daughters. \"My dear Mr. "
    "Bennet,\" said his lady to him one day, \"have you heard that Netherfield Park is let at last?\" "
    "Mr. Bennet replied that he had not. \"But it is,\" returned she; \"for Mrs. Long has just been here, "
    "and she told me all about it.\" Mr. Bennet made no answer. \"Do you not want to know who has taken "
    "it?\" cried his wife impatiently. \"You want to tell me, and I have no objection to hearing it.\" "
    "This was invitation enough."
)


def tokenizer(path):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    return Tekkenizer.from_file(os.path.join(path, "tekken.json"))


@torch.no_grad()
def hidden_streamed(model, tokens, dev):
    """model.hidden(), one block on the GPU at a time (the weights stay in CPU RAM)."""
    pos = torch.arange(tokens.numel(), device=dev)
    cu = doc_starts_from_positions(pos)
    doc = torch.zeros_like(pos)
    x = F.embedding(tokens.cpu(), model.tok_embeddings).to(dev)
    streams = x.unsqueeze(1).expand(-1, model.cfg.n_streams, -1).contiguous()
    for layer in model.layers:
        cpu = {n: p.data for n, p in layer.named_parameters()}
        for p in layer.parameters():
            p.data = p.data.to(dev, non_blocking=True)
        streams = layer(streams, pos, cu, doc)
        for n, p in layer.named_parameters():
            p.data = cpu[n]
    return model.norm.to(dev)(model.wide_residual_readout.to(dev).read(streams))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--text", help="text file for the loss (default: a built-in passage)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--prompt", default="The three most important inventions of the nineteenth century were")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)

    tok = tokenizer(args.checkpoint)
    cfg = NemoChonkConfig.from_dir(args.checkpoint)
    t0 = time.time()
    model = NemoChonk(cfg).eval()
    load_checkpoint(model, args.checkpoint)
    head = model.head_weight().to(dev)
    print(f"loaded in {time.time() - t0:.0f} s; {len(cfg.blocks)} blocks", flush=True)

    text = open(args.text).read() if args.text else PASSAGE
    ids = [tok.bos_id] + tok.encode(text, bos=False, eos=False)
    ids = torch.tensor(ids[: args.max_tokens], device=dev)
    t0 = time.time()
    h = hidden_streamed(model, ids, dev)
    nll, n = 0.0, 0
    for a in range(0, ids.numel() - 1, 512):
        b = min(a + 512, ids.numel() - 1)
        logits = F.linear(h[a:b].float(), head.float())
        nll += float(F.cross_entropy(logits, ids[a + 1:b + 1], reduction="sum"))
        n += b - a
    loss = nll / n
    print(f"text: {ids.numel()} tokens, loss {loss:.3f} nats/token, ppl {torch.tensor(loss).exp():.2f} "
          f"({time.time() - t0:.0f} s)", flush=True)

    ids = [tok.bos_id] + tok.encode(args.prompt, bos=False, eos=False)
    out = []
    t0 = time.time()
    for _ in range(args.gen):
        h = hidden_streamed(model, torch.tensor(ids + out, device=dev), dev)
        nxt = int(F.linear(h[-1:].float(), head.float()).argmax())
        if nxt == tok.eos_id:
            break
        out.append(nxt)
        print(tok.decode(out[-1:]), end="", flush=True)
    print(f"\n[greedy, {len(out)} tokens, {time.time() - t0:.0f} s]")
    print("PROMPT + GREEDY:", args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
