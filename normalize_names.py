#!/usr/bin/env python
"""Spell the added name tokens canonically in an SFT / CPT .jsonl, so the model learns ONE form.

    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json                 # report only
    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json --out fixed.jsonl
    python normalize_names.py --tokens a.json --tokens b.json [--names-csv lore_tokens.csv] --export names.json
    python normalize_names.py --datasetgen ~/LLM/DatasetGen --st-export wof_names_regex.json

Name sources (any mix; at least one):
  --tokens       a model's tribe_tokens.json (repeatable: Gemma + Llama + Ripple "-lore" names together)
  --names-csv    every name of a lore_tokens_rank.py CSV, with or without a token
  --datasetgen   everything DatasetGen knows: the dragon tribes (tribes.json + tribe_names.txt, which
                 has AllWing), every character of data/bible.json,
                 every place / object of data/wiki_cache/list_{locations,objects}.json
Names that are English words (configs/word_names.txt / the CSV's english_word: Clay, Winter...) are
skipped everywhere: recapitalizing "winter" would wreck plain text.
Outputs: --export, the list + one regex per name (JSON; JS and Python syntax, no flags needed;
replace with "replace", where $1 is the plural "s"); --st-export, the same as SillyTavern regex
scripts (Extensions > Regex > Import: one script per name, on user input by default).

The new tokens are case-sensitive: "Skywing" / "skywing" still split into the old pieces, so a
model trained on mixed spellings learns two forms of the same name and writes both. This rewrites
the variants to the canonical spelling (tribe_tokens.json's names) where the model LEARNS TO WRITE:
  - chat rows: assistant turns (content + reasoning_content) and system prompts. User turns are
    kept as typed: they are masked, and the model keeps seeing how people actually write the
    names, so it still understands "skywing" while only ever writing "SkyWing";
  - completion rows ("text"): everything;
  - DPO rows ({"prompt": [...], "chosen": ..., "rejected": ...}): the prompt like a chat, and BOTH answers
    (content + reasoning_content), so the pair keeps differing only in what it was rejected for.
Which variants:
  - tribes (SkyWing...): every case variant, plural included ("skywings" -> "SkyWings");
  - lore names: variants with a capital letter ("DarkStalker", "Six-claws"); all-lowercase ones
    ("darkstalker") too when the lowercase form is not an English word: its general-English
    frequency (wordfreq, Zipf scale) is below 1.5 ("darkstalker" 0.0, "starflight" 1.3) or the name
    is hyphenated, but not "platypus" (2.7) or "ostrich" (3.0), which can be the animal. Without the
    wordfreq package no lowercase lore name is fixed; --lowercase fixes them all. Multi-word names
    ("Jade Mountain") only get variants with a capital fixed ("Jade mountain");
  - ALL CAPS ("SKYWING!", usually shouting) only with --caps.
Matches are whole words (letters around a match don't count; possessives and hyphens are fine).
The input is never changed: --out writes a new file. Without --out it only reports what it would do.
"""
import argparse
import json
import re
import sys
from collections import Counter

CHAT_KEYS = ("conversations", "messages")
ROLE_KEYS = ("role", "from")
TEXT_KEYS = ("value", "content", "reasoning_content", "reasoning")
DEFAULT_ROLES = ("assistant", "gpt", "model", "system")


LOWER_ZIPF = 1.5  # below this general-English frequency, a lowercase name is a misspelled name


def lowercase_ok(name):
    """May "name".lower() be rewritten to the name? (see the module doc)"""
    if " " in name:
        return False
    if "-" in name:
        return True
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return None
    return zipf_frequency(name.lower(), "en") < LOWER_ZIPF


def load_names(paths=(), csv_path=None, datasetgen=None, lowercase=False):
    """[(canonical name, is_tribe, fix_lowercase)], skipped English-word names, note."""
    found, skipped = [], []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        for e in info["tokens"]:
            kind = e.get("kind", "tribe" if e.get("tribe") else "lore")
            if kind != "literal":
                found.append((e.get("name") or e["text"].lstrip(" "), kind == "tribe"))
    if datasetgen:
        import os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from lore_tokens_rank import collect, english_words

        with open(os.path.join(datasetgen, "configs", "tribes.json"), encoding="utf-8") as f:
            for tribe, e in json.load(f)["tribes"].items():
                if e.get("dragon", True):
                    found.append(((e.get("names") or [tribe])[0], True))
        extra = os.path.join(datasetgen, "configs", "tribe_names.txt")  # has AllWing, which tribes.json lacks
        if os.path.isfile(extra):
            with open(extra, encoding="utf-8") as f:
                found += [(ln.strip(), True) for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        eng = english_words(datasetgen)
        names, notes = collect(datasetgen)
        for n in notes:
            print("note:", n)
        for name, _, _ in names:
            (skipped.append(name) if name.lower() in eng else found.append((name, False)))
    if csv_path:
        import csv
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                (skipped.append(r["name"]) if str(r.get("english_word", "")).lower() == "true"
                 else found.append((r["name"], False)))
    out, seen, low, note = [], set(), {}, None
    for name, tribe in found:
        if name in seen:
            continue
        seen.add(name)
        if name.lower() in low:  # two canonical spellings of one name can't both win
            sys.exit(f"two spellings of one name: {low[name.lower()]!r} and {name!r}")
        low[name.lower()] = name
        ok = True if tribe else (lowercase and " " not in name) or lowercase_ok(name)
        if ok is None:
            note, ok = "wordfreq not installed (pip install wordfreq): no lowercase lore name is fixed", False
        out.append((name, tribe, bool(ok)))
    return out, sorted(set(skipped) - seen), note


def name_rule(name, fix_lower, caps=False):
    """One regex for a frontend, without flags (so JS and Python read it the same): the name in any
    letter case, whole word, plural "s" as group 1, with the same exceptions as Normalizer."""
    body = "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else re.escape(c) for c in name)
    lead = r"(?<![A-Za-z])"
    if not caps:  # not an ALL-CAPS spelling
        lead += r"(?![A-Z\-' ]{%d}(?![a-z]))" % len(name)
    if not fix_lower:  # at least one capital letter
        lead += r"(?=[a-z\-' ]{0,%d}[A-Z])" % (len(name) - 1)  # within the name, not the next word
    return lead + "(?:" + body + r")(s?)(?![A-Za-z])"


class Normalizer:
    def __init__(self, names, caps=False):
        self.canon = {n.lower(): (n, tribe, fix_lower) for n, tribe, fix_lower in names}
        alts = sorted({n for n, _, _ in names}, key=len, reverse=True)
        self.rx = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in alts) + r")(s?)(?![A-Za-z])",
                             re.IGNORECASE)
        self.caps = caps
        self.fixed, self.kept = Counter(), Counter()

    def _sub(self, m):
        word, plural = m.group(1), m.group(2)
        name, tribe, fix_lower = self.canon[word.lower()]
        if word == name:
            if plural in ("", "s"):
                return m.group(0)
            self.fixed[(name, m.group(0))] += 1  # "SkyWingS"
            return name + "s"
        if (word + plural).isupper() and len(word) > 1 and not self.caps:
            self.kept[(name, m.group(0))] += 1
            return m.group(0)
        if word.islower() and not fix_lower:
            self.kept[(name, m.group(0))] += 1
            return m.group(0)
        if plural and not tribe:  # a lore name + "s" may be another word ("Ochres"): only the name part
            self.fixed[(name, word)] += 1
            return name + plural
        self.fixed[(name, m.group(0))] += 1
        return name + ("s" if plural else "")

    def text(self, s):
        return self.rx.sub(self._sub, s) if isinstance(s, str) and s else s


def _fix_msgs(msgs, norm, roles=None):
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = next((m[k] for k in ROLE_KEYS if k in m), None)
        if roles is None or role in roles:
            for k in TEXT_KEYS:
                if k in m:
                    m[k] = norm.text(m[k])


def fix_row(row, norm, roles):
    if "chosen" in row or "rejected" in row:  # DPO: prompt like a chat, both answers fully
        if isinstance(row.get("prompt"), list):
            _fix_msgs(row["prompt"], norm, roles)
        for side in ("chosen", "rejected"):
            v = row.get(side)
            if isinstance(v, list):
                _fix_msgs(v, norm)
            elif isinstance(v, dict):
                _fix_msgs([v], norm)
            elif isinstance(v, str):
                row[side] = norm.text(v)
        return row
    for key in CHAT_KEYS:
        msgs = row.get(key)
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = next((m[k] for k in ROLE_KEYS if k in m), None)
                if role in roles:
                    for k in TEXT_KEYS:
                        if k in m:
                            m[k] = norm.text(m[k])
            return row
    if "text" in row:
        row["text"] = norm.text(row["text"])
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="?", help="SFT / CPT .jsonl to normalize (not needed with --export)")
    ap.add_argument("--tokens", action="append", default=[],
                    help="tribe_tokens.json of a model (repeatable: the names of all are used)")
    ap.add_argument("--names-csv", help="also every name of this lore_tokens_rank.py CSV (English words skipped)")
    ap.add_argument("--datasetgen", help="also every tribe / character / place / object DatasetGen knows")
    ap.add_argument("--export", help="write the name list + one regex per name (JSON) and stop")
    ap.add_argument("--st-export", help="write SillyTavern regex scripts (one per name) and stop")
    ap.add_argument("--st-placement", default="1",
                    help="SillyTavern placements: 1 user input, 2 AI output, 6 reasoning (e.g. '1,2')")
    ap.add_argument("--out", help="write the normalized file here (default: report only)")
    ap.add_argument("--roles", default=",".join(DEFAULT_ROLES), help="chat roles to normalize")
    ap.add_argument("--caps", action="store_true", help="also ALL-CAPS variants")
    ap.add_argument("--lowercase", action="store_true", help="also every all-lowercase lore name")
    args = ap.parse_args(argv)
    if not (args.tokens or args.names_csv or args.datasetgen):
        sys.exit("no names: give --tokens, --names-csv and/or --datasetgen")
    names, skipped, note = load_names(args.tokens, args.names_csv, args.datasetgen, args.lowercase)
    if note:
        print("note:", note)
    if args.export or args.st_export:
        rules = [{"name": n, "kind": "tribe" if t else "lore", "fix_lowercase": fl,
                  "find": name_rule(n, fl, args.caps), "replace": n + "$1"}
                 for n, t, fl in sorted(names, key=lambda x: (-len(x[0]), x[0]))]  # longest first
        if args.export:
            with open(args.export, "w", encoding="utf-8") as f:
                json.dump({"count": len(rules), "rules": rules, "skipped_english_words": skipped}, f,
                          indent=1, ensure_ascii=False)
        if args.st_export:
            placement = [int(x) for x in args.st_placement.split(",")]
            scripts = [{"scriptName": f"WoF name: {r['name']}", "findRegex": f"/{r['find']}/g",
                        "replaceString": r["replace"], "trimStrings": [], "placement": placement,
                        "disabled": False, "markdownOnly": False, "promptOnly": False, "runOnEdit": True,
                        "substituteRegex": 0, "minDepth": None, "maxDepth": None} for r in rules]
            with open(args.st_export, "w", encoding="utf-8") as f:
                json.dump(scripts, f, indent=1, ensure_ascii=False)
        print(f"{len(rules)} names ({sum(t for _, t, _ in names)} tribes, "
              f"{sum(fl for _, t, fl in names if not t)} lore names fixed in lowercase too) -> "
              + ", ".join(x for x in (args.export, args.st_export) if x)
              + (f"; {len(skipped)} English-word names skipped" if skipped else ""))
        return
    if not args.jsonl:
        sys.exit("give a .jsonl to normalize, or --export / --st-export")
    if args.out and args.out == args.jsonl:
        sys.exit("--out must be a new file")
    norm = Normalizer(names, args.caps)
    roles = set(args.roles.split(","))
    rows = changed = 0
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    with open(args.jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            before = sum(norm.fixed.values())
            row = fix_row(row, norm, roles)
            changed += sum(norm.fixed.values()) > before
            if out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if out:
        out.close()
    print(f"{rows:,} rows, {changed:,} changed, {sum(norm.fixed.values()):,} spellings fixed, "
          f"{sum(norm.kept.values()):,} kept (ALL CAPS / lowercase real words)")
    for title, c in (("fixed", norm.fixed), ("kept", norm.kept)):
        if c:
            print(f"{title}: " + ", ".join(f"{v!r} x{n}" for (_, v), n in c.most_common(25)))
    print(f"wrote {args.out}" if args.out else "report only: add --out <new file> to write")


if __name__ == "__main__":
    main()
