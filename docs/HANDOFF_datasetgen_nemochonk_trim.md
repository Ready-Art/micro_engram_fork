# Handoff to the DatasetGen chat: left-trim conversations for NemoChonk (Mistral 5 preview)

Written 2026-12-19 from the micro_engram chat. For: /workspace/DatasetGen (`apps/train_tokens.py`).

## The problem

The first NemoChonk training run (micro_engram.nemochonk.train, sequence_len 8192) dropped
**3,108 of 30,699** conversations of `combined.jsonl` as too long. DatasetGen's left trim
(`left_trim_pairs`) never ran for this model because it counts tokens through a HF tokenizer +
jinja `apply_chat_template`, and NemoChonk has neither: its tokenizer is `tekken.json` (Mistral's own
format) and its chat format is built by the `mistral-common` library, not a template.

## Owner rule: it lives in the GUI

The owner runs DatasetGen from the GUI (`apps/pipeline_gui.py`, `apps/templates/synth.html`), never
from the command line. Everything below must be reachable from the existing GUI fields, with no
extra CLI argument to remember:
- the **training tokenizer field** (`s_train_tokenizer`) accepts the NemoChonk release folder or its
  `tekken.json`, and the tool **detects** tekken by itself (folder with `tekken.json` and no
  `tokenizer.json`) and switches to the exact counter below;
- when tekken is detected, the GUI shows it (e.g. "tekken / mistral-common: exact NemoChonk count,
  no template") and greys out or refuses the template field (`s_train_template`) instead of silently
  ignoring it;
- `reasoning_effort` is picked in the GUI: a dropdown (low / high / max, default **low**) shown for
  tekken, or the existing template-kwargs field (`s_template_kwargs`) prefilled with
  `{"reasoning_effort": "low"}`; it must reach the export stage AND the token tools (token-report,
  trim), like the other fields do (`pipeline_gui.py` ~1095-1100 and ~1229-1236);
- max length (`s_max_len`, 8192) and min pairs (`s_min_pairs`) as today.
The CLI flags may keep working the same way, but the GUI is what must work.

## The fix (no chat template needed)

`left_trim_pairs(conv, tok, max_len, min_pairs, template_kwargs, counter=...)` already takes any
counter `(tok, conv, kwargs) -> int`. Give it the counter below: it counts **exactly** what the trainer
trains (checked equal on 200 random conversations with system prompt, several pairs and
reasoning_content). Everything else in DatasetGen stays as it is (trim policy, row format, manifest).

1. `load_train_tokenizer(source, ...)`: when `source` is a `tekken.json` file, or a folder that holds
   `tekken.json` and no `tokenizer.json` (the release folder
   `/mnt/oiseauxai1data1/modelweights/NemoChonk-Nano-95B-A7B-Preview`), return
   `load_tekken(source)` (a mistral-common `MistralTokenizer`) instead of a transformers tokenizer,
   and remember that it is a tekken tokenizer (no `--train-template` for it: refuse one rather than
   ignore it). `describe_tokenizer` needs a branch for it (it uses `get_vocab()` / `bos_token`).
2. Wherever a counter is picked (`synth_export.prepare`, `synth_tools` token-report / trim): with a
   tekken tokenizer use `count_tokens_nemochonk` for BOTH the template path and the "plain" path
   (`count_tokens_plain` would be an estimate; this one is exact and fast enough).
3. `template_kwargs` for this model: `{"reasoning_effort": "low"}` (owner's choice 2026-12-19; must
   match the training config's `reasoning_effort`). The GUI's template-kwargs field carries it.
4. `max_len`: the training config's `sequence_len` (8192). The count includes `<s>` and every `</s>`,
   exactly like the trainer, so `<= max_len` means the trainer keeps it.
5. Dependency: `mistral-common` (the owner's axolotl venv already has a version that reads this
   tekken.json; older versions fail on its `model_settings` block).

Rules of the format the counter follows (so the trim's assumptions hold): one system prompt, only
as the first message (mistral-common refuses a system message later); assistant `reasoning_content`
is kept in EVERY assistant turn (not only the last), so dropping an old pair also drops its CoT;
`[MODEL_SETTINGS]` (~15 tokens) sits once before the first user turn.

## The counter (drop into apps/train_tokens.py or a new apps/tekken_tokens.py)

```python
"""Exact NemoChonk (Mistral 5 / tekken v15) token count of one DatasetGen conversation, the way
micro_engram.nemochonk.train encodes it: mistral-common's chat encoding in finetuning mode,
[MODEL_SETTINGS]{"reasoning_effort": ...} before the first user turn, assistant reasoning_content as a
[THINK]...[/THINK] block in EVERY assistant turn, </s> after each reply, <s> at the start."""
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def load_tekken(path):
    """path: tekken.json, or the release folder holding it."""
    import os
    if os.path.isdir(path):
        path = os.path.join(path, "tekken.json")
    return MistralTokenizer.from_file(path, mode=ValidationMode.finetuning)


def to_mistral_messages(conv):
    out = []
    for m in conv:
        role = {"human": "user", "gpt": "assistant", "model": "assistant"}.get(m.get("role") or m.get("from"),
                                                                             m.get("role") or m.get("from"))
        text = (m.get("value") if m.get("value") is not None else m.get("content")) or ""
        reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
        if role == "assistant" and reasoning:
            chunks = [{"type": "thinking", "thinking": reasoning}]
            if text.strip():
                chunks.append({"type": "text", "text": text.strip()})
            out.append({"role": "assistant", "content": chunks})
        elif role == "assistant":
            out.append({"role": "assistant", "content": text.strip()})
        else:
            out.append({"role": role, "content": text})
    return out


def count_tokens_nemochonk(tok, conv, kwargs=None):
    """DatasetGen `counter` signature: (tok, conv, template_kwargs) -> int. kwargs: {"reasoning_effort": "low"}."""
    effort = (kwargs or {}).get("reasoning_effort")
    req = ChatCompletionRequest(messages=to_mistral_messages(conv), **({"reasoning_effort": effort} if effort else {}))
    return len(tok.encode_chat_completion(req).tokens)
```

## How to check it worked

- Re-export, then in micro_engram (no GPU, no weights needed):
  `python inspect_nemochonk_data.py <training config.yaml>`: the summary and the trainer's log line
  `dropped rows: {...}` must show **no `too_long`** (with a new `dataset_prepared_path`, or delete the
  old `nemochonk-*` cache folder first, so it re-tokenizes).
- The DatasetGen manifest's `tokens_counted` of a row == the trainer's token count of that row.
- Rows that still do not fit with `min_pairs` pairs left are dropped by DatasetGen (as for other
  models); the manifest says how many.
