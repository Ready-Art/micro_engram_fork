"""NemoChonk training data: tekken (mistral-common) tokenization into micro_engram.train's Samples.

completion      tok.encode(text, bos=True, eos=True), cut at sequence_len * 64 tokens (EOS only
                when not cut), split into sequence_len chunks; every token trained (Axolotl's
                `completion` rules, as micro_engram.train).
chat_template   mistral-common's own chat encoding (InstructTokenizerV15: [SYSTEM_PROMPT] ...,
                [MODEL_SETTINGS] {"reasoning_effort": ...} before the first user turn, [INST] ...
                [/INST], assistant text + </s>). Each message is encoded by the same calls
                `encode_instruct` makes, so the per-message token runs are exact; the whole list
                is checked against `encode_instruct`. Trained: the tokens of the messages whose
                role is in roles_to_train (default assistant), i.e. the reply and its </s>.
                Conversations longer than sequence_len are dropped (Axolotl's default).
                Assistant reasoning (`reasoning_content` / `reasoning`, or a leading <think>...</think>
                in the content) becomes mistral's thinking chunk: [THINK]reasoning[/THINK]reply</s>,
                kept in every turn, trained with the reply.

The `chat_template.jinja` next to the release files is a Llama 3 template and is not used.
Packing, epochs and collation are micro_engram.train.data's (documents never see each other:
position ids restart at 0 per document).
"""
import hashlib
import json
import logging
import os

import numpy as np

from ..train.data import Samples, messages_of, read_jsonl

LOG = logging.getLogger("micro_engram.nemochonk")
DATA_VERSION = 2  # 2: reasoning -> [THINK] chunks


class Tekken:
    """mistral-common's tokenizer for the release's tekken.json (finetuning validation mode)."""

    def __init__(self, path, reasoning_effort=None):
        from mistral_common.protocol.instruct.validator import ValidationMode
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        f = os.path.join(path, "tekken.json") if os.path.isdir(path) else path
        self.path = f
        self.mt = MistralTokenizer.from_file(f, mode=ValidationMode.finetuning)
        self.it = self.mt.instruct_tokenizer
        self.raw = self.it.tokenizer
        self.bos_id, self.eos_id = self.raw.bos_id, self.raw.eos_id
        self.pad_id = getattr(self.raw, "pad_id", 0) or 0
        self.reasoning_effort = reasoning_effort

    def encode(self, text, bos=True, eos=True):
        return self.raw.encode(text, bos=bos, eos=eos)

    def decode(self, ids):
        return self.raw.decode(ids)

    def instruct_request(self, msgs):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        kw = {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}
        req = ChatCompletionRequest(messages=msgs, **kw)
        valid = self.mt._chat_completion_request_validator.validate_request(req)
        return self.mt._instruct_request_normalizer.from_chat_completion_request(valid)

    def encode_messages(self, msgs):
        """(tokens, [(role, start, end)] per normalized message). Mirrors
        InstructTokenizerBase.encode_instruct message by message (no tools, images or audio)."""
        from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, UserMessage

        req = self.instruct_request(msgs)
        it = self.it
        first, last = it.find_first_last_user(req)
        tokens = list(it.start())
        spans = []
        for i, m in enumerate(req.messages):
            if isinstance(m, UserMessage):
                new, _, _ = it.encode_user_message(m, req.available_tools, i == last, i == first,
                                                   system_prompt=req.system_prompt, force_img_first=True,
                                                   settings=req.settings)
                role = "user"
            elif isinstance(m, AssistantMessage):
                new = it.encode_assistant_message(message=m, is_before_last_user_message=i < last)
                role = "assistant"
            elif isinstance(m, SystemMessage):
                new, _ = it.encode_system_message(m)
                role = "system"
            else:
                raise ValueError(f"unsupported message type {type(m).__name__}")
            new = list(new or [])
            spans.append((role, len(tokens), len(tokens) + len(new)))
            tokens.extend(new)
        whole = it.encode_instruct(req).tokens
        if whole != tokens:
            raise RuntimeError("per-message encoding differs from mistral-common's encode_instruct "
                               "(mistral-common changed?): the training masks would be wrong")
        return tokens, spans


def split_thinking(msg):
    """(reasoning, reply) of an assistant message: `reasoning_content` / `reasoning`, else a leading
    <think>...</think> in the content (SillyTavern "Always keep CoT"), as the Llama/Gemma templates read it."""
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(content, str):
        stripped = content.lstrip()
        if stripped.startswith("<think>") and "</think>" in stripped:
            inline, rest = stripped[len("<think>"):].split("</think>", 1)
            reasoning = reasoning or inline
            content = rest
    return reasoning.strip(), content.strip() if isinstance(content, str) else content


def to_mistral(msgs, raw):
    """Messages for mistral-common: an assistant turn with reasoning becomes
    [thinking chunk, text chunk], encoded [THINK]reasoning[/THINK]reply</s> (in every turn)."""
    out = []
    for m, r in zip(msgs, raw):
        if m["role"] != "assistant":
            out.append({"role": m["role"], "content": m["content"]})
            continue
        reasoning, reply = split_thinking({**(r if isinstance(r, dict) else {}), **m})
        if reasoning:
            chunks = [{"type": "thinking", "thinking": reasoning}]
            if reply:
                chunks.append({"type": "text", "text": reply})
            out.append({"role": "assistant", "content": chunks})
        else:
            out.append({"role": "assistant", "content": reply})
    return out


def _raw_messages(obj, ds):
    field = ds.field_messages or "messages"
    msgs = obj.get(field)
    if msgs is None:
        for alt in ("messages", "conversations", "conversation"):
            if isinstance(obj.get(alt), list):
                return obj[alt]
    return msgs


def tokenize_rows(tok, rows, ds, seq_len):
    out, stats = [], {"empty": 0, "untrained": 0, "too_long": 0, "bad": 0}
    roles = set(ds.roles_to_train or ["assistant"])
    for obj in rows:
        if ds.type == "completion":
            text = obj.get(ds.field or "text")
            if not isinstance(text, str) or not text:
                stats["empty"] += 1
                continue
            cap = seq_len * 64
            ids = tok.encode(text, bos=True, eos=False)[:cap]
            if len(ids) < cap:
                ids.append(tok.eos_id)
            out.extend((ids[i:i + seq_len], None) for i in range(0, len(ids), seq_len))
            continue
        msgs = messages_of(obj, ds)
        if msgs is None:
            stats["bad"] += 1
            continue
        msgs = to_mistral(msgs, _raw_messages(obj, ds))
        while msgs and msgs[-1]["role"] not in roles:  # trailing untrained turns teach nothing, and
            msgs = msgs[:-1]                            # finetuning validation wants a reply last
        if not msgs:
            stats["untrained"] += 1
            continue
        try:
            ids, spans = tok.encode_messages(msgs)
        except Exception as e:  # noqa: BLE001  -- invalid conversation (roles out of order, ...)
            stats["bad"] += 1
            if stats["bad"] <= 3:
                LOG.warning(f"[nemochonk] skipped a conversation: {type(e).__name__}: {str(e)[:200]}")
            continue
        if len(ids) > seq_len:
            stats["too_long"] += 1
            continue
        mask = np.zeros(len(ids), dtype=bool)
        for role, a, b in spans:
            if role in roles:
                mask[a:b] = True
        if not mask.any():
            stats["untrained"] += 1
            continue
        out.append((ids, mask))
    return out, stats


def _file_sig(path):
    st = os.stat(path)
    return [os.path.abspath(path), st.st_size, int(st.st_mtime)]


def data_hash(cfg, tok):
    h = {"v": DATA_VERSION, "datasets": [{**d.model_dump(), "_file": _file_sig(d.path)} for d in cfg.datasets],
         "tekken": _file_sig(tok.path), "seq": cfg.sequence_len, "reasoning_effort": cfg.reasoning_effort}
    # dataset_num_proc is not in the hash: the samples come out the same with any number of processes
    return hashlib.sha256(json.dumps(h, sort_keys=True, default=str).encode()).hexdigest()[:16]


_WORKER = {}


def _worker_init(tekken, effort):
    _WORKER["tok"] = Tekken(tekken, effort)


def _worker(args):
    rows, ds_dict, seq_len = args
    from ..train.config import DatasetConfig

    return tokenize_rows(_WORKER["tok"], rows, DatasetConfig(**ds_dict), seq_len)


def tokenize_all(cfg, tok):
    items, total = [], {}
    nproc = max(1, int(getattr(cfg, "dataset_num_proc", None) or 1))
    for ds in cfg.datasets:
        rows = list(read_jsonl(ds.path))
        if nproc > 1 and len(rows) > 64:
            from multiprocessing import get_context

            chunk = -(-len(rows) // (nproc * 4))
            jobs = [(rows[i:i + chunk], ds.model_dump(), cfg.sequence_len) for i in range(0, len(rows), chunk)]
            with get_context("spawn").Pool(nproc, initializer=_worker_init,
                                           initargs=(tok.path, tok.reasoning_effort)) as pool:
                results = pool.map(_worker, jobs)  # in order: same samples as one process
        else:
            results = [tokenize_rows(tok, rows, ds, cfg.sequence_len)]
        got = [x for r, _ in results for x in r]
        for _, stats in results:
            for k, v in stats.items():
                total[k] = total.get(k, 0) + v
        items.extend(got)
        LOG.warning(f"[nemochonk] {ds.path}: {len(rows):,} rows -> {len(got):,} samples ({ds.type})")
    dropped = {k: v for k, v in total.items() if v}
    if dropped:
        LOG.warning(f"[nemochonk] dropped rows: {dropped}")
    if not items:
        raise ValueError(f"no training samples (dropped: {total}); 'bad' = a row whose messages could not be "
                         "read (check message_property_mappings / roles against the file) or that "
                         "mistral-common refused")
    return Samples.from_list(items)


def prepare(cfg, tok, rank=0, barrier=None):
    """Samples for this run: an Axolotl prepared dataset (axolotl_prepared_dataset, used as is), else
    from the cache (dataset_prepared_path), else tokenized on rank 0."""
    if cfg.axolotl_prepared_dataset:
        from ..train.data import read_axolotl_prepared

        s = read_axolotl_prepared(cfg.axolotl_prepared_dataset)
        bad = int((s.tokens >= tok.raw.n_words).sum()) if hasattr(tok.raw, "n_words") else 0
        if bad:
            raise ValueError(f"{cfg.axolotl_prepared_dataset}: {bad} token ids beyond tekken's vocabulary: "
                             "prepared with another tokenizer")
        if len(s) and int(s.tokens[s.offsets[0]]) != tok.bos_id:
            LOG.warning(f"[nemochonk] {cfg.axolotl_prepared_dataset}: the first sample does not start with <s> "
                        f"(id {tok.bos_id}): was it prepared with tekken.json?")
        return s
    folder = None
    if cfg.dataset_prepared_path:
        folder = os.path.join(cfg.dataset_prepared_path, "nemochonk-" + data_hash(cfg, tok))
    if folder is None:
        return tokenize_all(cfg, tok)  # every rank (no shared cache)
    # only rank 0 looks at the cache before the barrier: a rank that found the file rank 0 had
    # just written would skip the barrier and leave rank 0 waiting in it forever
    if rank == 0:
        if os.path.isfile(os.path.join(folder, "samples.npz")):
            LOG.warning(f"[nemochonk] tokenized data from cache {folder}")
        else:
            tokenize_all(cfg, tok).save(folder)
            LOG.warning(f"[nemochonk] tokenized data cached in {folder}")
    if barrier is not None:
        barrier()
    return Samples.load(folder)
