"""CPU inference for text encoders and query/document cross-encoders."""

import json
import sys
from pathlib import Path

import numpy as np

from shared import check_tokens


def _model_dir(spec, cache_dir):
    if spec["dir"]:
        return Path(spec["dir"])

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    required = [spec["model_file"], "tokenizer.json", "tokenizer_config.json"]
    repo = spec["repo_id"]
    # A cached snapshot can be partial if another client downloaded a single file.
    try:
        root = Path(snapshot_download(repo, cache_dir=cache_dir, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    else:
        if all((root / name).is_file() for name in required):
            return root
    files = [
        *required,
        "config.json",
        "special_tokens_map.json",
        spec["model_file"] + "*data*",
    ]
    return Path(snapshot_download(repo, cache_dir=cache_dir, allow_patterns=files))


def _tokenizer(root, limit):
    from tokenizers import AddedToken, Tokenizer

    def metadata(name):
        path = root / name
        return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cfg = metadata("tokenizer_config.json")
    lengths = [limit, cfg.get("model_max_length"), cfg.get("max_length")]
    valid = [n for n in lengths if type(n) is int and 0 < n <= sys.maxsize]
    if not valid:
        raise ValueError("Set max_seq_tokens or provide a tokenizer context length")
    tok.enable_truncation(
        max_length=min(valid),
        direction=cfg.get("truncation_side")
        or (tok.truncation or {}).get("direction", "right"),
    )
    for entry in metadata("special_tokens_map.json").values():
        for token in entry if isinstance(entry, list) else [entry]:
            if isinstance(token, (dict, str)):
                tok.add_special_tokens(
                    [AddedToken(**token) if isinstance(token, dict) else token]
                )
    pad = tok.padding or {}
    name = pad.get("pad_token") or cfg.get("pad_token")
    index = pad.get("pad_id", metadata("config.json").get("pad_token_id"))
    if index is None and name:
        index = tok.token_to_id(name)
    if index is None or not name:
        raise ValueError("Missing tokenizer padding token or id")
    tok.enable_padding(
        pad_token=name,
        pad_id=index,
        pad_type_id=pad.get("pad_type_id", 0),
        direction=cfg.get("padding_side") or pad.get("direction", "right"),
        pad_to_multiple_of=pad.get("pad_to_multiple_of"),
    )
    return tok


def cpu_session(path, threads, *, arena=True, inter_threads=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = inter_threads or threads
    options.enable_cpu_mem_arena = arena
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


class OnnxBackend:
    ranker = False

    def __init__(self, spec, cache_dir, max_inputs_per_request, max_total_tokens):
        self.max_total_tokens = max_total_tokens
        self.spec = spec
        self.batch = min(spec["batch_size"], 64 if self.ranker else max_inputs_per_request)
        root = _model_dir(spec, cache_dir)
        self.tokenizer = _tokenizer(root, spec["max_seq_tokens"])
        self._padding = self.tokenizer.padding
        self.tokenizer.no_padding()
        self.session = cpu_session(root / spec['model_file'], spec['ort_threads'])
        self.inputs = {node.name for node in self.session.get_inputs()}
        self.output = self.session.get_outputs()[0].name

    def _batches(self, items):
        budget = self.spec.get('max_batch_tokens')
        # Reranking has no item-count cap. Check bounded chunks before any forward.
        encoded = []
        total = 0
        for start in range(0, len(items), 256):
            chunk = self.tokenizer.encode_batch(items[start:start + 256])
            total += sum(map(len, chunk))
            check_tokens(total, self.max_total_tokens)
            encoded.extend(chunk)
        order = list(range(len(encoded)))
        if budget:
            order.sort(key=lambda i: len(encoded[i]), reverse=True)
        pad = self._padding
        multiple = pad['pad_to_multiple_of'] or 1
        start = 0
        while start < len(order):
            longest = (len(encoded[order[start]]) if budget else
                       max(len(encoded[i]) for i in order[start:start + self.batch]))
            width = (longest + multiple - 1) // multiple * multiple
            size = min(self.batch, max(1, budget // max(1, width))) if budget else self.batch
            indices = order[start:start + size]
            group = [encoded[i] for i in indices]
            for row in group:
                if len(row) < width:
                    row.pad(width, direction=pad['direction'], pad_id=pad['pad_id'],
                            pad_type_id=pad['pad_type_id'], pad_token=pad['pad_token'])
            yield indices, group
            start += len(indices)

    def _forward(self, enc):
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        feed = {"input_ids": ids}
        if "attention_mask" in self.inputs or self.spec.get("pooling") == "mean":
            mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        else:
            mask = None
        if mask is not None and "attention_mask" in self.inputs:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = (
                np.asarray([e.type_ids for e in enc], dtype=np.int64)
                if self.ranker
                else np.zeros_like(ids)
            )
        out = self.session.run([self.output], feed)[0]
        if len(out) != len(enc):
            raise ValueError("Unexpected ONNX batch size")
        tokens = 0
        if not self.ranker:
            tokens = int(mask.sum()) if mask is not None else sum(sum(e.attention_mask) for e in enc)
        return out, mask, tokens
