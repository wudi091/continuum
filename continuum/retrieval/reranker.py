from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from continuum.config import default_cpu_threads


class LocalONNXReranker:
    """Pure-CPU quantized Cross-Encoder reranker (BAAI/bge-reranker-base, ~266 MB on disk)."""

    def __init__(self, model_dir: Path | str, *, max_length: int = 256, num_threads: int | None = None) -> None:
        self.model_dir = Path(model_dir)
        model_file = self.model_dir / "model.onnx"
        tok_file = self.model_dir / "tokenizer.json"
        if not model_file.exists() or not tok_file.exists():
            raise FileNotFoundError(
                f"Expected model.onnx and tokenizer.json inside {self.model_dir}"
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")  # XLM-R pad token id=1

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads if num_threads is not None else default_cpu_threads()
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._lock = threading.Lock()

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return sigmoid relevance probability in (0, 1) for each (query, doc) pair."""
        if not documents:
            return []
        with self._lock:
            if self.session is None:
                raise RuntimeError("LocalONNXReranker has been closed")
            pairs = [(query, doc) for doc in documents]
            encodings = self.tokenizer.encode_batch(pairs)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            logits = self.session.run(None, feeds)[0].reshape(-1).astype(np.float64)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            return [float(p) for p in probs]

    def close(self) -> None:
        with self._lock:
            self.session = None
        gc.collect()
