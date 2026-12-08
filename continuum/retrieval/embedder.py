from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from continuum.config import default_cpu_threads


BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class LocalONNXEmbedder:
    """Pure-CPU quantized ONNX embedder (BAAI/bge-small-zh-v1.5, 512-dim, ~24 MB on disk)."""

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
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads if num_threads is not None else default_cpu_threads(cap=4)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._lock = threading.Lock()

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        items = list(texts)
        chunks: list[np.ndarray] = []
        chunk_size = 32
        for i in range(0, len(items), chunk_size):
            chunks.append(self._encode_batch(items[i : i + chunk_size]))
        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

    def encode_query(self, query: str) -> np.ndarray:
        vec = self._encode_batch([BGE_ZH_QUERY_PREFIX + query])
        return vec[0]

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self.session is None:
                raise RuntimeError("LocalONNXEmbedder has been closed")
            encodings = self.tokenizer.encode_batch(texts)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            outputs = self.session.run(None, feeds)
            # BGE uses CLS token pooling (index 0) followed by L2 normalization
            cls_emb = outputs[0][:, 0, :].astype(np.float32)
            norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            return cls_emb / norms

    def close(self) -> None:
        with self._lock:
            self.session = None
        gc.collect()
