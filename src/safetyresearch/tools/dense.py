"""进程内中文向量索引。只读本地 BGE 权重，按需初始化。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

MODEL = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class VectorUnavailable(RuntimeError):
    def __init__(self):
        super().__init__("本地向量模型不可用。请安装 rag 依赖并缓存指定版本的 BGE，或选择 BM25。")


@dataclass(frozen=True)
class Embedding:
    cls: np.ndarray
    tokens: np.ndarray


class LocalBGE:
    def __init__(self):
        try:
            self.portable = None
            folder = Path(__file__).resolve().parents[3] / "models" / "bge"
            if (folder / "model.safetensors").is_file():
                from .portable_bge import PortableBGE

                self.portable = PortableBGE(folder)
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            options = dict(local_files_only=True, trust_remote_code=False, revision=REVISION)
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
            self.model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **options).eval()
            self.torch = torch
        except Exception as exc:
            raise VectorUnavailable() from exc

    def encode(self, texts: list[str], *, query: bool = False) -> list[Embedding]:
        prefix = INSTRUCTION if query else ""
        if self.portable:
            return self.portable.encode(texts, prefix)
        batch = self.tokenizer(
            [prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        offsets = batch.pop("offset_mapping")
        keep = (offsets[:, :, 0] >= len(prefix)) & ~batch.pop("special_tokens_mask").bool()
        keep &= batch["attention_mask"].bool()
        with self.torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            vectors = self.torch.nn.functional.normalize(hidden, dim=-1).cpu().numpy()
        # 切片拷贝，避免持有整批 padding。
        return [Embedding(v[0].copy(), v[mask]) for v, mask in zip(vectors, keep.numpy())]


def maxsim(query: Embedding, document: Embedding) -> float:
    """每个查询 token 匹配最相近的正文 token，再求均值。"""
    if not len(query.tokens) or not len(document.tokens):
        return 0.0
    return float((query.tokens @ document.tokens.T).max(axis=1).mean())


class DenseIndex:
    def __init__(self, encoder_factory=None):
        self._factory = encoder_factory
        self._lock = Lock()
        self._encoder = None
        self._docs: list[Embedding] = []

    def prepare(self, texts: list[str]) -> None:
        with self._lock:
            if self._encoder is None:
                encoder = (self._factory or LocalBGE)()
                docs = []
                for start in range(0, len(texts), 8):
                    docs.extend(encoder.encode(texts[start : start + 8]))
                self._matrix = np.stack([doc.cls for doc in docs])
                self._docs = docs
                self._encoder = encoder

    def score(self, texts: list[str], query: str) -> tuple[np.ndarray, Embedding]:
        self.prepare(texts)
        # 子任务共享只读索引，串行调用 tokenizer 避免线程间修改 padding 状态。
        with self._lock:
            encoded = self._encoder.encode([query], query=True)[0]
        return self._matrix @ encoded.cls, encoded

    def late_score(self, query: Embedding, i: int) -> float:
        return maxsim(query, self._docs[i])
