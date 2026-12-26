"""与具体模型无关的共享工具：向量归一化、角色前缀映射。

本模块是 local-onnx 的**通用契约层**，不依赖任何具体模型实现。
后端（backends/*.py）只依赖这里，server.py 也依赖这里。
"""
from __future__ import annotations

import numpy as np

# 多模态特征（image/video/audio）的隐藏维度。EG2 文本主干 model dim = 512，
# 模态编码器输出对齐到该维度。仅用于构造"空模态"张量（见 backends/adapters/eg2.py）。
DEFAULT_MODALITY_DIM = 512


class TokenLimitExceeded(ValueError):
    pass


def check_tokens(total: int, limit: int) -> None:
    if total > limit:
        raise TokenLimitExceeded(f"request exceeds MAX_TOTAL_TOKENS_PER_REQUEST={limit}")


def l2(vectors):
    """Normalize each final embedding, accumulating in float64 for extreme scales."""
    rows = np.asarray(vectors, dtype=np.float32)
    norms = np.sqrt(np.einsum('ij,ij->i', rows, rows, dtype=np.float64))
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError('cannot normalize zero or non-finite embedding')
    return (rows / norms[:, None]).astype(np.float32)


def apply_input_prefix(spec: dict, text: str, input_type: str | None = None, title: str | None = None) -> str:
    if input_type is None:
        return text
    key = {"query": "query_prefix", "document": "doc_prefix"}[input_type]
    return spec[key].replace("{title}", title or "none") + text
