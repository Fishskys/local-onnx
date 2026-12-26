"""Strict schema for the ONNX model catalog."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^\S+$")
    backend: Literal["onnx"]
    model_file: str = Field(min_length=1)
    batch_size: PositiveInt = 8
    idle_ttl_seconds: int | None = Field(default=None, ge=0)


class _Text(_Model):
    max_seq_tokens: PositiveInt | None = None
    max_batch_tokens: PositiveInt | None = 1024
    repo_id: str | None = Field(default=None, min_length=1)
    dir: str = ""


class _Rerank(_Text):
    type: Literal["rerank"]


class _Vector(_Model):
    type: Literal["embedding"]
    dimension: PositiveInt
    query_prefix: str = ""
    doc_prefix: str = ""


class _Embedding(_Vector, _Text):
    pooling: Literal["cls", "mean"] = "cls"


class _EG2(_Vector):
    adapter: Literal["eg2"]
    dir: str = Field(min_length=1)
    pooling: Literal["mean"] = "mean"
    max_seq_tokens: int = Field(default=4096, ge=16)
    long_threshold: PositiveInt = 128
    max_tokens_per_forward: PositiveInt = 8192
    enable_vision: bool = True
    enable_audio: bool = True
    vision_model: str = Field(default="onnx/vision_encoder_q4.onnx", min_length=1)
    audio_model: str = Field(default="onnx/audio_encoder_q4.onnx", min_length=1)


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: list[_Embedding | _Rerank | _EG2] = Field(min_length=1)


def load_specs(path: Path, threads: int) -> list[dict]:
    catalog = Catalog.model_validate(yaml.safe_load(path.read_text(encoding="utf8")))
    specs = []
    seen = set()
    for entry in catalog.models:
        if entry.id in seen:
            raise ValueError(f"duplicate model id: {entry.id}")
        seen.add(entry.id)
        spec = entry.model_dump()
        if isinstance(entry, _Text):
            spec["repo_id"] = entry.repo_id or entry.id
        specs.append({**spec, "ort_threads": threads})
    return specs
