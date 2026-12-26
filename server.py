"""local-onnx：本地向量和重排序服务。

设计目标：本机"一处部署、多应用共用"。**模型清单（config-spec）驱动**：
所有可用模型在 models.yaml 里逐条登记，每条可独立配置 backend / dimension / 前缀等；
调用时必须显式传 model（无默认模型），发现模型统一走 GET /v1/models。

生命周期：**启动不加载任何模型**；某模型首次被调用时加载并常驻；
模型空闲达到 idle_ttl_seconds（默认 24 小时）后自动卸载；全局设为 0 关闭空闲回收。
TTL 为全局默认，可在 models.yaml 每条用 `idle_ttl_seconds` 覆盖（0=该模型常驻、永不被空闲或 LRU 卸载）。
另设 max_resident_models 上限，超出按 LRU 卸载最久未用者（常驻模型不参与淘汰）。

后端按 type 分派，模型专属行为由 backends/adapters 注册。

接口：
  GET  /                 -> 服务概要
  GET  /health           -> 存活 + 已加载模型 + 队列
  GET  /info             -> 全量配置（清单/维度/线程/批/生命周期/队列）
  GET  /v1/models           -> 模型列表（embedding + rerank）
  GET  /v1/models/{id}      -> 单个模型详情
  POST /v1/embeddings       -> {"input": str | [str], "model": REQUIRED}
  POST /v1/embed_image      -> {"images":[base64|data-url|/path], "model": REQUIRED}
  POST /v1/embed_audio      -> {"audios":[base64|data-url|/path(WAV)], "model": REQUIRED}
  POST /v1/embed_multimodal -> {"inputs":[{content:[{type:text|image|audio,...}]}|str], "model": REQUIRED}（图文音交错→单向量）
  POST /v1/rerank           -> {"query","documents","top_n"?,"model": REQUIRED}
  POST /admin/unload     -> {"model": id, "all"?: true}（手动卸载，释放内存）

鉴权：设置 API_KEY 后，除 /、/health 外都要 Authorization: Bearer <key>；留空关闭。
并发：推理请求共用 FIFO 队列，默认并发执行 2 个请求；积压超限 503+Retry-After。
"""
from __future__ import annotations

import base64
import gc
import io
import ipaddress
import logging
import os
import queue
import threading
import time
import tomllib
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger('uvicorn.error')

from backends.adapters import ADAPTERS
from backends.audio import decode_wav_to_waveform
from backends.embedding import EmbeddingBackend
from backends.rerank import RerankBackend
from catalog import load_specs
from shared import TokenLimitExceeded, l2


# --------------------------------------------------------------------------- #
# 基础环境
# --------------------------------------------------------------------------- #
def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


CACHE_DIR = _env("MODEL_CACHE_DIR", "/models")
ORT_THREADS = max(1, _env_int("ORT_THREADS", 2))
MAX_INPUTS_PER_REQUEST = max(1, _env_int("MAX_INPUTS_PER_REQUEST", 256))
MAX_TOTAL_TOKENS_PER_REQUEST = max(1, _env_int("MAX_TOTAL_TOKENS_PER_REQUEST", 32768))
API_KEY = _env("API_KEY", "")


# 本机/受信网段免鉴权白名单（逗号分隔的 CIDR）。
# 默认留空，不按来源网段豁免鉴权。
# 安全提示：docker userland-proxy 会把经发布端口进来的所有流量改写成网关 IP，
# 而"针对本服务(按容器名)的访问"才来自本服务 docker 子网；因此只填本服务
# 子网（如 <本服务 docker 子网 CIDR>）可精确放行本机服务、不误伤 LAN。
_LOCAL_EXEMPT_NETS: list = []
for _cidr in (s.strip() for s in _env("LOCAL_EXEMPT_NETS", "").split(",")):
    if not _cidr:
        continue
    try:
        _LOCAL_EXEMPT_NETS.append(ipaddress.ip_network(_cidr, strict=False))
    except ValueError:
        logger.warning('Invalid exempt network: %r', _cidr)

# 生命周期
IDLE_TTL_SECONDS = max(0, _env_int("IDLE_TTL_SECONDS", 86400))  # 0 = 永不因空闲卸载
MAX_RESIDENT_MODELS = max(1, _env_int("MAX_RESIDENT_MODELS", 3))
JANITOR_INTERVAL = max(1, _env_int("IDLE_CHECK_INTERVAL_SECONDS", 15))

INFERENCE_WORKERS = max(1, _env_int("INFERENCE_WORKERS", 2))
INFERENCE_QUEUE_DEPTH = max(1, _env_int("INFERENCE_QUEUE_DEPTH", 128))
# 超时取消尚未开始的任务；运行中的原生推理不能强制中断。
INFERENCE_TIMEOUT_SECONDS = max(0, _env_int("INFERENCE_TIMEOUT_SECONDS", 120))


CATALOG_PATH = Path(_env('MODELS_CONFIG', str(Path(__file__).with_name('models.yaml'))))
SPECS = load_specs(CATALOG_PATH, ORT_THREADS)
CATALOG_CREATED = int(CATALOG_PATH.stat().st_mtime)
SPEC_BY_ID: dict[str, dict] = {s["id"]: s for s in SPECS}


def _check_allowed(name: str) -> None:
    if name not in SPEC_BY_ID:
        avail = ", ".join(SPEC_BY_ID) or "(清单为空，请配置 models.yaml)"
        raise KeyError(f"unknown model {name!r}; available: {avail}")


# --------------------------------------------------------------------------- #
# FIFO 推理队列
# --------------------------------------------------------------------------- #
class QueueFull(RuntimeError):
    """队列已满：调用方应回 503 + Retry-After。"""


class InferenceTimeout(RuntimeError):
    """单请求墙钟超时：调用方应回 504（可重试）。"""


class InferenceQueue:
    def __init__(self, workers: int, depth: int, timeout: float | None = None) -> None:
        self.workers = workers
        self.depth = depth
        # 单任务墙钟超时（秒）：超时向调用方抛 TimeoutError（→504），让请求快速失败、
        # 避免客户端已断开、服务端仍无限计算的“幽灵卡死”。0/None = 不超时。
        self.timeout = float(timeout) if timeout else None
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._lock = threading.Lock()
        self._running = 0
        self._completed = 0
        self._rejected = 0
        self._timed_out = 0
        self._started = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            for index in range(self.workers):
                threading.Thread(target=self._run, name=f"inference-{index}", daemon=True).start()

    def _run(self) -> None:
        while True:
            fn, args, kwargs, future = self._queue.get()
            with self._lock:
                self._running += 1
            try:
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(fn(*args, **kwargs))
                except BaseException as exc:  # noqa: BLE001
                    future.set_exception(exc)
            finally:
                with self._lock:
                    self._running -= 1
                    self._completed += 1
                self._queue.task_done()
                # Do not pin a completed batch or model while waiting for work.
                del fn, args, kwargs, future

    def submit(self, fn, *args, **kwargs):
        self.start()
        deadline = None if not self.timeout else time.monotonic() + self.timeout
        future: Future = Future()
        try:
            self._queue.put_nowait((fn, args, kwargs, future))
        except queue.Full as exc:
            with self._lock:
                self._rejected += 1
            raise QueueFull(f"inference queue full (depth={self.depth}, workers={self.workers})") from exc
        try:
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            return future.result(timeout=timeout)
        except FuturesTimeoutError as exc:
            # 注意：py3.11+ 中 futures.TimeoutError 即内置 TimeoutError。若任务自身
            # 抛了 TimeoutError，future 已 done——此时原样上抛（走 500），不当作队列超时。
            if future.done():
                raise
            # 否则是我们等待超时：标记 future 取消（worker 完成时 set_running_or_notify_cancel
            # 会失败而跳过），返回 504，让请求快速失败而非无限期挂着。
            future.cancel()
            with self._lock:
                self._timed_out += 1
            raise InferenceTimeout(
                f"inference timed out after {self.timeout}s "
                f"(queue={self._queue.qsize()}, running={self._running})"
            ) from exc

    def stats(self) -> dict:
        with self._lock:
            return {
                "workers": self.workers, "queue_depth": self.depth, "timeout_s": self.timeout,
                "waiting": self._queue.qsize(), "running": self._running,
                "completed": self._completed, "rejected": self._rejected,
                "timed_out": self._timed_out,
            }


QUEUE = InferenceQueue(INFERENCE_WORKERS, INFERENCE_QUEUE_DEPTH, timeout=INFERENCE_TIMEOUT_SECONDS)


def _busy(exc: QueueFull) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "5"})


def _timeout(exc: InferenceTimeout) -> HTTPException:
    """推理墙钟超时 → 504（可重试）。让请求快速失败，而不是无限期挂着。"""
    return HTTPException(status_code=504, detail=str(exc), headers={"Retry-After": "5"})


def _build_backend(spec: dict):
    cls = RerankBackend if spec['type'] == 'rerank' else EmbeddingBackend
    if 'adapter' in spec:
        cls = ADAPTERS[spec['adapter']]
    return cls(spec, CACHE_DIR, MAX_INPUTS_PER_REQUEST, MAX_TOTAL_TOKENS_PER_REQUEST)


# --------------------------------------------------------------------------- #
# 模型注册表：懒加载 + 空闲卸载 + LRU
# --------------------------------------------------------------------------- #
_registry: dict[str, object] = {}
_dims: dict[str, int | None] = {}
_modalities: dict[str, list] = {}
_last_used: dict[str, float] = {}
_active: dict[str, int] = {}
_lru: list[str] = []
_reg_lock = threading.Lock()
_janitor_started = False


def _do_unload(name: str, reason: str) -> None:
    """在锁内调用：从注册表移除并释放引用 + gc。"""
    backend = _registry.pop(name, None)
    _dims.pop(name, None)
    _modalities.pop(name, None)
    _last_used.pop(name, None)
    if name in _lru:
        _lru.remove(name)
    del backend
    gc.collect()
    # 把已释放的堆内存归还操作系统（glibc）；否则 RSS 会滞留不降
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        logger.debug('allocator does not support malloc_trim')
    logger.info('unloaded model=%s reason=%s', name, reason)


def _effective_ttl(name: str) -> int:
    """本模型的空闲卸载阈值（秒）：模型显式 idle_ttl_seconds 优先，否则回落全局。
    返回 0 表示永不因空闲卸载；max() 保证 ``-1`` 哨兵不被误判为有效阈值。"""
    v = SPEC_BY_ID.get(name, {}).get("idle_ttl_seconds")
    return max(0, IDLE_TTL_SECONDS if v is None else v)


def _is_pinned(name: str) -> bool:
    """idle_ttl_seconds == 0 -> 常驻：不被空闲回收，也不被 LRU 容量淘汰。"""
    v = SPEC_BY_ID.get(name, {}).get("idle_ttl_seconds")
    return v is not None and v <= 0


def _evict_for_capacity(keep: str) -> None:
    while len(_registry) >= MAX_RESIDENT_MODELS:
        # 候选：除本次保留者外、且非常驻（idle_ttl_seconds!=0）的已加载模型，按 LRU 取最久未用。
        victim = next((m for m in _lru if m != keep and not _is_pinned(m) and not _active.get(m)), None)
        if victim is None:
            raise QueueFull('all model slots are busy or pinned')
        _do_unload(victim, "LRU capacity")


def _janitor_loop() -> None:
    while True:
        time.sleep(JANITOR_INTERVAL)
        now = time.monotonic()
        with _reg_lock:
            idle = [m for m, ts in _last_used.items()
                    if not _active.get(m) and (ttl := _effective_ttl(m)) > 0 and now - ts >= ttl]
            for m in idle:
                _do_unload(m, f"idle>{_effective_ttl(m)}s")


def _ensure_janitor() -> None:
    global _janitor_started
    with _reg_lock:
        if _janitor_started:
            return
        _janitor_started = True
    threading.Thread(target=_janitor_loop, name="idle-janitor", daemon=True).start()


def _acquire_backend(name: str):
    """确保 name 的后端已加载并返回；按需加载、空闲计时、LRU 淘汰。"""
    _check_allowed(name)
    _ensure_janitor()
    with _reg_lock:
        if name in _registry:
            _active[name] = _active.get(name, 0) + 1
            return _registry[name]
        _evict_for_capacity(keep=name)
        spec = SPEC_BY_ID[name]
        backend = _build_backend(spec)
        if spec.get("type") == "rerank":
            _dims[name] = None
        else:
            measured = backend.dim() if hasattr(backend, "dim") else None
            if measured is not None:
                _dims[name] = measured
                expected = spec.get("dimension")
                if expected and measured != expected:
                    logger.warning('dimension mismatch model=%s expected=%s measured=%s', name, expected, measured)
            else:
                _dims[name] = spec.get("dimension")
        _modalities[name] = backend.modalities()
        _registry[name] = backend
        _active[name] = 1
        _last_used[name] = time.monotonic()
        _lru.append(name)
        logger.info('loaded model=%s dim=%s', name, _dims[name])
        return backend


def _infer(name, operation):
    # The worker owns the lease even if the HTTP caller times out.
    backend = _acquire_backend(name)
    try:
        return operation(backend)
    except TokenLimitExceeded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        with _reg_lock:
            _active[name] -= 1
            if not _active[name]:
                del _active[name]
                _last_used[name] = time.monotonic()
                _lru.remove(name)
                _lru.append(name)


# --------------------------------------------------------------------------- #
# 鉴权
# --------------------------------------------------------------------------- #
def _client_in_exempt_nets(request: Request) -> bool:
    """判断请求来源是否落在 LOCAL_EXEMPT_NETS 白名单内（默认空→永不免鉴权）。

    只使用连接地址，不信任直接提交的 X-Real-IP。
    """
    if not _LOCAL_EXEMPT_NETS:
        return False
    ip = request.client.host if request.client else ''
    if not ip:
        return False
    try:
        addr = ipaddress.ip_address(ip.strip())
    except ValueError:
        return False
    return any(addr in net for net in _LOCAL_EXEMPT_NETS)


def require_key(request: Request, authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        return
    if _client_in_exempt_nets(request):
        return
    if not authorization or authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="invalid or missing API key",
                            headers={"WWW-Authenticate": "Bearer"})


# --------------------------------------------------------------------------- #
# FastAPI 应用
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app):
    logger.info('local-onnx catalog=%d ttl=%s slots=%s', len(SPECS), IDLE_TTL_SECONDS, MAX_RESIDENT_MODELS)
    yield


with Path(__file__).with_name('pyproject.toml').open('rb') as metadata:
    VERSION = tomllib.load(metadata)['project']['version']
app = FastAPI(title="local-onnx", version=VERSION, lifespan=lifespan)


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: str | list[str] = Field(min_length=1)
    encoding_format: Literal['float', 'base64'] = 'float'
    dimensions: int | None = Field(default=None, gt=0)
    user: str | None = None
    model: str
    input_type: Literal['query', 'document'] | None = None
    # 文档可选标题，用于 doc_prefix 里的 {title} 占位（EG2 建议带标题）。
    title: str | None = None


class EmbedImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: list[str] = Field(min_length=1)
    model: str


class EmbedAudioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audios: list[str] = Field(min_length=1)   # WAV：data-url / base64 / 服务器本地绝对路径
    model: str


class MultimodalPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str                      # "text" | "image" | "audio"
    text: str | None = None     # type=text 时
    image: str | None = None    # type=image 时（data-url / base64 / 服务器本地绝对路径）
    audio: str | None = None    # type=audio 时（WAV 的 data-url / base64 / 服务器本地绝对路径）


class MultimodalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: list[MultimodalPart] = Field(min_length=1)


class EmbedMultimodalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    # 每项：裸字符串（= 单个 text part），或 {"content":[...]}（图文交错）
    inputs: list[str | MultimodalInput] = Field(min_length=1)
    input_type: Literal['query', 'document'] | None = None
    title: str | None = None


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    documents: list[str] = Field(default_factory=list)
    top_n: int | None = None
    model: str  # 必填：无默认模型，省略 → 422，空白 → 400


class AdminUnloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    all: bool | None = False


def _resolve_model(requested: str | None, want_type: str = "embedding") -> str:
    if not requested or not requested.strip():
        raise HTTPException(status_code=400, detail="`model` is required; see GET /v1/models for available models")
    name = requested.strip()
    if name not in SPEC_BY_ID:
        raise HTTPException(status_code=404,
                            detail=f"unknown model {name!r}; available: {', '.join(SPEC_BY_ID) or '(none configured)'}")
    have = SPEC_BY_ID[name].get("type") or "embedding"
    if have != want_type:
        raise HTTPException(status_code=400, detail=f"model {name!r} is type {have!r}, not {want_type!r}")
    return name


def _decode_image(spec: str):
    from PIL import Image
    if spec.startswith("data:"):
        spec = spec.split(",", 1)[1]
    if os.path.isabs(spec) and os.path.exists(spec):
        return Image.open(spec).convert("RGB")
    raw = base64.b64decode(spec)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _loaded_summary() -> dict:
    now = time.monotonic()
    out = {}
    for k in list(_registry):
        last = _last_used.get(k, now)
        out[k] = {
            "dim": _dims.get(k),
            "modalities": _modalities.get(k),
            "type": SPEC_BY_ID.get(k, {}).get("type"),
            "active": _active.get(k, 0),
            "idle_seconds": 0 if _active.get(k) else round(now - last, 1),
        }
    return out


def _model_entry(name: str) -> dict:
    spec = SPEC_BY_ID[name]
    loaded = name in _registry
    entry = {
        "id": name,
        "object": "model", "owned_by": "local-onnx", "created": CATALOG_CREATED,
        "type": spec.get("type") or "embedding",
        "backend": spec['backend'],
        "adapter": spec.get('adapter'),
        "loaded": loaded,
    }
    if spec.get("type") == "rerank":
        entry["capabilities"] = ["rerank"]
    if loaded:
        entry["dimension"] = _dims.get(name)
        entry["modalities"] = _modalities.get(name)
    elif spec.get("dimension"):
        entry["dimension_configured"] = spec.get("dimension")
    return entry


@app.get("/")
def root():
    return {
        "service": "local-onnx",
        "version": VERSION,
        "models_endpoint": "/v1/models",
        "note": "no default model: pass `model` in every request; GET /v1/models lists all",
        "endpoints": ["/health", "/info", "/v1/models", "/v1/embeddings", "/v1/embed_image", "/v1/embed_audio", "/v1/embed_multimodal", "/v1/rerank", "/admin/unload"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": VERSION,
        "catalog": list(SPEC_BY_ID.keys()),
        "loaded_models": _loaded_summary(),
        "idle_ttl_seconds": IDLE_TTL_SECONDS,
        "max_resident_models": MAX_RESIDENT_MODELS,
        "auth": bool(API_KEY), "queue": QUEUE.stats(),
    }


@app.get("/info", dependencies=[Depends(require_key)])
def info():
    return {
        "config_source": str(CATALOG_PATH),
        "version": VERSION,
        "max_total_tokens_per_request": MAX_TOTAL_TOKENS_PER_REQUEST,
        "catalog": list(SPEC_BY_ID.keys()),
        "models": [{
            "id": s["id"], "type": s.get("type"), "backend": s.get("backend"),
            "adapter": s.get('adapter'),
            "dimension_configured": s.get("dimension"),
            "query_prefix": s.get("query_prefix") or None,
            "doc_prefix": s.get("doc_prefix") or None,
            "normalization": "l2" if s["type"] == "embedding" else None,
            "batch_size": s.get("batch_size"),
            "max_batch_tokens": s.get("max_batch_tokens"),
            "long_threshold": s.get("long_threshold"),
            "max_seq_tokens": s.get("max_seq_tokens"),
            "max_tokens_per_forward": s.get("max_tokens_per_forward"),
            "model_file": s.get("model_file"),
            "idle_ttl_seconds": s.get("idle_ttl_seconds"),        # None=继承全局
            "effective_idle_ttl": _effective_ttl(s["id"]),        # 0=永不自动卸载
        } for s in SPECS],
        "lifecycle": {
            "idle_ttl_seconds": IDLE_TTL_SECONDS,
            "idle_check_interval_seconds": JANITOR_INTERVAL,
            "max_resident_models": MAX_RESIDENT_MODELS,
            "loaded": list(_registry),
        },
        "cache_dir": CACHE_DIR, "max_inputs_per_request": MAX_INPUTS_PER_REQUEST, "ort_threads": ORT_THREADS,
        "auth": bool(API_KEY), "inference": QUEUE.stats(),
    }


v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


@v1.get("/models")
def models():
    return {"object": "list", "data": [_model_entry(n) for n in SPEC_BY_ID]}


@v1.get("/models/{model_id:path}")
def model_detail(model_id: str):
    if model_id not in SPEC_BY_ID:
        raise HTTPException(status_code=404,
                            detail=f"unknown model {model_id!r}; available: {', '.join(SPEC_BY_ID) or '(none)'}")
    return _model_entry(model_id)


@v1.post("/embeddings")
def embed(req: EmbedRequest):
    texts = [req.input] if isinstance(req.input, str) else req.input
    if len(texts) > MAX_INPUTS_PER_REQUEST or not all(texts):
        raise HTTPException(status_code=422, detail=f"expected 1 to {MAX_INPUTS_PER_REQUEST} non-empty strings")
    name = _resolve_model(req.model, "embedding")
    if req.dimensions is not None and req.dimensions > SPEC_BY_ID[name]['dimension']:
        raise HTTPException(status_code=422, detail='dimensions exceeds model dimension')
    try:
        vecs, tokens = QUEUE.submit(_infer, name, lambda b: b.embed(texts, input_type=req.input_type, title=req.title))
        if req.dimensions is not None and req.dimensions > vecs.shape[1]:
            raise HTTPException(status_code=422, detail='dimensions exceeds output dimension')
        vecs = l2(vecs[:, :req.dimensions])
    except HTTPException:
        raise
    except QueueFull as e:
        raise _busy(e) from e
    except InferenceTimeout as e:
        raise _timeout(e) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"embedding failed: {e}") from e
    data = []
    for index, row in enumerate(vecs):
        value = (base64.b64encode(row.astype('<f4', copy=False)).decode('ascii')
                 if req.encoding_format == 'base64' else row.tolist())
        data.append({'object': 'embedding', 'index': index, 'embedding': value})
    return {'object': 'list', 'model': name, 'data': data,
            'usage': {'prompt_tokens': tokens, 'total_tokens': tokens}}


@v1.post("/embed_image")
def embed_image(req: EmbedImageRequest):
    if len(req.images) > MAX_INPUTS_PER_REQUEST:
        raise HTTPException(status_code=422, detail=f"too many images ({len(req.images)} > MAX_INPUTS_PER_REQUEST={MAX_INPUTS_PER_REQUEST})")
    name = _resolve_model(req.model, "embedding")
    def encode(backend):
        if "image" not in backend.modalities():
            raise HTTPException(status_code=400, detail=f"model {name!r} has no image modality")
        pil = [_decode_image(s) for s in req.images]
        return backend.embed_images(pil)
    try:
        vecs = l2(QUEUE.submit(_infer, name, encode))
    except QueueFull as e:
        raise _busy(e) from e
    except InferenceTimeout as e:
        raise _timeout(e) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"image embedding failed: {e}") from e
    return {"embeddings": vecs.tolist(), "model": name,
            "dimension": int(vecs.shape[1]) if len(vecs) else 0,
            "count": len(vecs), "modality": "image"}


@v1.post("/embed_audio")
def embed_audio(req: EmbedAudioRequest):
    if len(req.audios) > MAX_INPUTS_PER_REQUEST:
        raise HTTPException(status_code=422, detail=f"too many audios ({len(req.audios)} > MAX_INPUTS_PER_REQUEST={MAX_INPUTS_PER_REQUEST})")
    name = _resolve_model(req.model, "embedding")
    try:
        vecs = l2(QUEUE.submit(_infer, name, lambda b: _encode_audio(b, name, req)))
    except QueueFull as e:
        raise _busy(e) from e
    except InferenceTimeout as e:
        raise _timeout(e) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'audio embedding failed: {e}') from e
    return {'embeddings': vecs.tolist(), 'model': name, 'dimension': int(vecs.shape[1]) if len(vecs) else 0,
            'count': len(vecs), 'modality': 'audio'}


def _encode_audio(backend, name, req):
    if "audio" not in backend.modalities():
        raise HTTPException(status_code=400, detail=f"model {name!r} has no audio modality")
    waves = []
    for spec in req.audios:
        if spec.startswith("data:"):
            spec = spec.split(",", 1)[1]
        try:  # 解码失败（非 WAV/损坏）→ 400，与其他 5xx 区分
            if os.path.isabs(spec) and os.path.exists(spec):
                raw = Path(spec).read_bytes()
            else:
                raw = base64.b64decode(spec)
            waves.append(decode_wav_to_waveform(raw))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"failed to decode audio: {e}") from e
    return backend.embed_audio(waves)


@v1.post("/embed_multimodal")
def embed_multimodal(req: EmbedMultimodalRequest):
    if len(req.inputs) > MAX_INPUTS_PER_REQUEST:
        raise HTTPException(status_code=422, detail=f"too many inputs ({len(req.inputs)} > MAX_INPUTS_PER_REQUEST={MAX_INPUTS_PER_REQUEST})")
    name = _resolve_model(req.model, "embedding")
    t0 = time.monotonic()

    # 规范化每个输入为 parts 列表，并在服务端校验 part 字段
    docs: list[list[dict[str, Any]]] = []
    for i, item in enumerate(req.inputs):
        if isinstance(item, str):
            docs.append([{"type": "text", "text": item}])
            continue
        parts: list[dict[str, Any]] = []
        for p in item.content:
            if p.type == "text":
                if p.text is None:
                    raise HTTPException(status_code=422, detail=f"inputs[{i}] text part missing `text`")
                parts.append({"type": "text", "text": p.text})
            elif p.type == "image":
                if p.image is None:
                    raise HTTPException(status_code=422, detail=f"inputs[{i}] image part missing `image`")
                parts.append({"type": "image", "image": p.image})
            elif p.type == "audio":
                if p.audio is None:
                    raise HTTPException(status_code=422, detail=f"inputs[{i}] audio part missing `audio`")
                parts.append({"type": "audio", "audio": p.audio})
            else:
                raise HTTPException(status_code=422, detail=f"inputs[{i}] part type must be 'text', 'image' or 'audio'")
        if not parts:
            raise HTTPException(status_code=422, detail=f"inputs[{i}] content is empty")
        docs.append(parts)

    def encode(backend):
        if "image" not in backend.modalities() and any(p["type"] == "image" for d in docs for p in d):
            raise HTTPException(status_code=400, detail=f"model {name!r} has no image modality")
        if "audio" not in backend.modalities() and any(p["type"] == "audio" for d in docs for p in d):
            raise HTTPException(status_code=400, detail=f"model {name!r} has no audio modality")
        # 图片规格 → PIL（解码失败在服务端先捕获，返回 400）
        for d in docs:
            for p in d:
                if p["type"] == "image":
                    try:
                        p["image"] = _decode_image(p["image"])
                    except Exception as e:
                        raise HTTPException(status_code=400, detail=f"failed to decode image: {e}") from e
                elif p["type"] == "audio":
                    try:  # WAV 规格 → 16kHz 单声道 float32 波形（解码在服务端先做，失败返回 400）
                        spec = p["audio"]
                        if spec.startswith("data:"):
                            spec = spec.split(",", 1)[1]
                        if os.path.isabs(spec) and os.path.exists(spec):
                            raw = Path(spec).read_bytes()
                        else:
                            raw = base64.b64decode(spec)
                        p["audio"] = decode_wav_to_waveform(raw)
                    except Exception as e:
                        raise HTTPException(status_code=400, detail=f"failed to decode audio: {e}") from e
        return backend.embed_multimodal(docs, input_type=req.input_type, title=req.title)
    try:
        vecs, truncated = QUEUE.submit(_infer, name, encode)
        vecs = l2(vecs)
    except QueueFull as e:
        raise _busy(e) from e
    except InferenceTimeout as e:
        raise _timeout(e) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"multimodal embedding failed: {e}") from e

    return {"embeddings": vecs.tolist(), "model": name,
            "dimension": int(vecs.shape[1]) if len(vecs) else 0,
            "count": len(vecs), "modality": "multimodal",
            "input_type": req.input_type, "truncated": bool(truncated),
            "latency_ms": round((time.monotonic() - t0) * 1000, 1)}


@v1.post("/rerank")
def rerank(req: RerankRequest):
    rerank_ids = [s["id"] for s in SPECS if s.get("type") == "rerank"]
    if not rerank_ids:
        raise HTTPException(status_code=404, detail="rerank is not enabled (no rerank model in catalog)")
    # 无默认模型：必须显式传 model；空白 → 400（缺失已由 pydantic 拦为 422）。
    if not req.model or not req.model.strip():
        raise HTTPException(status_code=400, detail="`model` is required; see GET /v1/models for available rerank models")
    target = req.model.strip()
    if target not in SPEC_BY_ID or (SPEC_BY_ID[target].get("type") != "rerank"):
        raise HTTPException(status_code=404, detail=f"unknown rerank model {target!r}; available: {', '.join(rerank_ids)}")
    documents = [d for d in req.documents if isinstance(d, str)]
    if not documents:
        return {"results": [], "model": target, "took_ms": 0}
    t0 = time.monotonic()
    try:
        scores = QUEUE.submit(_infer, target, lambda b: b.rerank(req.query, documents))
    except HTTPException:
        raise
    except QueueFull as e:
        raise _busy(e) from e
    except InferenceTimeout as e:
        raise _timeout(e) from e
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"rerank unavailable: {e}") from e
    ranked = sorted(
        ({"index": i, "score": float(s)}
         for i, s in enumerate(scores)),
        key=lambda x: x["score"], reverse=True,
    )
    if req.top_n is not None:
        ranked = ranked[: max(0, req.top_n)]
    return {"results": ranked, "model": target, "took_ms": round((time.monotonic() - t0) * 1000)}


app.include_router(v1)


@app.post("/admin/unload", dependencies=[Depends(require_key)])
def admin_unload(req: AdminUnloadRequest):
    with _reg_lock:
        if req.all:
            targets = list(_registry.keys())
        elif req.model and req.model.strip():
            targets = [req.model.strip()] if req.model.strip() in _registry else []
        else:
            raise HTTPException(status_code=400, detail="provide `model` or `all: true`")
        if any(_active.get(t) for t in targets):
            raise HTTPException(status_code=409, detail='model in use; retry after inference')
        for t in targets:
            _do_unload(t, "manual")
        return {"unloaded": targets, "resident": list(_registry)}
