import base64
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from shared import check_tokens


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "")
    monkeypatch.setattr(server, "MAX_RESIDENT_MODELS", 1)
    monkeypatch.setattr(server, "QUEUE", server.InferenceQueue(2, 4, timeout=10))
    specs = {
        k: {"id": k, "type": "embedding", "backend": "onnx", "dimension": 2}
        for k in ("a", "b")
    }
    monkeypatch.setattr(server, "SPEC_BY_ID", specs)
    monkeypatch.setattr(server, "SPECS", list(specs.values()))
    started, finish = threading.Event(), threading.Event()
    instances = []

    class Backend:
        kind = "test"

        def __init__(self, spec):
            instances.append(weakref.ref(self))

        def modalities(self):
            return ["text"]

        def embed(self, texts, input_type=None, title=None):
            if texts == ["wait"]:
                started.set()
                assert finish.wait(5)
            return np.array([[1, 2]] * len(texts), dtype=np.float32), 3 * len(texts)

    monkeypatch.setattr(server, "_build_backend", Backend)
    with TestClient(server.app) as client:
        yield client, started, finish, instances
        finish.set()
        client.post("/admin/unload", json={"all": True})


def test_busy_model_is_not_evicted(api):
    client, started, finish, instances = api
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(
            client.post, "/v1/embeddings", json={"model": "a", "input": ["wait"]}
        )
        try:
            assert started.wait(3)
            assert client.post("/admin/unload", json={"all": True}).status_code == 409
            assert (
                client.post(
                    "/v1/embeddings", json={"model": "b", "input": ["x"]}
                ).status_code
                == 503
            )
            assert len(instances) == 1
        finally:
            finish.set()
        np.testing.assert_allclose(pending.result().json()["data"][0]["embedding"], [1, 2] / np.sqrt(5))


def test_worker_does_not_retain_unloaded_model(api):
    client, _, _, instances = api
    assert client.post(
        "/v1/embeddings", json={"model": "a", "input": ["hello"]}
    ).is_success
    assert client.post("/admin/unload", json={"model": "a"}).json()["unloaded"] == ["a"]
    gc.collect()
    assert instances[0]() is None


def test_lru_and_pin(api):
    client, _, _, instances = api
    result = client.post("/v1/embeddings", json={"model": "a", "input": "hi"}).json()
    assert result["data"] == [{"object": "embedding", "index": 0, "embedding": pytest.approx([1, 2] / np.sqrt(5))}]
    assert client.post("/v1/embeddings", json={"model": "b", "input": ["z"]}).is_success
    assert list(client.get("/health").json()["loaded_models"]) == ["b"]
    server.SPEC_BY_ID["b"]["idle_ttl_seconds"] = 0
    assert (
        client.post("/v1/embeddings", json={"model": "a", "input": ["a"]}).status_code
        == 503
    )
    assert len(instances) == 2


def test_native_api(api):
    client, *_ = api
    assert client.get("/").json()["service"] == "local-onnx"
    models = client.get("/v1/models").json()
    assert models["object"] == "list"
    model = models["data"][0]
    assert model == client.get("/v1/models/a").json()
    assert model["object"] == "model" and model["owned_by"] == "local-onnx"
    assert isinstance(model["created"], int)
    assert client.post("/v1/embed", json={}).status_code == 404
    for field in [{"input_type": "passage"}, {"normalize": True}]:
        assert (
            client.post(
                "/v1/embeddings", json={"model": "a", "input": ["hi"], **field}
            ).status_code
            == 422
        )


def test_total_token_limit_is_client_error(api, monkeypatch):
    client, *_ = api
    server.SPEC_BY_ID['b']['type'] = 'rerank'

    def reject(*args, **kwargs):
        check_tokens(5, 4)

    monkeypatch.setattr(server._build_backend, 'embed', reject)
    monkeypatch.setattr(server._build_backend, 'rerank', reject, raising=False)
    for endpoint, payload in [
        ('embeddings', {'model': 'a', 'input': ['test']}),
        ('rerank', {'model': 'b', 'query': 'test', 'documents': ['text']}),
    ]:
        response = client.post('/v1/' + endpoint, json=payload)
        assert response.status_code == 422
        assert 'MAX_TOTAL_TOKENS_PER_REQUEST=4' in response.json()['detail']


def test_embedding_request_limit(api, monkeypatch):
    client, *_ = api
    info = client.get('/info').json()
    assert info['max_total_tokens_per_request'] == 32768
    assert info['max_inputs_per_request'] == 256
    for count, status in [(256, 200), (257, 422)]:
        req = {'model': 'a', 'input': ['text'] * count}
        assert client.post('/v1/embeddings', json=req).status_code == status
    monkeypatch.setattr(server, 'MAX_INPUTS_PER_REQUEST', 2)
    assert client.get('/info').json()['max_inputs_per_request'] == 2
    for count, status in [(2, 200), (3, 422)]:
        req = {'model': 'a', 'input': ['text'] * count}
        assert client.post('/v1/embeddings', json=req).status_code == status


def test_embedding_batch_and_usage(api):
    client, *_ = api
    req = {"model": "a", "input": ["one", "two"], "encoding_format": "base64"}
    result = client.post("/v1/embeddings", json=req).json()
    assert result["object"] == "list" and result["model"] == "a"
    assert result["usage"] == {"prompt_tokens": 6, "total_tokens": 6}
    assert [row["index"] for row in result["data"]] == [0, 1]
    raw = base64.b64decode(result["data"][0]["embedding"])
    np.testing.assert_allclose(np.frombuffer(raw, dtype="<f4"), [1, 2] / np.sqrt(5))
    short = client.post("/v1/embeddings", json={**req, "dimensions": 1}).json()
    for row in short["data"]:
        assert np.frombuffer(base64.b64decode(row["embedding"]), dtype="<f4").tolist() == [1.0]
    for invalid in [
        {"input": []},
        {"input": [""]},
        {"dimensions": 3},
        {"encoding_format": "invalid"},
    ]:
        assert client.post("/v1/embeddings", json={**req, **invalid}).status_code == 422


@pytest.mark.parametrize('value', [0.0, np.nan, np.inf])
def test_invalid_vectors_are_not_served(api, monkeypatch, value):
    client, *_ = api
    monkeypatch.setattr(server.QUEUE, 'submit', lambda *args: (np.array([[value, 0]]), 1))
    assert client.post('/v1/embeddings', json={'model': 'a', 'input': 'x'}).status_code == 500


@pytest.mark.parametrize('route,field', [('image', 'images'), ('audio', 'audios'), ('multimodal', 'inputs')])
def test_media_normalization(api, monkeypatch, route, field):
    client, *_ = api
    rows = np.array([[3, 4], [-1e-30, 0]])
    result = (rows, False) if route == 'multimodal' else rows
    monkeypatch.setattr(server.QUEUE, 'submit', lambda *args: result)
    response = client.post('/v1/embed_' + route, json={'model': 'a', field: ['x', 'y']})
    np.testing.assert_allclose(response.json()['embeddings'], [[0.6, 0.8], [-1, 0]])


def test_routes(api):
    client, *_ = api
    versioned = {
        "/models",
        "/models/{model_id}",
        "/embeddings",
        "/embed_image",
        "/embed_audio",
        "/embed_multimodal",
        "/rerank",
    }
    schema = client.get("/openapi.json").json()
    version = schema['info']['version']
    assert version and version == client.get('/health').json()['version']
    assert client.get('/info').json()['version'] == version
    paths = schema["paths"]
    assert set(paths) == {"/", "/health", "/info", "/admin/unload"} | {
        "/v1" + p for p in versioned
    }
    for path in versioned:
        method = "GET" if path.startswith("/models") else "POST"
        assert (
            client.request(
                method, path.replace("{model_id}", "a"), follow_redirects=False
            ).status_code
            == 404
        )
    for path in ("/docs", "/redoc", "/health", "/info", "/v1/models/a"):
        assert client.get(path).is_success


def test_access_control(api, monkeypatch):
    import ipaddress

    client, *_ = api
    monkeypatch.setattr(server, "API_KEY", "example")
    monkeypatch.setattr(
        server, "_LOCAL_EXEMPT_NETS", [ipaddress.ip_network("127.0.0.1")]
    )
    assert client.get("/info", headers={"X-Real-IP": "127.0.0.1"}).status_code == 401
    assert client.get("/info", headers={"Authorization": "Bearer example"}).is_success
    assert client.get("/v1/models").status_code == 401
    assert client.get(
        "/v1/models", headers={"Authorization": "Bearer example"}
    ).is_success
