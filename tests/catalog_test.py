import json, urllib.request, urllib.error

B = "http://127.0.0.1:8091"

def req(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(B+path, data=data, method=method,
                               headers={"Content-Type": "application/json"} if data else {})
    try:
        return urllib.request.urlopen(r, timeout=120).status, json.load(urllib.request.urlopen(
            urllib.request.Request(B+path, data=data, method=method,
                                   headers={"Content-Type": "application/json"} if data else {}), timeout=120))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")

def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(B+path, data=data, method=method,
                               headers={"Content-Type": "application/json"} if data else {})
    try:
        resp = urllib.request.urlopen(r, timeout=120)
        return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try: body = json.loads(body)
        except Exception: pass
        return e.code, body

print("== GET /v1/models ==")
s, d = call("GET", "/v1/models")
print(" status", s)
for m in d["data"]:
    print("   ", m)

print("\n== GET /v1/models/embeddinggemma-2 ==")
s, d = call("GET", "/v1/models/embeddinggemma-2"); print(" status", s, "->", d)

print("\n== POST /v1/embeddings 不带 model（应 422 校验失败/400）==")
s, d = call("POST", "/v1/embeddings", {"input": ["hi"]}); print(" status", s, "->", d)

print("\n== POST /v1/embeddings model='' 空串（应 400）==")
s, d = call("POST", "/v1/embeddings", {"input": ["hi"], "model": ""}); print(" status", s, "->", d)

print("\n== POST /v1/embeddings 未知模型（应 404）==")
s, d = call("POST", "/v1/embeddings", {"input": ["hi"], "model": "no-such-model"}); print(" status", s, "->", d)

print("\n== POST /v1/embeddings 指定 bge（应 200, 512d）==")
s, d = call("POST", "/v1/embeddings", {"input": ["测试文本"], "model": "BAAI/bge-small-zh-v1.5"})
print(" status", s, "| model", d.get("model"), "| dim", len(d['data'][0]['embedding']))

print("\n== POST /v1/embeddings 指定 embeddinggemma-2（应 200, 512d）==")
s, d = call("POST", "/v1/embeddings", {"input": ["hello"], "model": "embeddinggemma-2"})
print(" status", s, "| model", d.get("model"), "| dim", len(d['data'][0]['embedding']))

print("\n== 加载后 /v1/models 应显示 2 个 loaded 且带 dimension/模态 ==")
s, d = call("GET", "/v1/models")
for m in d["data"]:
    print("   ", m)
