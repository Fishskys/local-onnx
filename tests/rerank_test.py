import json, time, urllib.request, urllib.error

B = "http://127.0.0.1:8091"
MODEL = "hindsight-ai/hs-rerank-1"  # 无默认模型：每次必须显式传 model

def post(path, payload):
    req = urllib.request.Request(B+path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=300))
        return r, time.time()-t0, None
    except urllib.error.HTTPError as e:
        return None, time.time()-t0, (e.code, e.read().decode())

query = "如何用 Python 读取 CSV 文件？"
docs = [
    "使用 pandas 的 read_csv 函数可以方便地读取 CSV 文件。",
    "今天北京天气晴朗，气温 25 度。",
    "Java 中的 ArrayList 是动态数组实现。",
    "numpy 的 loadtxt 也能解析逗号分隔的文本数据。",
    "红烧肉的做法需要五花肉、冰糖和酱油。",
]

print("=== 无默认模型：省略/空白 model 应被拒 ===")
r, dt, err = post("/v1/rerank", {"query": query, "documents": docs})
print("  省略 model ->", "OK(拒绝 %s)" % err[0] if err and err[0] in (400, 422) else f"意外: {err or 'accepted'}")
r, dt, err = post("/v1/rerank", {"query": query, "documents": docs, "model": ""})
print("  空 model   ->", "OK(拒绝 %s)" % err[0] if err and err[0] == 400 else f"意外: {err or 'accepted'}")

print(f"\n=== 正式精排（model={MODEL}）===")
r, dt, err = post("/v1/rerank", {"query": query, "documents": docs, "top_n": 5, "model": MODEL})
if err:
    print("ERR", err)
else:
    print("model:", r["model"], "| took_ms:", r["took_ms"], "| wall:", f"{dt:.1f}s")
    print("query:", query)
    for item in r["results"]:
        i = item["index"]
        print(f"  score={item['score']:.4f}  #{i}  {docs[i]}")

print("\n=== 第二次（热态）===")
r, dt, err = post("/v1/rerank", {"query": query, "documents": docs, "model": MODEL})
print("  took_ms:", r.get("took_ms") if r else None, "| wall:", f"{dt:.2f}s")
