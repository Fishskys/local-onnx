"""冒烟测试：/v1/embed_multimodal 图文交错嵌入（需先启动服务，默认 127.0.0.1:8091）。

覆盖：纯文本文档 / 图文交错 / 多图交错 / 纯图，校验计数、维度、L2、可区分性，以及错误码。
用标准库 + Pillow，不依赖测试框架；全部通过打印 ALL PASS，否则退出码非 0。
"""
import base64, io, json, math, os, urllib.error, urllib.request

from PIL import Image, ImageDraw

B = os.environ.get("LE_API", "http://127.0.0.1:8091")
M = "embeddinggemma-2"
_KEY = os.environ.get("LE_KEY", "")


def post(path, payload):
    headers = {"Content-Type": "application/json"}
    if _KEY:
        headers["Authorization"] = "Bearer " + _KEY
    req = urllib.request.Request(B + path, data=json.dumps(payload).encode(), headers=headers)
    try:
        return json.load(urllib.request.urlopen(req, timeout=300)), None
    except urllib.error.HTTPError as e:
        return None, (e.code, e.read().decode())


def b64(im):
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img(color, shape="circle"):
    im = Image.new("RGB", (448, 448), (255, 255, 255)); d = ImageDraw.Draw(im)
    (d.ellipse if shape == "circle" else d.rectangle)([80, 80, 368, 368], fill=color)
    return im


def cos(a, b): return sum(x * y for x, y in zip(a, b))


def wav_url(freq, sec=2.0, sr=16000, amp=0.3):
    """生成 data-url 形式的单声道 16-bit WAV 正弦音（供 /v1/embed_audio 与音频 part 用）。"""
    import struct, wave
    n = int(sr * sec)
    pcm = b"".join(
        struct.pack("<h", int(max(-1.0, min(1.0, amp * math.sin(2 * math.pi * freq * i / sr))) * 32767))
        for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()



fails = 0
def check(cond, msg):
    global fails
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails += 1


red, blue = img((210, 30, 30), "circle"), img((30, 30, 200), "rect")

print("=== 1) 纯文本文档（string 简写）===")
r, err = post("/v1/embed_multimodal", {"model": M, "inputs": ["一篇关于集成电路设计的文档。"]})
check(err is None, f"无错误 {err}")
if r:
    check(r["count"] == 1, "count==1")
    check(r["dimension"] == 512, "dimension==512")
    check(abs(math.sqrt(cos(r["embeddings"][0], r["embeddings"][0])) - 1) < 1e-3, "L2 归一化")
    check(r["modality"] == "multimodal", "modality=multimodal")

print("=== 2) 图文交错（text+image+text）===")
r2, err = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [
    {"type": "text", "text": "Figure 1 shows the encoder stack."},
    {"type": "image", "image": b64(red)},
    {"type": "text", "text": "The caption continues."}]}]})
check(err is None, f"无错误 {err}")
if r2:
    check(r2["truncated"] is False, "truncated=False")

print("=== 3) 多图交错（text+img+text+img+text）===")
r3, err = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [
    {"type": "text", "text": "Left:"}, {"type": "image", "image": b64(red)},
    {"type": "text", "text": "Right:"}, {"type": "image", "image": b64(blue)},
    {"type": "text", "text": "End."}]}]})
check(err is None, f"无错误 {err}")

print("=== 4) 纯图 content ===")
r4, err = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [{"type": "image", "image": b64(red)}]}]})
check(err is None, f"无错误 {err}")

print("=== 5) 可区分性：同文本 + 不同图 ===")
a, _ = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [
    {"type": "text", "text": "a circuit diagram"}, {"type": "image", "image": b64(red)}]}]})
b, _ = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [
    {"type": "text", "text": "a circuit diagram"}, {"type": "image", "image": b64(blue)}]}]})
if a and b:
    c = cos(a["embeddings"][0], b["embeddings"][0])
    check(c < 0.999, f"不同图向量不同 (cos={c:.4f})")

print("=== 6) input_type + title 不报错 ===")
r6, err = post("/v1/embed_multimodal", {"model": M, "input_type": "document", "title": "Some Paper",
                                     "inputs": ["a document body"]})
check(err is None, f"无错误 {err}")

print("=== 7) 错误码 ===")
_, e = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [{"type": "video", "text": "x"}]}]})
check(e is not None and e[0] == 422, f"非法 part type -> 422, got {e and e[0]}")
_, e = post("/v1/embed_multimodal", {"model": "no-such-model", "inputs": ["x"]})
check(e is not None and e[0] == 404, f"未知模型 -> 404, got {e and e[0]}")
_, e = post("/v1/embed_multimodal", {"inputs": ["x"]})
check(e is not None and e[0] == 422, f"缺 model -> 422, got {e and e[0]}")

print("=== 8) /v1/embed_audio：纯音频 + 可区分性 + L2 ===")
r8, err = post("/v1/embed_audio", {"model": M, "audios": [wav_url(440), wav_url(1800)]})
check(err is None, f"无错误 {err}")
if r8:
    check(r8["count"] == 2, "count==2")
    check(r8["dimension"] == 512, "dimension==512")
    check(r8["modality"] == "audio", "modality=audio")
    v0, v1 = r8["embeddings"]
    check(abs(math.sqrt(cos(v0, v0)) - 1) < 1e-3, "L2 归一化")
    c = cos(v0, v1)
    check(c < 0.999, f"不同音频向量不同 (cos(440,1800)={c:.4f})")

print("=== 9) 音频自相似 ===")
ra, _ = post("/v1/embed_audio", {"model": M, "audios": [wav_url(440)]})
if r8 and ra:
    check(abs(cos(r8["embeddings"][0], ra["embeddings"][0]) - 1) < 1e-4, "同一音频两次编码 cos≈1")

print("=== 10) 图文音交错（text+image+audio）===")
r10, err = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [
    {"type": "text", "text": "A slide with narration:"},
    {"type": "image", "image": b64(red)},
    {"type": "audio", "audio": wav_url(440)},
    {"type": "text", "text": "End."}]}]})
check(err is None, f"无错误 {err}")
if r10:
    check(r10["dimension"] == 512 and r10["modality"] == "multimodal", "维度/模态正确")

print("=== 11) 纯音频 content（无文本） ===")
r11, err = post("/v1/embed_multimodal", {"model": M, "inputs": [{"content": [{"type": "audio", "audio": wav_url(660)}]}]})
check(err is None, f"无错误 {err}")

print("=== 12) 音频缺失/损坏 -> 400 ===")
_, e = post("/v1/embed_audio", {"model": M, "audios": ["not-a-valid-wav!!"]})
check(e is not None and e[0] == 400, f"非法音频载荷 -> 400, got {e and e[0]}")

print()
if fails == 0:
    print("ALL PASS")
else:
    print(f"{fails} FAILED")
    raise SystemExit(1)
