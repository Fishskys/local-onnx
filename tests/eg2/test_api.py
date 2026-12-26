import base64, io, json, urllib.request
from PIL import Image, ImageDraw

B = "http://127.0.0.1:8091"

def b64_img(im):
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def post(path, payload):
    req = urllib.request.Request(B+path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))

def make(color, what):
    im = Image.new("RGB", (448, 448), (255,255,255)); d=ImageDraw.Draw(im)
    if what=="circle": d.ellipse([90,90,358,358], fill=color)
    else: d.rectangle([50,50,398,398], fill=color)
    return im

red = make((210,30,30),"circle")
green = make((30,170,30),"rect")

r = post("/v1/embed_image", {"images":[b64_img(red), b64_img(green)], "model":"embeddinggemma-2"})
print("embed_image -> model", r["model"], "dim", r["dimension"], "count", r["count"], "modality", r["modality"])
vw_red, vw_green = r["embeddings"]

texts = ["一个红色的圆形","a red circle","一个绿色的方块","股票市场今日下跌","a cat"]
tr = post("/v1/embeddings", {"input":texts, "model":"embeddinggemma-2"})
tvecs = [item["embedding"] for item in tr['data']]

def cos(a,b): return sum(x*y for x,y in zip(a,b))
print("\n[红圆图] vs 文本:")
for t,v in zip(texts,tvecs): print(f"   {cos(vw_red,v):.4f}  {t}")
print("\n[绿方图] vs 文本:")
for t,v in zip(texts,tvecs): print(f"   {cos(vw_green,v):.4f}  {t}")
print("\n红圆图 vs 绿方图 =", round(cos(vw_red,vw_green),4))
