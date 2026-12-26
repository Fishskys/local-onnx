# `/v1/embed_multimodal` 图文音交错嵌入接口规范

本端点将每篇文档整体编码为一个向量，支持单一模态，也支持按顺序交错的文本、图片和音频。纯文本文档可以直接传字符串。

- 目标模型：`embeddinggemma-2`（单塔交错架构——文本与图像特征经同一主干融合）
- 相关实现：路由与请求模型见 `server.py`，后端编码见 `backends/adapters/eg2.py::embed_multimodal`，前缀契约见 `shared.py`

## 1. 语义与定位

- 每个 `inputs[i]` 是一篇文档，`content` 是 `text`、`image`、`audio` 的有序序列。
- 使用相同模型和输出配置时，可与文本、图片和音频接口的向量计算余弦相似度。清单中的 EG2 默认输出 512 维。
- 仅当文档中出现 `image` part 时，才加载视觉编码器；全为文本的文档不触发视觉编码器（见 §5）。

## 2. 请求

```
POST /v1/embed_multimodal
Authorization: Bearer <key>
Content-Type: application/json
```

```json
{
  "model": "embeddinggemma-2",
  "input_type": "document",
  "title": "Attention Is All You Need",
  "inputs": [
    { "content": [
        { "type": "text",  "text": "Figure 1 shows the encoder-decoder stack." },
        { "type": "image", "image": "data:image/png;base64,iVBORw0KG..." },
        { "type": "text",  "text": "The caption continues below." }
    ]},
    "一篇纯文本文档（便捷写法，等价于单个 text part）",
    { "content": [ { "type": "image", "image": "/abs/path/chart.png" } ] }
  ]
}
```

### 字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `model` | string | 是 | 模型 id；不存在 404，类型不符 400 |
| `inputs` | array | 是 | 每项为一篇文档：`{"content":[...]}` 对象，或裸字符串（等价单个 text part） |
| `input_type` | string | 否 | `query` 或 `document`；缺省不加前缀 |
| `title` | string | 否 | 填充 `doc_prefix` 里的 `{title}` 占位（EG2 文档侧建议带标题） |

### part 类型

| type | 字段 | 取值 |
|---|---|---|
| `text` | `text` | 文本字符串 |
| `image` | `image` | `data:` URL、纯 base64、或**服务器本地绝对路径**（复用 `_decode_image`，**不接受远程 URL**，避免 SSRF） |
| `audio` | `audio` | **WAV（16-bit PCM 或 8/32-bit）** 的 `data:` URL、纯 base64、或**服务器本地绝对路径**；服务端解码为 16kHz 单声道 float32 波形（非 WAV 如 mp3/m4a 会返回 400，需先转 WAV） |

一篇文档内可含任意数量的 text / image / audio part，图片与音频按出现顺序依次注入对应旁路张量。

### 前缀套用

服务按 `input_type` 和 `title` 生成前缀，并将它作为首个 `text` 段。前缀为空时不添加内容。

## 3. 响应

```json
{
  "embeddings": [[0.0042, -0.0176, "..."], [-0.0085, "..."], [0.0123, "..."]],
  "model": "embeddinggemma-2",
  "dimension": 512,
  "count": 3,
  "input_type": "document",
  "modality": "multimodal",
  "truncated": false,
  "latency_ms": 128.4
}
```

- `count` = `len(inputs)`；`dimension` = 实际输出维度（EG2 经 MRL 截断，默认 512）。
- `truncated`：任一文档超过 `max_seq_tokens` 时为 `true`。保留开头的 token 和末尾 EOS，按剩余占位符数量裁剪图片和音频特征，可能只保留部分特征。

## 4. 校验与错误码（与其它端点一致）

| 情况 | 状态码 |
|---|---|
| `model` 缺失 | 422 |
| `model` 为空字符串 | 400 |
| 鉴权失败 | 401 |
| 模型不存在 | 404 |
| `len(inputs) > MAX_INPUTS_PER_REQUEST` | 422 |
| 累计有效 token 超过 `MAX_TOTAL_TOKENS_PER_REQUEST` | 422 |
| 某文档 `content` 为空（无任何 part） | 422 |
| part 的 `type` 既非 text、image 也非 audio | 422 |
| 含 image part 但模型无 image 模态 | 400 |
| 含 audio part 但模型无 audio 模态 | 400 |
| 图片解码失败 | 400 |
| 音频解码失败（非 WAV/损坏） | 400 |
| 推理异常 | 500 |
| 队列或驻留容量不足 | 503 |
| 等待超时 | 504 |

## 5. 实现要点（`backends/adapters/eg2.py::embed_multimodal`）

1. **条件加载**：先扫描全部文档；有任一 `image` part 才 `self._ensure_vision()`，有任一 `audio` part 才 `self._ensure_audio()`；纯文本文档不碰任何旁路编码器（视觉/音频塔均懒加载）。
2. **逐 part 组装**：
   - `text` → `tok.encode(text, add_special_tokens=False).ids`
   - `image` → 视觉编码器产出 `feats[n_i, 512]`，序列追加 `{boi}` + `n_i` 个 `IMAGE_TOKEN_ID(258880)` + `{eoi}`（即 `<|image>` … `<image|>`）
   - `audio` → 波形经 `Gemma4AudioFeatureExtractor`（128 mel）→ 音频编码器产出 `feats[n_a, 512]`，序列追加 `{boa}` + `n_a` 个 `AUDIO_TOKEN_ID(258881)` + `{eoa}`（即 `<|audio>` … `<audio|>`）
3. **文本流** = `[BOS] + Σ(parts tokens) + [EOS]`；`image_features` / `audio_features` 分别为各图 / 各音频 `feats` 按序拼接，行数必须等于序列内 `<|image|>` / `<|audio|>` 标记数（严格对齐）。
4. **前向**：一次 `model_q4` 前向（未被用到的模态喂 `(0,512)` 空张量）→ `last_hidden_state`。
5. **池化**：复用 `_finalize`（去 BOS/EOS 均值 + MRL 截断 `out_dim` + L2）。
6. **并发**：与其他端点共享有界队列，最大并发由 `INFERENCE_WORKERS` 控制。

## 6. 编码示例

以 `embeddinggemma-2`（q4）在容器内实测：

- 单图 `feats` 形状 `(256, 512)`；"文本+图+文本"输入序列 `input_ids` 长 273、`<|image|>` 标记 256 个、`image_features` 行数 256——**严格对齐，无 shape 错误**。
- 多图交错（两图）：`<|image|>` 512 个、特征 512 行，对齐通过。
- **音频**：2s 正弦音经 `Gemma4AudioFeatureExtractor` → `(1,199,128)` mel → 音频编码器 → `audio_features (199,512)`；`{boa}{AUD×199}{eoa}` 对齐通过。纯音频 `/v1/embed_audio` 出 512 维 L2 归一向量；440Hz 与 1800Hz 余弦≈0.93（可区分），同音频两次编码余弦=1。
- 输出均 L2 归一化（norm≈1）；相同文本 + 不同图片 → 余弦约 0.81（可区分）；纯文本与"图文混排"向量差异明显（合理）。
- 纯文本路径下视觉/音频编码器 `session` 均保持未加载（`None`）；仅出现对应模态时按需加载（懒加载实测：纯文本请求不加载任何旁路塔，出现对应模态的首个请求才加载对应编码器）。

## 7. 与其它端点的关系

| 需求 | 端点 |
|---|---|
| 纯文本 | `/v1/embeddings` |
| 纯图（文查图 / 图查图） | `/v1/embed_image` |
| 纯音频 | `/v1/embed_audio` |
| 图文音混排文档 → 单向量 | `/v1/embed_multimodal`（本端点） |

使用同一模型和一致的输出配置时，可跨模态比较向量。角色前缀适用于文本和交错内容接口。
