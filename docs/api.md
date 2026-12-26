# HTTP 接口

所有嵌入端点在确定最终维度后逐向量做 L2 归一化，输出长度约为 1。`float` 和 `base64` 使用相同的 float32 数值。若任一向量为零或含非有限值，整批返回 500。重排序分数不做归一化。

业务请求及响应使用 JSON。根路径、健康检查和文档公开。设置密钥后，其他路由使用 `Authorization: Bearer <key>`，豁免网段除外。所有推理请求必须指定清单内的 `model`。

`/v1/models`、模型详情和 `/info` 中的 `backend` 统一为 `onnx`。按 `type` 区分 `embedding` 和 `rerank`，按 `adapter` 识别特殊实现（普通模型为 `null`，多模态模型为 `eg2`）。

| 路由 | 输入与输出 |
|---|---|
| `GET /` | 服务名、模型列表入口和主要端点 |
| `GET /docs`、`GET /redoc`、`GET /openapi.json` | 交互文档、参考文档和接口定义 |
| `GET /health` | 存活、已加载模型、运行中请求数 `active`、空闲秒数、队列计数；不触发加载 |
| `GET /info` | 模型参数、前缀、实际 TTL、驻留上限和队列配置 |
| `GET /v1/models`、`GET /v1/models/{id}` | 列表返回 `{"object":"list","data":[...]}`；详情返回单个模型，ID 可含斜杠。每项含 `id`、`object: model`、`owned_by`、`created`（清单修改时间，Unix 秒）和本地模型参数 |
| `POST /v1/embeddings` | `input` 为非空字符串或非空字符串数组，不接受预分词 ID。返回 `object: list`、`model`、`data`、`usage` |
| `POST /v1/embed_image`、`POST /v1/embed_audio` | `images` 或 `audios` 数组，支持 Base64、数据 URL 或服务端绝对路径；音频限 PCM WAV |
| `POST /v1/embed_multimodal` | 交错的 `inputs`，每项产生一个向量，见[多模态接口](embed_multimodal.md) |
| `POST /v1/rerank` | `query`、`documents` 和可选 `top_n`，返回按 `score` 降序的 `results`（每项为 `index` 和 `score`）与 `took_ms` |
| `POST /admin/unload` | 指定 `model` 或 `{"all":true}`；返回 `unloaded`、`resident`。任一目标正在使用则整次拒绝 |

`input_type` 仅接受 `query` 和 `document`，分别应用 `query_prefix` 和 `doc_prefix`；省略时不加前缀。`{title}` 缺省替换为 `none`。请求包含未声明字段时返回 422。

## 请求限额

`/info` 返回 `max_inputs_per_request`（默认 256，适用于向量接口）和 `max_total_tokens_per_request`（默认 32768，含精排）。普通文本向量和精排可在一次请求内分多批执行；例如每批最多 8 条时，256 条短文本至少分 32 批，结果按原输入顺序返回。

按单条截断后的实际序列累计，包括前缀、特殊 token 和媒体占位 token，不含批内补齐。精排每个候选都重复计入 query。多模态请求可在处理后续条目时才发现超限。任一上限被超过时整次返回 422，不返回部分结果；请拆小请求后重试。

文本接口按输入顺序返回 `data`，每项包含 `object: embedding`、从 0 开始的 `index` 和 `embedding`。`encoding_format` 默认为 `float`，也支持 `base64`（小端 float32）。`dimensions` 可指定不超过模型输出的正整数，缩短向量时截取前 N 维并重新做 L2 归一化；仅建议对支持维度截断的模型使用。`user` 可选，不参与推理。`usage.prompt_tokens` 和 `usage.total_tokens` 统计截断后的输入 token，含服务端前缀和特殊 token，不含批次填充。

请求参数无效返回 400 或 422，鉴权失败 401，未知模型 404，忙碌模型卸载冲突 409。队列或驻留容量不足返回 503；等待超时返回 504。超时会取消未开始的任务，已运行的计算仍会完成并持有模型。遵循 `Retry-After` 退避，固定驻留占满时应先释放位置。
