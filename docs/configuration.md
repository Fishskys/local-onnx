# 配置和性能调优

从 [环境模板](../.env.example) 创建 `.env`。Compose 读取 `MODEL_CATALOG`（默认 `./models.yaml`），只读挂载为 `/srv/models.yaml`，传给进程的变量是 `MODELS_CONFIG`。运行参数或挂载变更后执行 `docker compose up -d --force-recreate`。

## 模型

[模型清单](../models.yaml) 中每项必须声明唯一的 `id`、`backend: onnx`、`type`（`embedding` 或 `rerank`）和 `model_file`。特殊向量模型另设 `adapter`。向量模型必须声明正整数 `dimension`。清单为空、重复 ID、未知字段或类型错误会阻止启动，详见[配置定义](../catalog.py)。切换权重、输出维度、归一化或文档前缀后，应重新编码已有文档。

普通文本向量和重排序模型默认由服务端动态组批。每次前向最多 `batch_size` 条（默认 8），填充后的 Token 预算 `max_batch_tokens` 默认为 1024。两项均可在服务端按模型覆盖，无需客户端指定。HTTP 输入上限 `MAX_INPUTS_PER_REQUEST` 与模型单条上下文长度独立设置。

服务端对每个请求只分词一次，按截断后长度降序组批，按原输入次序回填向量或分数。预算按各批填充后的最长序列长度乘以条数计算；单条超过预算时独立推理，不额外截断。对填充敏感的模型可显式设 `max_batch_tokens: null`，按输入顺序固定分批。EG2 仅对短文本使用 `batch_size`，长文本按累计 token 预算分批，见 [EG2 分批策略](../evals/BATCH_OPT.md)。

`EMBEDDING_MODELS_DIR` 映射到容器的 `/models`（`MODEL_CACHE_DIR`）。使用临时 SSD 时保留持久副本，清空缓存后先恢复权重再提供离线服务。

`adapter: eg2` 要求本地 `dir`，`model_file`、`vision_model`、`audio_model` 分别指向主干、视觉和音频权重，文件与配套 `_data` 文件放在一起。`enable_vision` 和 `enable_audio` 默认为 `true`，仅在收到对应输入后加载。文本池化排除首尾特殊 token，截断后做 L2 归一化。

新增文本模型时，在 `models:` 下追加条目，然后重建容器（无需重新构建镜像）。例如，以下配置从本地目录加载：

```yaml
  - id: local-encoder
    type: embedding
    backend: onnx
    dir: /models/local-encoder
    model_file: model.onnx
    dimension: 512
    pooling: cls
```

- 目录下放置 `tokenizer.json`、`tokenizer_config.json`、权重和配套配置文件。`model_file` 相对该目录解析。未设 `dir` 时先查本地快照，再从 `HF_ENDPOINT` 下载 `repo_id` 指定的仓库，默认仓库名与 `id` 相同。
- 文本模型接受 int64 的 `input_ids` 和可选的 `attention_mask`、`token_type_ids`。`max_seq_tokens` 可进一步缩短分词器的上下文上限。向量取第一个输出：二维直接使用，三维取首个 token（`cls`）或排除填充后求均值（`mean`）。所有嵌入模型统一在清单 `dimension` 与请求 `dimensions` 截断后做一次 L2 归一化，不提供关闭选项。
- 重排序使用 `type: rerank`，不填写维度。查询与文档成对分词，使用第一个输出的原始分数，二维输出取第一列，不做 sigmoid。需要其他输入、池化或评分规则的模型需单独适配。

## 资源预算

| 配置 | 默认 | 作用 |
|---|---:|---|
| `MEMORY_LIMIT` | 3g | Compose 内存及内存加交换总上限，不代表模型一定能装入 |
| `MAX_RESIDENT_MODELS` | 3 | 同时驻留的模型数量上限 |
| `IDLE_TTL_SECONDS` | 86400（24 小时） | 从最后一次推理结束开始计时；全局 0 关闭空闲回收，但仍允许 LRU |
| `IDLE_CHECK_INTERVAL_SECONDS` | 15 | 空闲检查周期 |
| `INFERENCE_WORKERS` / `ORT_THREADS` | 2 / 2 | 同时执行的请求数 / 单会话线程配置 |
| `INFERENCE_QUEUE_DEPTH` | 128 | 允许等待的任务数，不含执行中任务 |
| `INFERENCE_TIMEOUT_SECONDS` | 120 | 等待时限，覆盖排队、模型加载和推理；0 不限 |
| `MAX_INPUTS_PER_REQUEST` | 256 | 单次向量请求输入条数上限，不限制单条字节数或精排候选数 |
| `MAX_TOTAL_TOKENS_PER_REQUEST` | 32768 | 所有推理接口按请求累计，跨批不重置，超出返回 422。见[计数规则](api.md#请求限额) |

单模型 `idle_ttl_seconds` 优先于全局值。显式设为 0 时模型首次加载后固定驻留，只有手动卸载或进程退出才释放。空闲回收和容量淘汰都跳过使用中的模型；如果所有位置都忙或固定，加载新模型返回 503。

内存紧张时从单工作线程、小批量开始，避免固定常驻。频繁切换两个模型时至少保留两个位置，避免反复冷加载。先对比相同输入的冷启动、热态延迟、吞吐和进程峰值内存，再增加并发。监控 `/health` 的 `queue.waiting`、`queue.timed_out` 和 `loaded_models`；不要通过无限增加队列掩盖计算瓶颈。

## 访问控制

默认 `BIND_IP=127.0.0.1`、`PORT=8091`，`API_KEY` 为空。仅在可信环境使用无鉴权模式。对外发布前设置随机密钥并限制网络访问。`LOCAL_EXEMPT_NETS` 默认空，按连接来源 IP 或 CIDR 豁免，代理环境不要豁免共享网关。媒体输入支持服务端文件路径，只应向可信调用方开放。
