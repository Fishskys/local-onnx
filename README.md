# local-onnx

本项目代码采用 [MIT 许可证](LICENSE)。模型权重不随仓库分发，使用时请遵循各模型的许可证。

## 项目简介

面向本地的 CPU 优先的推理服务，主要是向量模型和重排序模型。

通过 HTTP 将查询和文档编码为向量，用于语义检索；也可以直接提交查询和候选文本，按相关性重新排序。单机即可运行，无需 GPU、数据库或外部任务队列。

## 亮点

- **动态组批**：普通文本向量和重排序模型默认按长度和 Token 预算自动分批，结果按原输入顺序返回，客户端无需预先排序或分词。
- **按需加载**：首次调用才加载权重。默认最多驻留 3 个模型，空闲 24 小时后自动卸载。达到上限时，优先释放最久未使用且可卸载的模型。
- **区分查询和文档**：根据 `input_type` 和模型配置自动添加不同前缀，调用方只需提交原文。
- **共享模型**：单进程默认同时执行 2 个推理请求，另可排队 128 个。队列满时返回 HTTP 503 和 `Retry-After`。
- **多模态向量**：支持相应模型将文本、图片、WAV 音频或混合内容编码为向量，详见[多模态输入](docs/embed_multimodal.md)。

## 快速使用

### 启动服务

需要 Docker 和 Compose。首次运行在仓库根目录执行：

```sh
cp -n .env.example .env
docker compose up -d --build
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/v1/models
```

默认仅发布到本机回环地址。模型目录列出已配置的模型，不保证权重已下载。文本向量与重排序共用 ONNX Runtime，按需下载权重，也可指定[离线模型目录](docs/configuration.md#模型)。多模态模型需单独准备权重。

### 生成向量

每次请求指定[模型清单](models.yaml)中的 `model`。编码查询时使用 `query`，编码文档时使用同一模型并将 `input_type` 改为 `document`。`input` 接受字符串或字符串数组，向量按输入顺序返回在 `data[].embedding`。

```sh
curl -fsS http://127.0.0.1:8091/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-small-zh-v1.5","input_type":"query","input":["如何减少内存占用？"]}'
```

也可以使用 OpenAI Python SDK，服务端未开启鉴权时使用占位密钥：

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8091/v1", api_key=os.getenv("API_KEY") or "local")
result = client.embeddings.create(
    model="BAAI/bge-small-zh-v1.5",
    input="如何减少内存占用？",
    extra_body={"input_type": "query"},
)
vector = result.data[0].embedding
```

### 重排序

```sh
curl -fsS http://127.0.0.1:8091/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"hindsight-ai/hs-rerank-1","query":"释放内存","documents":["卸载空闲模型","调整输出格式"],"top_n":1}'
```

`results` 按分数降序排列，`index` 是候选文本在原列表中的位置，从 0 开始。示例中 `top_n: 1` 只返回最相关的一条。

停止服务使用 `docker compose down`，挂载的权重目录保留。更多选项见 [HTTP 接口](docs/api.md)和[配置与性能调优](docs/configuration.md)。

## 技术栈

| 用途 | 技术 |
|---|---|
| HTTP 服务 | Python 3.12、FastAPI、Uvicorn、Pydantic |
| CPU 推理与数值计算 | ONNX Runtime、NumPy |
| 分词与权重下载 | Tokenizers、Hugging Face Hub |
| 多模态预处理 | Transformers、Pillow |
| 配置与部署 | YAML、环境变量、Docker Compose |

### 开发验证

[模型评测](evals/README.md) · [批处理实验](evals/BATCH_OPT.md)

使用 Python 3.12 和 uv。容器与本地共用 `uv.lock`，默认只运行离线单测：

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked python -m pytest
```

`tests/catalog_test.py`、`tests/rerank_test.py` 与 `tests/eg2/` 是独立的 HTTP 冒烟脚本，仅在已准备对应权重的隔离实例上运行。

### 版本管理

以 `pyproject.toml` 的 `project.version` 为准，使用 `主版本.次版本.修订号`。更新版本时同步修改 Compose 镜像标签和[变更记录](CHANGELOG.md)，运行 `uv lock`。服务通过 OpenAPI、`/health` 和 `/info` 返回版本。CI 校验镜像版本和 `vX.Y.Z` 标签，并构建、启动容器做无权重检查，不自动发布。
