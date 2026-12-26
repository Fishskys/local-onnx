from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from backends.embedding import EmbeddingBackend
from backends.rerank import RerankBackend
from catalog import Catalog, load_specs


def test_server_owns_batch_defaults(tmp_path):
    path = tmp_path / 'models.yaml'
    path.write_text('''models:
  - {id: e, type: embedding, backend: onnx, model_file: e.onnx, dimension: 2}
  - {id: r, type: rerank, backend: onnx, model_file: r.onnx}
  - {id: custom, type: rerank, backend: onnx, model_file: r.onnx, max_batch_tokens: 256}
  - {id: eg, type: embedding, backend: onnx, model_file: eg.onnx, dimension: 2,
     adapter: eg2, dir: /models/eg, pooling: mean}
''', encoding='utf8')
    embed, rank, custom, eg = load_specs(path, threads=1)
    for spec in (embed, rank):
        assert (spec['batch_size'], spec['max_batch_tokens']) == (8, 1024)
    assert custom['max_batch_tokens'] == 256
    assert 'max_batch_tokens' not in eg
    assert eg['max_tokens_per_forward'] == 8192


@pytest.mark.parametrize(
    "invalid",
    [
        {"backend": "fastembed"},
        {"backend": "cross_encoder"},
        {"backend": "eg2"},
        {"eg2": {"dir": "/models/x"}},
        {"prefix": "generic"},
        {"adapter": "unknown"},
        {"pooling": "bad"},
        {"l2_normalize": False},
        {"normalize_before_truncation": False},
        {"batch_size": 0},
        {"max_batch_tokens": 0},
        {"dimension": 0},
        {"type": "rerank"},
    ],
)
def test_catalog_rejects_invalid_spec(invalid):
    with pytest.raises(ValidationError):
        Catalog(
            models=[
                {
                    "id": "x",
                    "type": "embedding",
                    "backend": "onnx",
                    "dimension": 2,
                    "model_file": "x.onnx",
                    **invalid,
                }
            ]
        )


@pytest.fixture
def backend(request):
    cls = getattr(request, "param", EmbeddingBackend)
    b = cls.__new__(cls)
    b.spec = {
        "dimension": 2,
        "doc_prefix": "{title}: ",
        "pooling": "cls",
    }
    b.batch = 2
    b.max_total_tokens = 32768
    b.inputs = {"input_ids", "attention_mask", "token_type_ids"}
    b.output = "output"
    b.session = Mock()
    b.tokenizer = Mock()
    class Encoding(SimpleNamespace):
        def __len__(self):
            return len(self.ids)

    b._padding = {'pad_to_multiple_of': None}
    b.tokenizer.encode_batch.side_effect = lambda items: [
        Encoding(ids=[1, 2, 0], attention_mask=[1, 1, 0], type_ids=[0, 1, 0])
        for _ in items
    ]
    return b


def test_cls_before_truncation(backend):
    backend.session.run.return_value = [
        np.array([[[3, 4, 12], [3, 0, 0], [10, 10, 10]]])
    ]
    np.testing.assert_allclose(
        backend.embed(["x"], "document", "title")[0], [[3, 4]]
    )
    backend.tokenizer.encode_batch.assert_called_once_with(["title: x"])
    assert not backend.session.run.call_args.args[1]["token_type_ids"].any()
    backend.spec.update(doc_prefix="")
    np.testing.assert_allclose(backend.embed(["x"], "document", "ignored")[0], [[3, 4]])
    backend.tokenizer.encode_batch.assert_called_with(["x"])


def test_mean_ignores_padding(backend):
    backend.spec["pooling"] = "mean"
    backend.session.run.return_value = [
        np.array([[[3, 0], [0, 4], [99, 0]]], dtype=np.float32)
    ]
    np.testing.assert_allclose(backend.embed(["x"])[0], [[1.5, 2]])


@pytest.mark.parametrize("backend", [RerankBackend], indirect=True)
def test_raw_scores_preserve_pairs_across_batches(backend):
    backend.session.run.side_effect = [[np.array([[-3], [1]])], [np.array([[4]])]]
    assert backend.rerank("q", ["a", "b", "c"]) == [-3, 1, 4]
    backend.tokenizer.encode_batch.assert_called_once_with([('q', doc) for doc in 'abc'])
    np.testing.assert_array_equal(
        backend.session.run.call_args.args[1]["token_type_ids"], [[0, 1, 0]]
    )


@pytest.mark.parametrize('backend', [EmbeddingBackend, RerankBackend], indirect=True)
def test_token_budget(backend):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({'a': 1, 'b': 2, 'c': 3}))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_padding(pad_to_multiple_of=2)
    backend._padding = tok.padding
    tok.no_padding()
    backend.tokenizer.encode_batch.side_effect = tok.encode_batch
    backend.spec.update(max_batch_tokens=8, pooling='mean', doc_prefix='')
    backend.batch = 3
    inputs = ['b', 'a ' * 9, 'c c', 'b b b']
    shapes = []

    def run(outputs, feed):
        ids = feed['input_ids']
        shapes.append(ids.shape)
        if backend.ranker:
            return [ids[:, 1]]
        return [ids[:, :, None].astype(np.float32)]

    backend.session.run.side_effect = run
    if backend.ranker:
        assert backend.rerank('a', inputs) == [2, 1, 3, 2]
    else:
        rows, tokens = backend.embed(inputs)
        np.testing.assert_array_equal(rows[:, 0], [2, 1, 3, 2])
        assert tokens == 15
    assert shapes == [(1, 10), (2, 4), (1, 2)]
    backend.tokenizer.encode_batch.assert_called_once()


@pytest.mark.parametrize('backend', [EmbeddingBackend, RerankBackend], indirect=True)
@pytest.mark.parametrize('budget', [None, 8])
def test_request_budget_before_first_forward(backend, budget):
    from shared import TokenLimitExceeded
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({'a': 1}))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(4)
    tok.enable_padding(pad_to_multiple_of=4)
    backend._padding = tok.padding
    tok.no_padding()
    backend.tokenizer = tok
    backend.spec.update(max_batch_tokens=budget, doc_prefix='a ')
    backend.session.run.side_effect = lambda _, feed: [feed['input_ids'][:, :1]]
    texts = ['a', 'a a', 'a ' * 10]
    def call():
        return backend.rerank('a', texts) if backend.ranker else backend.embed(texts, 'document')
    backend.max_total_tokens = 8
    with pytest.raises(TokenLimitExceeded):
        call()
    backend.session.run.assert_not_called()
    backend.max_total_tokens = 9
    call()
    assert backend.session.run.call_count == 2
