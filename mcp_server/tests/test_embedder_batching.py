import asyncio
from types import SimpleNamespace

import pytest
from graphiti_core.embedder.openai import OpenAIEmbedderConfig

from services.factories import ChunkedOpenAIEmbedder


class FakeEmbeddingsAPI:
    def __init__(self):
        self.calls = []

    async def create(self, *, input, model):
        self.calls.append(list(input))
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[float(len(self.calls)), float(index)])
                for index, _ in enumerate(input)
            ]
        )


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddingsAPI()


@pytest.mark.parametrize(
    ('input_size', 'expected_batch_sizes'),
    [
        (31, [31]),
        (32, [32]),
        (33, [32, 1]),
        (63, [32, 31]),
        (64, [32, 32]),
    ],
)
def test_openai_embedder_batch_size_boundaries(input_size, expected_batch_sizes):
    client = FakeOpenAIClient()
    embedder = ChunkedOpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key='test-key',
            embedding_model='test-model',
            embedding_dim=2,
        ),
        client=client,
        batch_size=32,
    )
    texts = [f'text-{i}' for i in range(input_size)]

    result = asyncio.run(embedder.create_batch(texts))

    assert [len(batch) for batch in client.embeddings.calls] == expected_batch_sizes
    assert [item for batch in client.embeddings.calls for item in batch] == texts
    assert len(result) == input_size


def test_openai_embedder_splits_batches_and_preserves_order():
    client = FakeOpenAIClient()
    embedder = ChunkedOpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key='test-key',
            embedding_model='test-model',
            embedding_dim=2,
        ),
        client=client,
        batch_size=32,
    )

    result = asyncio.run(embedder.create_batch([f'text-{i}' for i in range(65)]))

    assert [len(batch) for batch in client.embeddings.calls] == [32, 32, 1]
    assert [item for batch in client.embeddings.calls for item in batch] == [
        f'text-{i}' for i in range(65)
    ]
    assert len(result) == 65
    assert result[0] == [1.0, 0.0]
    assert result[32] == [2.0, 0.0]
    assert result[64] == [3.0, 0.0]


def test_openai_embedder_empty_batch_makes_no_api_call():
    client = FakeOpenAIClient()
    embedder = ChunkedOpenAIEmbedder(
        config=OpenAIEmbedderConfig(api_key='test-key', embedding_dim=2),
        client=client,
        batch_size=32,
    )

    assert asyncio.run(embedder.create_batch([])) == []
    assert client.embeddings.calls == []
