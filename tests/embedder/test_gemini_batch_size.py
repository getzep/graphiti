"""Validate batching before a Gemini client or request is created."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graphiti_core.embedder.gemini import (
    DEFAULT_BATCH_SIZE,
    GeminiEmbedder,
    GeminiEmbedderConfig,
)


@pytest.mark.parametrize('batch_size', [0, -1, -100])
@pytest.mark.parametrize('injected_client', [False, True])
def test_reject_nonpositive_batch_size(batch_size: int, injected_client: bool) -> None:
    client = MagicMock() if injected_client else None
    with patch('graphiti_core.embedder.gemini.genai.Client') as client_factory:
        with pytest.raises(ValueError, match='batch_size must be greater than zero'):
            GeminiEmbedder(batch_size=batch_size, client=client)
        client_factory.assert_not_called()


@pytest.mark.parametrize('batch_size', [1, 2, 100])
def test_keep_positive_batch_size(batch_size: int) -> None:
    embedder = GeminiEmbedder(client=MagicMock(), batch_size=batch_size)
    assert embedder.batch_size == batch_size


@pytest.mark.parametrize(
    ('model', 'expected'),
    [('gemini-embedding-001', 1), ('custom-model', DEFAULT_BATCH_SIZE)],
)
def test_keep_model_default_batch_size(model: str, expected: int) -> None:
    embedder = GeminiEmbedder(
        config=GeminiEmbedderConfig(embedding_model=model), client=MagicMock()
    )
    assert embedder.batch_size == expected


@pytest.mark.parametrize('batch_size', [1, 2, 100])
async def test_valid_batches_preserve_input_order(batch_size: int) -> None:
    inputs = ['first', 'second', 'third']
    vectors = {text: [float(index), 1.0] for index, text in enumerate(inputs)}

    async def embed_content(**kwargs):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=vectors[text]) for text in kwargs['contents']]
        )

    client = MagicMock()
    client.aio.models.embed_content = AsyncMock(side_effect=embed_content)
    embedder = GeminiEmbedder(client=client, batch_size=batch_size)
    assert await embedder.create_batch(inputs) == list(vectors.values())
    assert (
        client.aio.models.embed_content.await_count == (len(inputs) + batch_size - 1) // batch_size
    )
