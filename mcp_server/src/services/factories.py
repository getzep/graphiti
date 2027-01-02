"""Factory classes for creating LLM, Embedder, and Database clients."""

import re
from typing import TYPE_CHECKING

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.llm_client import LLMClient, OpenAIClient
from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS
from graphiti_core.llm_client.config import LLMConfig as GraphitiLLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

from config.schema import DatabaseConfig, EmbedderConfig, LLMConfig, RerankerConfig

if TYPE_CHECKING:
    from openai import AsyncOpenAI


# Try to import FalkorDriver if available
try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: F401

    HAS_FALKOR = True
except ImportError:
    HAS_FALKOR = False

# Try to import additional providers if available
try:
    from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient

    HAS_AZURE_EMBEDDER = True
except ImportError:
    HAS_AZURE_EMBEDDER = False

try:
    from graphiti_core.embedder.gemini import GeminiEmbedder

    HAS_GEMINI_EMBEDDER = True
except ImportError:
    HAS_GEMINI_EMBEDDER = False

try:
    from graphiti_core.embedder.voyage import VoyageAIEmbedder

    HAS_VOYAGE_EMBEDDER = True
except ImportError:
    HAS_VOYAGE_EMBEDDER = False

try:
    from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient

    HAS_AZURE_LLM = True
except ImportError:
    HAS_AZURE_LLM = False

try:
    from graphiti_core.llm_client.anthropic_client import AnthropicClient

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    from graphiti_core.llm_client.gemini_client import GeminiClient

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


def _validate_api_key(provider_name: str, api_key: str | None, logger) -> str:
    """Validate API key is present.

    Args:
        provider_name: Name of the provider (e.g., 'OpenAI', 'Anthropic')
        api_key: The API key to validate
        logger: Logger instance for output

    Returns:
        The validated API key

    Raises:
        ValueError: If API key is None or empty
    """
    if not api_key:
        raise ValueError(
            f'{provider_name} API key is not configured. Please set the appropriate environment variable.'
        )

    logger.info(f'Creating {provider_name} client')

    return api_key


def _azure_v1_client(api_url: str, api_key: str | None) -> tuple['AsyncOpenAI', str]:
    from openai import AsyncOpenAI

    base_url = api_url
    if not base_url.endswith('/'):
        base_url += '/'
    if not base_url.endswith('openai/v1/'):
        base_url += 'openai/v1/'

    return AsyncOpenAI(base_url=base_url, api_key=api_key), base_url


def is_non_openai_provider(base_url: str | None) -> bool:
    """
    Detect if the base_url points to a non-OpenAI provider.

    Returns True if base_url is set and doesn't point to OpenAI's official API.
    This includes Ollama, LM Studio, vLLM, and other OpenAI-compatible providers.
    """
    if not base_url:
        return False

    # OpenAI's official endpoints
    openai_domains = ['api.openai.com', 'openai.azure.com']

    # Check if base_url contains any official OpenAI domain
    return not any(domain in base_url for domain in openai_domains)


def reasoning_effort_for_model(model: str) -> str | None:
    """Select the reasoning effort for an OpenAI-compatible model.

    GPT-5.1 and later versions use 'none'. Earlier GPT-5 versions and o3 models use 'minimal'.
    """
    if model.startswith('o3'):
        return 'minimal'
    version = re.match(r'gpt-(\d+)(?:\.(\d+))?', model)
    if version is None or int(version.group(1)) < 5:
        return None
    major = int(version.group(1))
    minor = version.group(2)
    if major > 5 or (major == 5 and minor is not None and int(minor) >= 1):
        return 'none'
    return 'minimal'


class LLMClientFactory:
    """Factory for creating LLM clients based on configuration."""

    @staticmethod
    def create(config: LLMConfig) -> LLMClient:
        """Create an LLM client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()
        # Official OpenAI and Gemini use their own defaults when no limit was supplied.
        explicit_limit = config.max_tokens if 'max_tokens' in config.model_fields_set else None

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI', api_key, logger)

                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                # Use the same model for both main and small model slots
                small_model = config.model

                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    small_model=small_model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                    base_url=config.providers.openai.api_url,
                )

                # Detect if we're using a non-OpenAI provider (Ollama, LM Studio, etc)
                use_generic_client = is_non_openai_provider(config.providers.openai.api_url)

                if use_generic_client:
                    # Use OpenAIGenericClient for Ollama and other OpenAI-compatible providers
                    # This uses the standard Chat Completions API instead of Responses API
                    return OpenAIGenericClient(
                        config=llm_config,
                        max_tokens=config.max_tokens,
                        structured_output_mode=config.structured_output_mode,
                    )
                else:
                    # Use OpenAIClient for official OpenAI API (supports Responses API).
                    limit = DEFAULT_MAX_TOKENS if explicit_limit is None else explicit_limit
                    # Reasoning models get a reasoning effort; others must not.
                    effort = reasoning_effort_for_model(config.model)
                    if effort is not None:
                        return OpenAIClient(
                            config=llm_config,
                            max_tokens=limit,
                            reasoning=effort,
                            verbosity='low',
                        )
                    return OpenAIClient(config=llm_config, max_tokens=limit)

            case 'azure_openai':
                if not HAS_AZURE_LLM:
                    raise ValueError(
                        'Azure OpenAI LLM client not available in current graphiti-core version'
                    )
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai

                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')

                # Currently using API key authentication
                api_key = azure_config.api_key
                _validate_api_key('Azure OpenAI', api_key, logger)

                azure_client, base_url = _azure_v1_client(azure_config.api_url, api_key)

                # Then create the LLMConfig
                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    base_url=base_url,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )

                # Apply the same model-tied reasoning effort as the OpenAI branch
                # (e.g. a gpt-5.5 Azure deployment runs with reasoning off).
                effort = reasoning_effort_for_model(config.model)
                return AzureOpenAILLMClient(
                    azure_client=azure_client,
                    config=llm_config,
                    max_tokens=config.max_tokens,
                    reasoning=effort,
                    verbosity='low' if effort is not None else None,
                )

            case 'anthropic':
                if not HAS_ANTHROPIC:
                    raise ValueError(
                        'Anthropic client not available in current graphiti-core version'
                    )
                if not config.providers.anthropic:
                    raise ValueError('Anthropic provider configuration not found')

                api_key = config.providers.anthropic.api_key
                _validate_api_key('Anthropic', api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return AnthropicClient(config=llm_config)

            case 'gemini':
                if not HAS_GEMINI:
                    raise ValueError('Gemini client not available in current graphiti-core version')
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')

                api_key = config.providers.gemini.api_key
                _validate_api_key('Gemini', api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return GeminiClient(config=llm_config, max_tokens=explicit_limit)

            case 'groq':
                if not config.providers.groq:
                    raise ValueError('Groq provider configuration not found')

                api_key = config.providers.groq.api_key
                _validate_api_key('Groq', api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    base_url=config.providers.groq.api_url,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return OpenAIGenericClient(
                    config=llm_config,
                    max_tokens=config.max_tokens,
                    structured_output_mode='json_object',
                )

            case _:
                raise ValueError(f'Unsupported LLM provider: {provider}')


class ChunkedOpenAIEmbedder(OpenAIEmbedder):
    """OpenAI-compatible embedder that caps each API request to a configured size."""

    def __init__(self, *args, batch_size: int = 32, **kwargs):
        if batch_size < 1:
            raise ValueError('Embedding batch_size must be greater than zero')
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(input_data_list), self.batch_size):
            batch = input_data_list[start : start + self.batch_size]
            embeddings.extend(await super().create_batch(batch))
        return embeddings


class EmbedderFactory:
    """Factory for creating Embedder clients based on configuration."""

    @staticmethod
    def create(config: EmbedderConfig) -> EmbedderClient:
        """Create an Embedder client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI Embedder', api_key, logger)

                from graphiti_core.embedder.openai import OpenAIEmbedderConfig

                embedder_config = OpenAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model,
                    base_url=config.providers.openai.api_url,  # Support custom endpoints like Ollama
                    embedding_dim=config.dimensions,  # Support custom embedding dimensions
                )
                return ChunkedOpenAIEmbedder(config=embedder_config, batch_size=config.batch_size)

            case 'azure_openai':
                if not HAS_AZURE_EMBEDDER:
                    raise ValueError(
                        'Azure OpenAI embedder not available in current graphiti-core version'
                    )
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai

                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')

                # Currently using API key authentication
                api_key = azure_config.api_key
                _validate_api_key('Azure OpenAI Embedder', api_key, logger)

                azure_client, _ = _azure_v1_client(azure_config.api_url, api_key)

                return AzureOpenAIEmbedderClient(
                    azure_client=azure_client,
                    model=config.model or 'text-embedding-3-small',
                )

            case 'gemini':
                if not HAS_GEMINI_EMBEDDER:
                    raise ValueError(
                        'Gemini embedder not available in current graphiti-core version'
                    )
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')

                api_key = config.providers.gemini.api_key
                _validate_api_key('Gemini Embedder', api_key, logger)

                from graphiti_core.embedder.gemini import GeminiEmbedderConfig

                gemini_config = GeminiEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'gemini-embedding-001',
                    embedding_dim=config.dimensions or 768,
                )
                return GeminiEmbedder(config=gemini_config)

            case 'voyage':
                if not HAS_VOYAGE_EMBEDDER:
                    raise ValueError(
                        'Voyage embedder not available in current graphiti-core version'
                    )
                if not config.providers.voyage:
                    raise ValueError('Voyage provider configuration not found')

                api_key = config.providers.voyage.api_key
                _validate_api_key('Voyage Embedder', api_key, logger)

                from graphiti_core.embedder.voyage import VoyageAIEmbedderConfig

                voyage_config = VoyageAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'voyage-3',
                    embedding_dim=config.dimensions or 1024,
                )
                return VoyageAIEmbedder(config=voyage_config)

            case _:
                raise ValueError(f'Unsupported Embedder provider: {provider}')


class CrossEncoderFactory:
    """Factory for creating cross-encoder (reranker) clients based on configuration.

    Graphiti defaults the cross_encoder to OpenAIRerankerClient, which needs an OpenAI API key.
    To keep the server usable on non-OpenAI setups, honor an explicit reranker provider when
    configured. Otherwise, pick one from the LLM provider, then the embedder provider, and fall
    back to the local BGE reranker.
    """

    @staticmethod
    def create(
        llm_config: LLMConfig,
        embedder_config: EmbedderConfig,
        reranker_config: RerankerConfig | None = None,
    ) -> CrossEncoderClient:
        """Create a cross-encoder client based on the configured providers."""
        import logging

        logger = logging.getLogger(__name__)

        provider = reranker_config.provider if reranker_config is not None else 'auto'
        model = reranker_config.model if reranker_config is not None else None
        if provider != 'auto':
            if provider == 'bge':
                return CrossEncoderFactory._local_reranker(logger)

            # An unset ${VAR} leaves a provider entry with api_key=None. Try entries that carry a
            # key first (keeping LLM-before-embedder order) so an empty LLM entry cannot hide a
            # configured embedder entry; keyless entries stay a fallback for clients that read
            # the key from the environment.
            sources = sorted(
                (('LLM', llm_config), ('embedder', embedder_config)),
                key=lambda source: not CrossEncoderFactory._has_api_key(source[1], provider),
            )
            for source, config in sources:
                explicit_config = config.model_copy(update={'provider': provider})
                reranker = CrossEncoderFactory._reranker_for_provider(
                    source, explicit_config, logger, model
                )
                if reranker is not None:
                    return reranker

            if provider == 'azure_openai':
                raise ValueError(
                    "Reranker provider 'azure_openai' requires an API key and endpoint "
                    'in the same llm.providers or embedder.providers entry'
                )
            raise ValueError(
                f"Reranker provider '{provider}' is not configured under "
                'llm.providers or embedder.providers'
            )

        # Try the LLM provider first, then the embedder, before falling back to a local model.
        for source, config in (('LLM', llm_config), ('embedder', embedder_config)):
            reranker = CrossEncoderFactory._reranker_for_provider(source, config, logger, model)
            if reranker is not None:
                return reranker

        return CrossEncoderFactory._local_reranker(logger)

    @staticmethod
    def _has_api_key(config: LLMConfig | EmbedderConfig, provider: str) -> bool:
        """Return whether the config's entry for this provider carries an API key."""
        entry = getattr(config.providers, provider, None)
        return bool(getattr(entry, 'api_key', None))

    @staticmethod
    def _local_reranker(logger) -> CrossEncoderClient:
        """Create the local BGE fallback reranker."""
        logger.warning(
            'No provider reranker available, using local BGERerankerClient '
            '(downloads BAAI/bge-reranker-v2-m3, ~2.3 GB, on first run)'
        )
        try:
            from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
        except ImportError as e:
            raise ValueError(
                'No provider reranker is available for this configuration, and the local '
                'BGE fallback requires the optional sentence-transformers dependency. '
                "Install the MCP server's 'providers' extra (uv sync --extra providers), "
                "install graphiti-core's 'sentence-transformers' extra "
                "(pip install 'graphiti-core[sentence-transformers]'), or configure the "
                'LLM or embedder provider as OpenAI or Gemini with a valid API key.'
            ) from e

        return BGERerankerClient()

    @staticmethod
    def _reranker_for_provider(
        source: str,
        config: LLMConfig | EmbedderConfig,
        logger,
        model: str | None = None,
    ) -> CrossEncoderClient | None:
        """Return a reranker for this provider, or None if it has no native one."""
        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    return None
                from graphiti_core.cross_encoder.openai_reranker_client import (
                    OpenAIRerankerClient,
                )

                logger.info(f'Using OpenAIRerankerClient from {source} provider')
                return OpenAIRerankerClient(
                    config=GraphitiLLMConfig(
                        api_key=config.providers.openai.api_key,
                        base_url=config.providers.openai.api_url,
                        model=model,
                    )
                )

            case 'azure_openai':
                azure_config = config.providers.azure_openai
                if azure_config is None:
                    return None
                base_url = (azure_config.api_url or '').strip()
                api_key = (azure_config.api_key or '').strip()
                if not base_url or not api_key:
                    return None
                from openai import AsyncOpenAI

                if not base_url.endswith('/'):
                    base_url += '/'
                if not base_url.endswith('openai/v1/'):
                    base_url += 'openai/v1/'
                from graphiti_core.cross_encoder.openai_reranker_client import (
                    OpenAIRerankerClient,
                )

                logger.info(f'Using OpenAIRerankerClient (Azure) from {source} provider')
                return OpenAIRerankerClient(
                    config=GraphitiLLMConfig(model=model),
                    client=AsyncOpenAI(base_url=base_url, api_key=api_key),
                )

            case 'gemini':
                if not config.providers.gemini:
                    return None
                from graphiti_core.cross_encoder.gemini_reranker_client import (
                    GeminiRerankerClient,
                )

                logger.info(f'Using GeminiRerankerClient from {source} provider')
                return GeminiRerankerClient(
                    config=GraphitiLLMConfig(
                        api_key=config.providers.gemini.api_key,
                        model=model,
                    )
                )

            case _:
                # anthropic, groq, voyage etc. have no native reranker in graphiti-core.
                return None


class DatabaseDriverFactory:
    """Factory for creating Database drivers based on configuration.

    Note: This returns configuration dictionaries that can be passed to Graphiti(),
    not driver instances directly, as the drivers require complex initialization.
    """

    @staticmethod
    def create_config(config: DatabaseConfig) -> dict:
        """Create database configuration dictionary based on the configured provider."""
        provider = config.provider.lower()

        match provider:
            case 'neo4j':
                # Use Neo4j config if provided, otherwise use defaults
                if config.providers.neo4j:
                    neo4j_config = config.providers.neo4j
                else:
                    # Create default Neo4j configuration
                    from config.schema import Neo4jProviderConfig

                    neo4j_config = Neo4jProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os

                uri = os.environ.get('NEO4J_URI') or neo4j_config.uri
                username = os.environ.get('NEO4J_USER', neo4j_config.username)
                password = os.environ.get('NEO4J_PASSWORD', neo4j_config.password)
                database = os.environ.get('NEO4J_DATABASE') or neo4j_config.database

                return {
                    'uri': uri,
                    'user': username,
                    'password': password,
                    'database': database,
                }

            case 'falkordb':
                if not HAS_FALKOR:
                    raise ValueError(
                        'FalkorDB driver not available in current graphiti-core version'
                    )

                # Use FalkorDB config if provided, otherwise use defaults
                if config.providers.falkordb:
                    falkor_config = config.providers.falkordb
                else:
                    # Create default FalkorDB configuration
                    from config.schema import FalkorDBProviderConfig

                    falkor_config = FalkorDBProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os
                from urllib.parse import urlparse

                uri = os.environ.get('FALKORDB_URI') or falkor_config.uri
                username = os.environ.get('FALKORDB_USERNAME')
                password = os.environ.get('FALKORDB_PASSWORD', falkor_config.password)
                database = os.environ.get('FALKORDB_DATABASE') or falkor_config.database

                # Parse the URI to extract host and port
                parsed = urlparse(uri)
                host = parsed.hostname or 'localhost'
                port = parsed.port or 6379
                username = username or parsed.username or falkor_config.username

                return {
                    'host': host,
                    'port': port,
                    'username': username,
                    'password': password,
                    'database': database,
                }

            case _:
                raise ValueError(f'Unsupported Database provider: {provider}')
