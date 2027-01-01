"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from time import time
from typing import TYPE_CHECKING, Any, Protocol, TypeVar
from uuid import uuid4

from pydantic import BaseModel

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.decorators import handle_multiple_group_ids
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.operations.episode_node_ops import (
    get_episode_by_uuid,
    get_episodes_by_uuids,
)
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
    create_entity_edge_embeddings,
)
from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.errors import EdgeNotFoundError, GroupIdValidationError, NodeNotFoundError
from graphiti_core.graphiti_types import (
    GraphitiClients,
    generate_prompt_response,
    resolve_prompt_messages,
)
from graphiti_core.helpers import (
    default_edge_type_map,
    parse_db_date,
    require_group_id,
    require_group_ids,
    semaphore_gather,
    validate_excluded_entity_types,
)
from graphiti_core.llm_client import LLMClient, LLMRuntime, LLMTransport, OpenAIClient
from graphiti_core.llm_client.openai_base_client import DEFAULT_MODEL
from graphiti_core.llm_client.token_tracker import TokenUsageTracker
from graphiti_core.namespaces import EdgeNamespace, NodeNamespace
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
    create_entity_node_embeddings,
)
from graphiti_core.prompts.summarize_sagas import SagaSummary
from graphiti_core.saga_utils import (
    _validate_saga_group,
    plan_saga_links,
    sort_saga_episodes,
    update_saga_endpoints,
)
from graphiti_core.search.search import search
from graphiti_core.search.search_config import (
    DEFAULT_SEARCH_LIMIT,
    Reranker,
    SearchMethod,
    SearchResults,
    SearchScope,
    build_search_config,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import (
    DEFAULT_MIN_SCORE,
    DEFAULT_MMR_LAMBDA,
    MAX_SEARCH_DEPTH,
    RELEVANT_SCHEMA_LIMIT,
    get_mentioned_nodes,
)
from graphiti_core.telemetry import capture_event
from graphiti_core.tracer import Tracer, create_tracer
from graphiti_core.utils.bulk_utils import (
    RawEpisode,
    add_nodes_and_edges_bulk,
    coalesce_bulk_edge_updates,
    dedupe_edges_bulk,
    dedupe_nodes_bulk,
    extract_nodes_and_edges_bulk,
    resolve_edge_pointers,
    retrieve_previous_episodes_bulk,
)
from graphiti_core.utils.datetime_utils import ensure_utc, utc_now
from graphiti_core.utils.maintenance.community_operations import (
    build_communities,
    remove_communities,
)
from graphiti_core.utils.maintenance.dedup_helpers import normalize_string_exact
from graphiti_core.utils.maintenance.edge_operations import (
    build_episodic_edges,
    extract_edges,
    gather_edge_candidates,
    resolve_extracted_edge,
    resolve_extracted_edges,
)
from graphiti_core.utils.maintenance.entity_type_hierarchy import classify_entity_subtypes
from graphiti_core.utils.maintenance.graph_data_operations import (
    EPISODE_WINDOW_LEN,
    retrieve_episodes,
)
from graphiti_core.utils.maintenance.node_operations import (
    _extract_entity_summaries_batch,
    extract_attributes_from_nodes,
    extract_attributes_only_from_nodes,
    extract_nodes,
    identity_type_for_node,
    resolve_extracted_nodes,
)
from graphiti_core.utils.ontology_utils.entity_types_utils import (
    validate_entity_types,
    validate_identity_properties,
)
from graphiti_core.utils.text_utils import (
    MAX_SUMMARY_CHARS,
    SAGA_SUMMARY_MAX_CHARS,
    truncate_at_sentence,
    truncate_utf8_to_bytes,
)

if TYPE_CHECKING:
    from graphiti_core.ingestion.change_set import ResolutionTrace
    from graphiti_core.ingestion.config import ConcurrentIngestionConfig
    from graphiti_core.ingestion.scheduler import ConcurrentIngestor

logger = logging.getLogger(__name__)

# Episode text is packed under 100k characters. The assembled prompt adds the
# existing summary (up to SAGA_SUMMARY_MAX_CHARS), template, and schema on top
# of that, then shrinks until the full prompt is under 128 KiB. Request 8192
# output tokens. Persist at most SAGA_SUMMARY_MAX_CHARS.
SAGA_SUMMARY_MAX_EPISODE_CHARS = 100_000
SAGA_SUMMARY_MAX_PROMPT_BYTES = 128 * 1024
MAX_SAGA_EPISODES_FOR_SUMMARY = 20
SUMMARY_REBUILD_BATCH_SIZE = 10
SAGA_SUMMARY_MAX_TOKENS = 8192
_SAGA_SUMMARY_SCHEMA_WRAPPER = '\n\nRespond with a JSON object in the following format:\n\n'


async def _reject_uuid_in_another_group(
    driver: GraphDriver, label: str, uuid: str, group_id: str
) -> None:
    group_ids = await driver.graph_ops.get_group_ids_by_uuid(driver, label, uuid)
    if any(stored_group_id != group_id for stored_group_id in group_ids):
        raise GroupIdValidationError(group_id)


async def _validate_saga_scope(
    saga: str | SagaNode | None, group_id: str, driver: GraphDriver
) -> None:
    _validate_saga_group(saga, group_id)
    if not isinstance(saga, SagaNode):
        return
    try:
        stored_saga = await driver.saga_node_ops.get_by_uuid(driver, saga.uuid, group_id)
    except NodeNotFoundError:
        await _reject_uuid_in_another_group(driver, 'Saga', saga.uuid, group_id)
        return
    if stored_saga.group_id != group_id:
        raise NodeNotFoundError(saga.uuid)


def _saga_summary_messages_utf8_bytes(messages: list) -> int:
    return sum(len(message.content.encode('utf-8')) for message in messages)


def select_saga_summary_episodes(
    episodes_data: list[tuple[str, datetime | None, datetime]],
    max_episode_chars: int = SAGA_SUMMARY_MAX_EPISODE_CHARS,
) -> tuple[list[tuple[str, datetime | None, datetime]], int, bool]:
    """Select a contiguous ingestion-time episode batch using a character budget.

    Packs oldest-first so last_summarized_at can advance through a backlog.
    When the oldest episode alone exceeds the budget, truncate it rather than skip it.
    """
    selected: list[tuple[str, datetime | None, datetime]] = []
    selected_chars = 0
    dropped = False

    for content, valid_at, created_at in episodes_data:
        content_chars = len(content)
        if selected_chars + content_chars <= max_episode_chars:
            selected.append((content, valid_at, created_at))
            selected_chars += content_chars
            continue

        if not selected:
            truncated = content[:max_episode_chars]
            if truncated:
                selected.append((truncated, valid_at, created_at))
                selected_chars = len(truncated)
            dropped = True
            break

        # Preserve chronological coherence for incremental summaries. Once the
        # next episode does not fit, later episodes are deferred to a future run.
        dropped = True
        break

    selected_bytes = sum(len(content.encode('utf-8')) for content, _, _ in selected)
    return selected, selected_bytes, dropped


class AddEpisodeResults(BaseModel):
    episode: EpisodicNode
    episodic_edges: list[EpisodicEdge]
    nodes: list[EntityNode]
    edges: list[EntityEdge]
    communities: list[CommunityNode]
    community_edges: list[CommunityEdge]


class AddBulkEpisodeResults(BaseModel):
    episodes: list[EpisodicNode]
    episodic_edges: list[EpisodicEdge]
    nodes: list[EntityNode]
    edges: list[EntityEdge]
    communities: list[CommunityNode]
    community_edges: list[CommunityEdge]


class AddTripletResults(BaseModel):
    nodes: list[EntityNode]
    edges: list[EntityEdge]


class _HasUuid(Protocol):
    uuid: str


THasUuid = TypeVar('THasUuid', bound=_HasUuid)


def _in_requested_uuid_order(
    items: Sequence[THasUuid], requested_uuids: list[str]
) -> list[THasUuid]:
    """Return items in the caller-specified UUID order, dropping any that were not found."""
    by_uuid = {item.uuid: item for item in items}
    return [by_uuid[uuid] for uuid in requested_uuids if uuid in by_uuid]


def _default_llm_runtime() -> LLMRuntime:
    client = OpenAIClient()
    return LLMRuntime(model=LLMTransport(client).model(client.model or DEFAULT_MODEL))


class Graphiti:
    def __init__(
        self,
        graph_driver: GraphDriver,
        *,
        embedder: EmbedderClient | None = None,
        cross_encoder: CrossEncoderClient | None = None,
        store_raw_episode_content: bool = True,
        max_coroutines: int | None = None,
        tracer: Tracer | None = None,
        trace_span_prefix: str = 'graphiti',
        llm_runtime: LLMRuntime | None = None,
        concurrent_ingestion: 'ConcurrentIngestionConfig | None' = None,
    ):
        """
        Initialize a Graphiti instance.

        This constructor stores a ready graph driver and an optional LLM runtime.
        It does not open a database connection.

        Parameters
        ----------
        graph_driver : GraphDriver
            A ready GraphDriver instance for database operations.
        embedder : EmbedderClient | None, optional
            An instance of EmbedderClient for embedding tasks.
            If not provided, a default OpenAIEmbedder will be initialized.
        cross_encoder : CrossEncoderClient | None, optional
            An instance of CrossEncoderClient for reranking tasks.
            If not provided, a default OpenAIRerankerClient will be initialized.
        store_raw_episode_content : bool, optional
            Whether to store the raw content of episodes. Defaults to True.
        max_coroutines : int | None, optional
            The maximum number of concurrent operations allowed at each
            `semaphore_gather` call site across the Graphiti ingestion and search
            paths. When set, this value is propagated to all internal
            `semaphore_gather` calls via `GraphitiClients.max_coroutines`, making
            this the recommended way to tune concurrency on a per-instance basis.
            If not set, the value falls back to the built-in default
            (`DEFAULT_SEMAPHORE_LIMIT`).

            Note: this is a per-`semaphore_gather` cap, not a global cap on
            in-flight coroutines. Each `semaphore_gather` call allocates its own
            `asyncio.Semaphore`, so when a parent gather awaits child coroutines
            that themselves contain a gather, the inner gathers each bound at
            `max_coroutines` independently. For the search path that means the
            inner per-scope dispatches (`edge_search`, `node_search`,
            `community_search`) can together admit up to ~`scopes × max_coroutines`
            in-flight tasks, where `scopes` is the number of search scopes
            configured. Tune `max_coroutines` with that in mind when sizing for
            tight LLM rate-limits.

            Carve-out: the Relate `graph_ops.get_community_clusters` path is
            serial inside the driver and does not honour `max_coroutines`.
            Community-build concurrency outside the cluster lookup (LLM
            summarization fan-out) is bounded as documented above.
        tracer : Tracer | None, optional
            An OpenTelemetry tracer instance for distributed tracing. If not provided, tracing is disabled (no-op).
        trace_span_prefix : str, optional
            Prefix to prepend to all span names. Defaults to 'graphiti'.
        llm_runtime : LLMRuntime | None, optional
            The only LLM configuration of Graphiti. The runtime owns the provider
            clients (``LLMTransport``), the default ``LLMModel``, the per-prompt
            routes, and the prompt text (``library`` and ``prompt_overrides``).
            If not provided, Graphiti uses a runtime with a default ``OpenAIClient``
            and its default model. ``model_size`` does not select a smaller model.
            Route lightweight prompts to a smaller model. GLiNER2 does not support
            per-prompt routing.
        concurrent_ingestion : ConcurrentIngestionConfig | None, optional
            The configuration of concurrent ingestion for one graph. With a value,
            ``add_episode`` and ``add_episode_bulk`` run the extraction and the
            resolution of many units of one ``group_id`` at the same time, and they
            commit the units in sequence order. With the default ``None``, the two
            methods run serial ingestion.

        Returns
        -------
        None

        Notes
        -----
        Graphiti stores the ready ``graph_driver``. Graphiti creates a default
        ``llm_runtime``, ``embedder``, and ``cross_encoder`` when you do not provide
        them. The constructor does not open a database connection.
        """

        self.driver = graph_driver

        self.store_raw_episode_content = store_raw_episode_content
        self.max_coroutines = max_coroutines

        self.llm_runtime = llm_runtime if llm_runtime is not None else _default_llm_runtime()

        if embedder:
            self.embedder = embedder
        else:
            self.embedder = OpenAIEmbedder()
        if cross_encoder:
            self.cross_encoder = cross_encoder
        else:
            self.cross_encoder = OpenAIRerankerClient()

        # Initialize tracer
        self.tracer = create_tracer(tracer, trace_span_prefix)

        self.llm_runtime.set_tracer(self.tracer)

        self.clients = GraphitiClients(
            driver=self.driver,
            embedder=self.embedder,
            cross_encoder=self.cross_encoder,
            tracer=self.tracer,
            llm_runtime=self.llm_runtime,
            max_coroutines=self.max_coroutines,
        )

        # Concurrent ingestion is off when there is no configuration. The scheduler
        # and the state store are made on the first call that uses the mode.
        self.concurrent_ingestion = concurrent_ingestion
        self._concurrent_ingestor: ConcurrentIngestor | None = None

        # Initialize namespace API (graphiti.nodes.entity.save(), etc.)
        self.nodes = NodeNamespace(self.driver, self.embedder)
        self.edges = EdgeNamespace(self.driver, self.embedder)

        # Capture telemetry event
        self._capture_initialization_telemetry()

    def _capture_initialization_telemetry(self):
        """Capture telemetry event for Graphiti initialization."""
        try:
            # Detect provider types from class names
            llm_provider = self._get_provider_type(self.llm_client)
            embedder_provider = self._get_provider_type(self.embedder)
            reranker_provider = self._get_provider_type(self.cross_encoder)
            database_provider = self._get_provider_type(self.driver)

            properties = {
                'llm_provider': llm_provider,
                'embedder_provider': embedder_provider,
                'reranker_provider': reranker_provider,
                'database_provider': database_provider,
            }

            capture_event('graphiti_initialized', properties)
        except Exception:
            # Silently handle telemetry errors
            pass

    @property
    def llm_client(self) -> LLMClient:
        """The client of the default model of ``llm_runtime``."""
        return self.llm_runtime.client

    @property
    def token_tracker(self) -> TokenUsageTracker:
        """Access the token usage tracker of the default model client.

        This property covers only the default model client. Use the runtime clients
        to access trackers for other models.

        Returns the token tracker, which can be used to:
        - Get token usage by prompt type: tracker.get_usage()
        - Get total usage: tracker.get_total_usage()
        - Print a formatted summary: tracker.print_summary()
        - Reset tracking: tracker.reset()
        """
        return self.llm_client.token_tracker

    def _get_provider_type(self, client) -> str:
        """Get provider type from client class name."""
        if client is None:
            return 'none'

        class_name = client.__class__.__name__.lower()

        # LLM providers
        if 'openai' in class_name:
            return 'openai'
        elif 'azure' in class_name:
            return 'azure'
        elif 'anthropic' in class_name:
            return 'anthropic'
        elif 'crossencoder' in class_name:
            return 'crossencoder'
        elif 'gemini' in class_name:
            return 'gemini'
        # Database providers
        elif 'neo4j' in class_name:
            return 'neo4j'
        elif 'falkor' in class_name:
            return 'falkordb'
        # Embedder providers
        elif 'voyage' in class_name:
            return 'voyage'
        else:
            return 'unknown'

    async def close(self):
        """Close the graph driver and the configured ingestion state store.

        Call this method when the Graphiti instance is no longer needed.

        Example:
            graphiti = Graphiti(graph_driver=graph_driver)
            await graphiti.close()
        """
        concurrent_ingestion = self.concurrent_ingestion
        if concurrent_ingestion is not None and concurrent_ingestion.state_store is not None:
            await concurrent_ingestion.state_store.close()
        await self.driver.close()

    def _concurrent_ingestion_enabled(self, group_id: str) -> bool:
        """Return True when a call for the graph must use concurrent ingestion."""
        config = self.concurrent_ingestion
        if config is None:
            return False
        return config.enabled_for_group is None or config.enabled_for_group(group_id)

    def _get_concurrent_ingestor(self) -> 'ConcurrentIngestor':
        ingestor = self._concurrent_ingestor
        if ingestor is None:
            from graphiti_core.ingestion.scheduler import ConcurrentIngestor

            assert self.concurrent_ingestion is not None
            ingestor = ConcurrentIngestor(self, self.concurrent_ingestion)
            self._concurrent_ingestor = ingestor
        return ingestor

    async def _get_or_create_saga(
        self,
        saga_name: str,
        group_id: str,
        created_at: datetime,
        driver: GraphDriver,
    ) -> SagaNode:
        """
        Get an existing saga by name or create a new one.

        Parameters
        ----------
        saga_name : str
            The name of the saga.
        group_id : str
            The group id for the saga.
        created_at : datetime
            Timestamp to stamp on a newly created saga. Callers should pass the
            originating episode's reference time (``valid_at``) rather than the
            current wall-clock time so the saga's ``created_at`` reflects the
            episode it was minted from.

        Returns
        -------
        SagaNode
            The existing or newly created saga node.
        """
        existing = await self._find_saga(saga_name, group_id, driver=driver)
        if existing is not None:
            return existing

        saga = SagaNode(name=saga_name, group_id=group_id, created_at=created_at)
        await driver.saga_node_ops.save(driver, saga)
        return saga

    async def _find_saga(
        self,
        saga_name: str,
        group_id: str,
        driver: GraphDriver,
    ) -> SagaNode | None:
        """Return the saga with the name, or None. The method writes nothing."""
        return await driver.saga_node_ops.get_by_name(driver, saga_name, group_id)

    async def _saga_get_previous_episode_uuid(
        self,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
        driver: GraphDriver,
        *,
        valid_at: datetime | None = None,
        created_at: datetime | None = None,
        exclude_uuids: list[str] | None = None,
    ) -> str | None:
        """Find the immediate preceding episode UUID in a saga, excluding the current one."""
        return await driver.saga_node_ops.get_previous_episode_uuid(
            driver,
            saga_uuid,
            current_episode_uuid,
            group_id,
            valid_at=valid_at,
            created_at=created_at,
            exclude_uuids=exclude_uuids,
        )

    async def _saga_get_next_episode_uuid(
        self,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
        driver: GraphDriver,
        *,
        valid_at: datetime | None = None,
        created_at: datetime | None = None,
        after_episode_uuid: str | None = None,
        exclude_uuids: list[str] | None = None,
    ) -> str | None:
        """Find the immediate following episode UUID in a saga, excluding the current one."""
        return await driver.saga_node_ops.get_next_episode_uuid(
            driver,
            saga_uuid,
            current_episode_uuid,
            group_id,
            valid_at=valid_at,
            created_at=created_at,
            after_episode_uuid=after_episode_uuid,
            exclude_uuids=exclude_uuids,
        )

    async def _link_episodes_to_saga(
        self,
        saga_node: SagaNode,
        episodes: Sequence[EpisodicNode],
        group_id: str,
        now: datetime,
        driver: GraphDriver,
        *,
        saga_previous_episode_uuid: str | None = None,
    ) -> None:
        """Splice one or more sorted episodes into a saga's NEXT_EPISODE chain."""
        if not episodes:
            return
        links = await plan_saga_links(
            saga_node.uuid,
            episodes,
            now,
            find_previous=lambda ep, excluded: self._saga_get_previous_episode_uuid(
                saga_node.uuid,
                ep.uuid,
                group_id,
                driver=driver,
                valid_at=ep.valid_at,
                created_at=ep.created_at,
                exclude_uuids=excluded,
            ),
            find_next=lambda ep, excluded: self._saga_get_next_episode_uuid(
                saga_node.uuid,
                ep.uuid,
                group_id,
                driver=driver,
                valid_at=ep.valid_at,
                created_at=ep.created_at,
                exclude_uuids=excluded,
            ),
            find_next_after=lambda prev_uuid, excluded: self._saga_get_next_episode_uuid(
                saga_node.uuid,
                '',
                group_id,
                driver=driver,
                after_episode_uuid=prev_uuid,
                exclude_uuids=excluded,
            ),
            explicit_previous_episode_uuid=saga_previous_episode_uuid,
        )
        for link in links:
            if (
                link.previous_episode_uuid is not None
                and link.replaced_next_episode_target_uuid is not None
            ):
                await driver.next_episode_edge_ops.delete_between(
                    driver,
                    link.previous_episode_uuid,
                    link.replaced_next_episode_target_uuid,
                    group_id,
                )
            if link.previous_episode_uuid is not None and link.next_episode_edge_uuid is not None:
                await driver.next_episode_edge_ops.save(
                    driver,
                    NextEpisodeEdge(
                        uuid=link.next_episode_edge_uuid,
                        source_node_uuid=link.previous_episode_uuid,
                        target_node_uuid=link.episode_uuid,
                        group_id=group_id,
                        created_at=link.created_at,
                    ),
                )
            if link.next_episode_uuid is not None and link.to_next_episode_edge_uuid is not None:
                await driver.next_episode_edge_ops.save(
                    driver,
                    NextEpisodeEdge(
                        uuid=link.to_next_episode_edge_uuid,
                        source_node_uuid=link.episode_uuid,
                        target_node_uuid=link.next_episode_uuid,
                        group_id=group_id,
                        created_at=link.created_at,
                    ),
                )
            await driver.has_episode_edge_ops.save(
                driver,
                HasEpisodeEdge(
                    uuid=link.has_episode_edge_uuid,
                    source_node_uuid=link.saga_uuid,
                    target_node_uuid=link.episode_uuid,
                    group_id=group_id,
                    created_at=link.created_at,
                ),
            )

        update_saga_endpoints(saga_node, links)
        await driver.saga_node_ops.save(driver, saga_node)

    async def summarize_saga(
        self,
        saga_id: str,
        group_id: str,
    ) -> SagaNode:
        """Incrementally summarize a saga using only new episodes since the last summary.

        Two watermarks are maintained on the saga node, with deliberately
        different semantics:

        - ``last_summarized_at`` is the ingestion-time *filter* watermark:
          the next run picks up any episode whose ``created_at`` is greater
          than this value. It advances only to the latest episode actually
          included in the summary prompt, so byte-budgeted episodes remain
          reachable on subsequent runs. ``last_summarized_episode_uuid``
          breaks ties between episodes that share the watermark's
          ``created_at``.
        - ``last_summarized_episode_valid_at`` is the *temporal* watermark:
          the maximum ``valid_at`` (episode reference time) across the
          episodes covered by the current summary. Consumers asking "how
          recent is the content of this summary in event-time?" should use
          this field, not ``last_summarized_at``.

        If the saga has been summarized before, only episodes added after
        ``last_summarized_at`` are fetched. The existing summary is provided
        to the LLM as context so no information is lost.

        On the first call (no prior summary), all episodes are included.

        If the summary is blank (empty or whitespace-only), including after
        truncation, nothing is saved: the previous summary and both watermarks
        stay as they were, so the same episodes are retried on the next run.

        Parameters
        ----------
        saga_id : str
            The UUID of the saga to summarize.
        group_id : str
            The group that must contain the saga.

        Returns
        -------
        SagaNode
            The updated saga node with the new summary.

        Raises
        ------
        NodeNotFoundError
            If the saga is not found in the selected group.
        """
        group_id, driver, saga_clients = self._resolve_request_scope(group_id)

        saga = await driver.saga_node_ops.get_by_uuid(driver, saga_id, group_id)
        if saga.group_id != group_id:
            raise NodeNotFoundError(saga_id)

        # Fetch only episodes added since the last summary. Cap the window to the same episode
        # count node summaries use so a long thread or document cannot fill
        # the model context window in one pass. Deferred episodes remain
        # eligible because last_summarized_at advances only through this batch.
        max_episodes = MAX_SAGA_EPISODES_FOR_SUMMARY
        since = saga.last_summarized_at
        after_uuid = saga.last_summarized_episode_uuid
        existing_summary = truncate_at_sentence(saga.summary or '', SAGA_SUMMARY_MAX_CHARS)

        records = await driver.saga_node_ops.get_episodes_for_summary(
            driver, saga_id, group_id, since, limit=max_episodes, after_uuid=after_uuid
        )
        episodes_data: list[tuple[str, datetime | None, datetime]] = []
        episode_uuids: list[str | None] = []
        for r in records:
            content = r.get('content')
            created_at = parse_db_date(r.get('created_at'))
            if content and created_at is not None:
                episodes_data.append((content, parse_db_date(r.get('valid_at')), created_at))
                episode_uuids.append(r.get('uuid'))

        if not episodes_data:
            saga._summary_episodes_fetched = 0
            saga._summary_episodes_selected = 0
            saga._summary_episodes_skipped = 0
            saga._summary_selected_episode_bytes = 0
            logger.info(f'No new episodes found for saga {saga_id}, skipping summary')
            return saga

        total_episode_count = len(episodes_data)
        episodes_data, selected_episode_bytes, episodes_dropped = select_saga_summary_episodes(
            episodes_data, max_episode_chars=SAGA_SUMMARY_MAX_EPISODE_CHARS
        )
        saga._summary_episodes_fetched = total_episode_count
        saga._summary_episodes_selected = len(episodes_data)
        saga._summary_episodes_skipped = total_episode_count - len(episodes_data)
        saga._summary_selected_episode_bytes = selected_episode_bytes
        if not episodes_data:
            logger.info(f'No saga episode content fit the summary byte budget for saga {saga_id}')
            return saga
        if episodes_dropped:
            logger.info(
                'Saga summary episode payload constrained by byte budget',
                extra={
                    'saga_id': saga_id,
                    'episodes_fetched': total_episode_count,
                    'episodes_selected': len(episodes_data),
                    'selected_episode_bytes': selected_episode_bytes,
                    'max_episode_chars': SAGA_SUMMARY_MAX_EPISODE_CHARS,
                    'max_prompt_bytes': SAGA_SUMMARY_MAX_PROMPT_BYTES,
                    'episodes_dropped': episodes_dropped,
                },
            )

        def _prompt_context(
            selected: list[tuple[str, datetime | None, datetime]],
        ) -> dict[str, object]:
            prompt_episodes_data = sorted(
                selected, key=lambda episode: (episode[1] or episode[2], episode[2])
            )
            return {
                'saga_name': saga.name,
                'existing_summary': existing_summary,
                'episodes': [content for content, _, _ in prompt_episodes_data],
            }

        schema_reserve = len(_SAGA_SUMMARY_SCHEMA_WRAPPER.encode('utf-8')) + len(
            json.dumps(SagaSummary.model_json_schema()).encode('utf-8')
        )
        while episodes_data:
            context = _prompt_context(episodes_data)
            prompt_bytes = (
                _saga_summary_messages_utf8_bytes(
                    resolve_prompt_messages(
                        'summarize_sagas.summarize_saga',
                        context,
                        clients=saga_clients,
                    )
                )
                + schema_reserve
            )
            if prompt_bytes <= SAGA_SUMMARY_MAX_PROMPT_BYTES:
                break
            if len(episodes_data) == 1:
                content, valid_at, created_at = episodes_data[0]
                over = prompt_bytes - SAGA_SUMMARY_MAX_PROMPT_BYTES
                truncated = truncate_utf8_to_bytes(
                    content, max(0, len(content.encode('utf-8')) - over)
                )
                episodes_data = [(truncated, valid_at, created_at)] if truncated else []
                break
            episodes_data = episodes_data[:-1]
            episodes_dropped = True

        saga._summary_episodes_selected = len(episodes_data)
        saga._summary_episodes_skipped = total_episode_count - len(episodes_data)
        saga._summary_selected_episode_bytes = sum(
            len(content.encode('utf-8')) for content, _, _ in episodes_data
        )
        if not episodes_data:
            logger.info(f'No saga episode content fit the summary byte budget for saga {saga_id}')
            return saga
        valid_ats = [valid_at for _, valid_at, _ in episodes_data if valid_at is not None]
        summarized_created_ats = [created_at for _, _, created_at in episodes_data]
        last_selected_episode_uuid = episode_uuids[len(episodes_data) - 1]

        context = _prompt_context(episodes_data)

        llm_response = await generate_prompt_response(
            saga_clients,
            'summarize_sagas.summarize_saga',
            context,
            response_model=SagaSummary,
            max_tokens=SAGA_SUMMARY_MAX_TOKENS,
        )

        summary = llm_response.get('summary', '')
        if summary and len(summary) > SAGA_SUMMARY_MAX_CHARS:
            summary = truncate_at_sentence(summary, SAGA_SUMMARY_MAX_CHARS)
        if not summary or not summary.strip():
            logger.info(
                f'LLM returned a blank summary for saga {saga_id}; keeping the existing summary and watermarks'
            )
            return saga

        saga.summary = summary
        # Ingestion-time watermark for the next-run filter. Advance only
        # through the episodes that were actually sent to the summary prompt so
        # byte-budgeted later episodes remain reachable on subsequent runs.
        saga.last_summarized_at = max(summarized_created_ats) if summarized_created_ats else None
        # The uuid tie-breaker advances with the same selected batch as the
        # created_at watermark, so tied episodes left in the backlog stay
        # reachable on the next run.
        if last_selected_episode_uuid is not None:
            saga.last_summarized_episode_uuid = last_selected_episode_uuid
        # Episode-time watermark for public/temporal consumers: advance only
        # forward to the latest reference time we just summarized. If no
        # episode in this batch carried a valid_at, leave the previous value unchanged.
        if valid_ats:
            new_episode_watermark = max(valid_ats)
            if (
                saga.last_summarized_episode_valid_at is None
                or new_episode_watermark > saga.last_summarized_episode_valid_at
            ):
                saga.last_summarized_episode_valid_at = new_episode_watermark
        await driver.saga_node_ops.save(driver, saga)

        logger.info(f'Updated summary for saga {saga_id}')

        return saga

    async def build_indices_and_constraints(self, delete_existing: bool = False):
        """Build indexes and constraints for the configured graph database.

        The graph driver performs the backend-specific operations.

        Args:
            delete_existing: Whether to delete existing indexes before creating them.
        """
        await self.driver.build_indices_and_constraints(delete_existing)

    async def _extract_and_resolve_nodes(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        previous_episodes: list[EpisodicNode],
        entity_types: dict[str, type[BaseModel]] | None,
        excluded_entity_types: list[str] | None,
        identity_properties: dict[str, list[str]] | None = None,
        custom_extraction_instructions: str | None = None,
    ) -> tuple[
        list[EntityNode], dict[str, str], list[tuple[EntityNode, EntityNode]], dict[str, list[int]]
    ]:
        """Extract nodes from episode(s) and resolve against existing graph."""
        episodes = episode if isinstance(episode, list) else [episode]
        primary_episode = episodes[0]

        extracted_nodes, node_episode_index_map = await extract_nodes(
            self.clients,
            episode,
            previous_episodes,
            entity_types,
            excluded_entity_types,
            custom_extraction_instructions,
        )
        await classify_entity_subtypes(
            self.clients,
            extracted_nodes,
            episodes,
            node_episode_index_map,
            entity_types,
            custom_extraction_instructions,
            excluded_entity_types=excluded_entity_types,
        )

        if identity_properties:
            identity_nodes = [
                node
                for node in extracted_nodes
                if identity_type_for_node(node, identity_properties, entity_types) is not None
            ]
        else:
            identity_nodes = []
        if identity_nodes:
            await extract_attributes_only_from_nodes(
                self.clients,
                identity_nodes,
                episode,
                previous_episodes,
                entity_types,
                validate_shape=False,
            )

        nodes, uuid_map, duplicates = await resolve_extracted_nodes(
            self.clients,
            extracted_nodes,
            primary_episode,
            previous_episodes,
            entity_types,
            identity_properties=identity_properties or None,
        )

        return nodes, uuid_map, duplicates, node_episode_index_map

    async def _merge_materialized_endpoint_nodes(
        self,
        materialized_nodes: list[EntityNode],
        episode: EpisodicNode,
        previous_episodes: list[EpisodicNode],
        entity_types: dict[str, type[BaseModel]] | None,
        nodes: list[EntityNode],
        uuid_map: dict[str, str],
        identity_properties: dict[str, list[str]] | None = None,
        *,
        clients: GraphitiClients,
        trace: 'ResolutionTrace | None' = None,
    ) -> None:
        """Fold endpoints materialized by ``extract_edges`` into the resolved node set.

        These names never went through node extraction, so they still have to be
        deduplicated the way ordinary extracted nodes are. Nodes resolved for this
        episode are not persisted yet and are therefore invisible to graph search,
        so match against them by name first and send only the remainder through
        ``resolve_extracted_nodes``. ``nodes`` and ``uuid_map`` are updated in place.
        """
        nodes_by_name = {normalize_string_exact(node.name): node for node in nodes}
        known_uuids = {node.uuid for node in nodes}

        unresolved: list[EntityNode] = []
        for materialized_node in materialized_nodes:
            if materialized_node.uuid in known_uuids:
                continue
            existing = nodes_by_name.get(normalize_string_exact(materialized_node.name))
            if existing is not None:
                uuid_map[materialized_node.uuid] = existing.uuid
                continue
            unresolved.append(materialized_node)

        if not unresolved:
            return

        trace_kwargs: dict[str, Any] = {'trace': trace} if trace is not None else {}
        resolved_nodes, materialized_uuid_map, _ = await resolve_extracted_nodes(
            clients,
            unresolved,
            episode,
            previous_episodes,
            entity_types,
            identity_properties=identity_properties or None,
            **trace_kwargs,
        )
        uuid_map.update(materialized_uuid_map)

        for resolved_node in resolved_nodes:
            if resolved_node.uuid in known_uuids:
                continue
            nodes.append(resolved_node)
            known_uuids.add(resolved_node.uuid)

    async def _extract_and_resolve_edges(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        extracted_nodes: list[EntityNode],
        previous_episodes: list[EpisodicNode],
        edge_type_map: dict[tuple[str, str], list[str]],
        group_id: str,
        edge_types: dict[str, type[BaseModel]] | None,
        nodes: list[EntityNode],
        uuid_map: dict[str, str],
        strict_edge_types: bool = False,
        custom_extraction_instructions: str | None = None,
        entity_types: dict[str, type[BaseModel]] | None = None,
        identity_properties: dict[str, list[str]] | None = None,
        *,
        clients: GraphitiClients,
        trace: 'ResolutionTrace | None' = None,
    ) -> tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]:
        """Extract edges from episode(s) and resolve against existing graph.

        Returns
        -------
        tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]
            A tuple of (resolved_edges, invalidated_edges, new_edges) where:
            - resolved_edges: All edges after resolution
            - invalidated_edges: Edges invalidated by new information
            - new_edges: Only edges that are new to the graph (not duplicates)
        """
        episodes = episode if isinstance(episode, list) else [episode]
        primary_episode = episodes[0]

        extracted_edges, materialized_nodes = await extract_edges(
            clients,
            episode,
            extracted_nodes,
            previous_episodes,
            edge_type_map,
            group_id,
            edge_types,
            strict_edge_types,
            custom_extraction_instructions,
        )

        # Merge only nodes that extract_edges newly materialized — never the full
        # pre-resolution extracted_nodes list, which also contains deduped duplicates
        # whose uuid_map remaps must be preserved for resolve_edge_pointers.
        if materialized_nodes:
            await self._merge_materialized_endpoint_nodes(
                materialized_nodes,
                primary_episode,
                previous_episodes,
                entity_types,
                nodes,
                uuid_map,
                identity_properties=identity_properties,
                clients=clients,
                trace=trace,
            )

        edges = resolve_edge_pointers(extracted_edges, uuid_map)

        trace_kwargs: dict[str, Any] = {'trace': trace} if trace is not None else {}
        resolved_edges, invalidated_edges, new_edges = await resolve_extracted_edges(
            clients,
            edges,
            primary_episode,
            nodes,
            edge_types or {},
            edge_type_map,
            custom_extraction_instructions=custom_extraction_instructions,
            **trace_kwargs,
        )

        return resolved_edges, invalidated_edges, new_edges

    async def _process_episode_data(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        nodes: list[EntityNode],
        entity_edges: list[EntityEdge],
        now: datetime,
        group_id: str,
        saga: str | SagaNode | None = None,
        saga_previous_episode_uuid: str | None = None,
        node_episode_index_map: dict[str, list[int]] | None = None,
        *,
        clients: GraphitiClients,
    ) -> tuple[list[EpisodicEdge], EpisodicNode]:
        """Process and save episode data to the graph.

        Parameters
        ----------
        episode : EpisodicNode | list[EpisodicNode]
            The episode(s) to process.
        nodes : list[EntityNode]
            The entity nodes extracted from the episode(s).
        entity_edges : list[EntityEdge]
            The entity edges extracted from the episode(s).
        now : datetime
            The current timestamp.
        group_id : str
            The group id for the episode.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate
            this episode with. If a string is provided, the saga will be looked up
            by name or created if it doesn't exist.
        saga_previous_episode_uuid : str | None
            Optional. UUID of the previous episode in the saga. If provided, skips
            the database query to find the most recent episode. Useful for efficiently
            adding multiple episodes to the same saga in sequence.
        node_episode_index_map : dict[str, list[int]] | None
            Optional mapping from node UUID to 0-indexed episode positions for
            building episodic edges with correct attribution.
        clients : GraphitiClients | None
            Optional request-scoped clients bundle. Defaults to ``self.clients``.
            Callers pass a per-request bundle so concurrent calls for different
            group_ids target the correct database (issue #1676).
        """
        driver = clients.driver
        episodes = episode if isinstance(episode, list) else [episode]
        episode_uuids = [ep.uuid for ep in episodes]

        episodic_edges = build_episodic_edges(nodes, episode_uuids, now, node_episode_index_map)
        for ep in episodes:
            ep.entity_edges = [edge.uuid for edge in entity_edges]
            if not self.store_raw_episode_content:
                ep.content = ''

        await add_nodes_and_edges_bulk(
            driver,
            episodes,
            episodic_edges,
            nodes,
            entity_edges,
            clients.embedder,
        )

        primary_episode = episodes[0]

        # Handle saga association if provided
        if saga is not None:
            await _validate_saga_scope(saga, group_id, driver)

            # Get or create saga node based on input type
            if isinstance(saga, str):
                # Use the originating episode's reference time (valid_at) for a
                # newly created saga so its created_at matches the episode that
                # minted it, not the wall-clock time of this run.
                saga_created_at = primary_episode.valid_at or now
                saga_node = await self._get_or_create_saga(
                    saga, group_id, saga_created_at, driver=driver
                )
            else:
                saga_node = saga

            await self._link_episodes_to_saga(
                saga_node,
                [primary_episode],
                group_id,
                now,
                driver,
                saga_previous_episode_uuid=saga_previous_episode_uuid,
            )

        return episodic_edges, primary_episode

    async def _extract_and_dedupe_nodes_bulk(
        self,
        episode_context: list[tuple[EpisodicNode, list[EpisodicNode]]],
        edge_type_map: dict[tuple[str, str], list[str]],
        edge_types: dict[str, type[BaseModel]] | None,
        entity_types: dict[str, type[BaseModel]] | None,
        excluded_entity_types: list[str] | None,
        strict_edge_types: bool = False,
        custom_extraction_instructions: str | None = None,
        use_combined_extraction: bool = True,
        identity_properties: dict[str, list[str]] | None = None,
        *,
        clients: GraphitiClients,
        trace: 'ResolutionTrace | None' = None,
    ) -> tuple[
        dict[str, list[EntityNode]],
        dict[str, str],
        list[list[EntityEdge]],
    ]:
        """Extract nodes and edges from all episodes and deduplicate."""
        # Extract all nodes and edges for each episode
        extracted_nodes_bulk, extracted_edges_bulk = await extract_nodes_and_edges_bulk(
            clients,
            episode_context,
            edge_type_map=edge_type_map,
            edge_types=edge_types,
            entity_types=entity_types,
            excluded_entity_types=excluded_entity_types,
            strict_edge_types=strict_edge_types,
            custom_extraction_instructions=custom_extraction_instructions,
            use_combined_extraction=use_combined_extraction,
        )

        for index, (episode, _previous_episodes) in enumerate(episode_context):
            nodes = extracted_nodes_bulk[index]
            await classify_entity_subtypes(
                clients,
                nodes,
                [episode],
                {node.uuid: [0] for node in nodes},
                entity_types,
                custom_extraction_instructions,
                excluded_entity_types=excluded_entity_types,
            )

        if identity_properties:
            extraction_calls = []
            for index, (episode, previous_episodes) in enumerate(episode_context):
                identity_nodes = [
                    node
                    for node in extracted_nodes_bulk[index]
                    if identity_type_for_node(node, identity_properties, entity_types) is not None
                ]
                if identity_nodes:
                    extraction_calls.append(
                        extract_attributes_only_from_nodes(
                            clients,
                            identity_nodes,
                            episode,
                            previous_episodes,
                            entity_types,
                            validate_shape=False,
                        )
                    )
            if extraction_calls:
                await semaphore_gather(
                    *extraction_calls,
                    max_coroutines=self.max_coroutines,
                )

        # Dedupe extracted nodes in memory
        nodes_by_episode, uuid_map = await dedupe_nodes_bulk(
            clients,
            extracted_nodes_bulk,
            episode_context,
            entity_types,
            identity_properties=identity_properties,
            trace=trace,
        )

        return nodes_by_episode, uuid_map, extracted_edges_bulk

    async def _resolve_nodes_and_edges_bulk(
        self,
        nodes_by_episode: dict[str, list[EntityNode]],
        edges_by_episode: dict[str, list[EntityEdge]],
        episode_context: list[tuple[EpisodicNode, list[EpisodicNode]]],
        entity_types: dict[str, type[BaseModel]] | None,
        edge_types: dict[str, type[BaseModel]] | None,
        edge_type_map: dict[tuple[str, str], list[str]],
        episodes: list[EpisodicNode],
        identity_properties: dict[str, list[str]] | None = None,
        *,
        clients: GraphitiClients,
        hydrate: bool = True,
        trace: 'ResolutionTrace | None' = None,
        custom_extraction_instructions: str | None = None,
    ) -> tuple[list[EntityNode], list[EntityEdge], list[EntityEdge], dict[str, str]]:
        """Resolve nodes and edges against the existing graph.

        With ``hydrate=False``, the method does not extract node attributes and summaries.
        """
        trace_kwargs: dict[str, Any] = {'trace': trace} if trace is not None else {}
        nodes_by_uuid: dict[str, EntityNode] = {
            node.uuid: node for nodes in nodes_by_episode.values() for node in nodes
        }

        # Get unique nodes per episode
        nodes_by_episode_unique: dict[str, list[EntityNode]] = {}
        nodes_uuid_set: set[str] = set()
        for episode, _ in episode_context:
            nodes_by_episode_unique[episode.uuid] = []
            nodes = [nodes_by_uuid[node.uuid] for node in nodes_by_episode[episode.uuid]]
            for node in nodes:
                if node.uuid not in nodes_uuid_set:
                    nodes_by_episode_unique[episode.uuid].append(node)
                    nodes_uuid_set.add(node.uuid)

        # Resolve nodes
        async def resolve_nodes(
            episode: EpisodicNode,
            previous_episodes: list[EpisodicNode],
        ):
            nodes = nodes_by_episode_unique[episode.uuid]
            return await resolve_extracted_nodes(
                clients,
                nodes,
                episode,
                previous_episodes,
                entity_types,
                identity_properties=identity_properties or None,
                **trace_kwargs,
            )

        node_results = await semaphore_gather(
            *[
                resolve_nodes(episode, previous_episodes)
                for episode, previous_episodes in episode_context
            ],
            max_coroutines=self.max_coroutines,
        )

        resolved_nodes: list[EntityNode] = []
        uuid_map: dict[str, str] = {}
        for result in node_results:
            resolved_nodes.extend(result[0])
            uuid_map.update(result[1])

        # Update nodes_by_uuid with resolved nodes
        for resolved_node in resolved_nodes:
            nodes_by_uuid[resolved_node.uuid] = resolved_node

        # Update nodes_by_episode_unique with resolved pointers
        for episode_uuid, nodes in nodes_by_episode_unique.items():
            updated_nodes: list[EntityNode] = []
            for node in nodes:
                updated_node_uuid = uuid_map.get(node.uuid, node.uuid)
                updated_node = nodes_by_uuid[updated_node_uuid]
                updated_nodes.append(updated_node)
            nodes_by_episode_unique[episode_uuid] = updated_nodes

        if identity_properties:
            mentioning_episodes_by_node_uuid: dict[str, list[EpisodicNode]] = {}
            for episode, _ in episode_context:
                episode_node_uuids: set[str] = set()
                for node in nodes_by_episode[episode.uuid]:
                    node_uuid = uuid_map.get(node.uuid, node.uuid)
                    if node_uuid in episode_node_uuids:
                        continue
                    episode_node_uuids.add(node_uuid)
                    mentioning_episodes_by_node_uuid.setdefault(node_uuid, []).append(episode)

            identity_nodes_by_episode_uuids: dict[tuple[str, ...], list[EntityNode]] = {}
            multi_mention_identity_node_uuids: set[str] = set()
            for node_uuid, mentioning_episodes in mentioning_episodes_by_node_uuid.items():
                node = nodes_by_uuid[node_uuid]
                if (
                    len(mentioning_episodes) > 1
                    and identity_type_for_node(node, identity_properties, entity_types) is not None
                ):
                    episode_uuids = tuple(episode.uuid for episode in mentioning_episodes)
                    identity_nodes_by_episode_uuids.setdefault(episode_uuids, []).append(node)
                    multi_mention_identity_node_uuids.add(node_uuid)

            if multi_mention_identity_node_uuids:
                for episode_uuid, nodes in nodes_by_episode_unique.items():
                    nodes_by_episode_unique[episode_uuid] = [
                        node for node in nodes if node.uuid not in multi_mention_identity_node_uuids
                    ]

        # Extract attributes for resolved nodes
        hydrated_nodes_results: list[list[EntityNode]]
        if hydrate:
            episode_hydration_calls = [
                extract_attributes_from_nodes(
                    clients,
                    nodes_by_episode_unique[episode.uuid],
                    episode,
                    previous_episodes,
                    entity_types,
                )
                for episode, previous_episodes in episode_context
            ]
            if identity_properties:
                episodes_by_uuid = {episode.uuid: episode for episode, _ in episode_context}
                episode_context_indices = {
                    episode.uuid: index for index, (episode, _) in enumerate(episode_context)
                }
                previous_episodes_by_uuid = {
                    episode.uuid: previous_episodes
                    for episode, previous_episodes in episode_context
                }
                identity_hydration_calls = []
                for episode_uuids, nodes in identity_nodes_by_episode_uuids.items():
                    mentioning_episodes = sorted(
                        (episodes_by_uuid[episode_uuid] for episode_uuid in episode_uuids),
                        key=lambda episode: (
                            ensure_utc(episode.valid_at),
                            episode_context_indices[episode.uuid],
                        ),
                    )
                    identity_hydration_calls.append(
                        extract_attributes_from_nodes(
                            clients,
                            nodes,
                            mentioning_episodes,
                            previous_episodes_by_uuid[mentioning_episodes[0].uuid],
                            entity_types,
                        )
                    )
                hydrated_nodes_results = await semaphore_gather(
                    *episode_hydration_calls,
                    *identity_hydration_calls,
                    max_coroutines=self.max_coroutines,
                )
            else:
                hydrated_nodes_results = await semaphore_gather(
                    *episode_hydration_calls,
                    max_coroutines=self.max_coroutines,
                )
        else:
            hydrated_nodes_results = [
                nodes_by_episode_unique[episode.uuid] for episode, _ in episode_context
            ]
            if identity_properties:
                hydrated_nodes_results.extend(identity_nodes_by_episode_uuids.values())

        final_hydrated_nodes = [node for nodes in hydrated_nodes_results for node in nodes]
        if identity_properties:
            unique_hydrated_nodes: dict[str, EntityNode] = {}
            for node in final_hydrated_nodes:
                unique_hydrated_nodes.setdefault(node.uuid, node)
            final_hydrated_nodes = list(unique_hydrated_nodes.values())

        # Resolve edges with updated pointers
        edges_by_episode_unique: dict[str, list[EntityEdge]] = {}
        edges_uuid_set: set[str] = set()
        for episode_uuid, edges in edges_by_episode.items():
            edges_with_updated_pointers = resolve_edge_pointers(edges, uuid_map)
            edges_by_episode_unique[episode_uuid] = []

            for edge in edges_with_updated_pointers:
                if edge.uuid not in edges_uuid_set:
                    edges_by_episode_unique[episode_uuid].append(edge)
                    edges_uuid_set.add(edge.uuid)

        edge_results = await semaphore_gather(
            *[
                resolve_extracted_edges(
                    clients,
                    edges_by_episode_unique[episode.uuid],
                    episode,
                    final_hydrated_nodes,
                    edge_types or {},
                    edge_type_map,
                    custom_extraction_instructions=custom_extraction_instructions,
                    **trace_kwargs,
                )
                for episode in episodes
            ],
            max_coroutines=self.max_coroutines,
        )

        resolved_edges: list[EntityEdge] = []
        invalidated_edges: list[EntityEdge] = []
        for result in edge_results:
            resolved_edges.extend(result[0])
            invalidated_edges.extend(result[1])
            # result[2] is new_edges - not used in bulk flow since attributes
            # are extracted before edge resolution

        return final_hydrated_nodes, resolved_edges, invalidated_edges, uuid_map

    @handle_multiple_group_ids
    async def retrieve_episodes(
        self,
        reference_time: datetime,
        last_n: int = EPISODE_WINDOW_LEN,
        source: EpisodeType | None = None,
        driver: GraphDriver | None = None,
        saga: str | None = None,
        *,
        group_ids: list[str],
    ) -> list[EpisodicNode]:
        """
        Retrieve the last n episodic nodes from the graph.

        This method fetches a specified number of the most recent episodic nodes
        from the graph, relative to the given reference time.

        Parameters
        ----------
        reference_time : datetime
            The reference time to retrieve episodes before.
        last_n : int, optional
            The number of episodes to retrieve. Defaults to EPISODE_WINDOW_LEN.
        group_ids : list[str]
            The group ids to return data from.
        source : EpisodeType | None, optional
            Filter episodes by source type.
        driver : GraphDriver | None, optional
            The graph driver to use. If not provided, uses the default driver.
        saga : str | None, optional
            If provided, only retrieve episodes that belong to the saga with this name.

        Returns
        -------
        list[EpisodicNode]
            A list of the most recent EpisodicNode objects.

        """
        group_ids = require_group_ids(group_ids)
        if driver is None:
            driver = self.clients.driver

        return await retrieve_episodes(driver, reference_time, last_n, group_ids, source, saga)

    def _resolve_request_scope(self, group_id: str) -> tuple[str, GraphDriver, GraphitiClients]:
        """Resolve the effective ``group_id`` and a request-scoped driver/clients bundle.

        It does not reassign the shared `self.driver`, because a concurrent call for a
        different `group_id` could then write to the wrong database (issue #1676).
        """
        group_id = require_group_id(group_id)
        if group_id == getattr(
            self.driver, '_database', getattr(self.driver, 'default_group_id', None)
        ):
            return group_id, self.driver, self.clients

        driver = self.driver.clone(database=group_id)
        clients = self.clients.model_copy(update={'driver': driver})
        return group_id, driver, clients

    async def add_episode(
        self,
        name: str,
        episode_body: str,
        source_description: str,
        reference_time: datetime,
        source: EpisodeType = EpisodeType.message,
        uuid: str | None = None,
        entity_types: dict[str, type[BaseModel]] | None = None,
        excluded_entity_types: list[str] | None = None,
        previous_episode_uuids: list[str] | None = None,
        edge_types: dict[str, type[BaseModel]] | None = None,
        edge_type_map: dict[tuple[str, str], list[str]] | None = None,
        custom_extraction_instructions: str | None = None,
        saga: str | SagaNode | None = None,
        saga_previous_episode_uuid: str | None = None,
        identity_properties: dict[str, list[str]] | None = None,
        *,
        group_id: str,
    ) -> AddEpisodeResults:
        """
        Process an episode and update the graph.

        This method extracts information from the episode, creates nodes and edges,
        and updates the graph database accordingly.

        Parameters
        ----------
        name : str
            The name of the episode.
        episode_body : str
            The content of the episode.
        source_description : str
            A description of the episode's source.
        reference_time : datetime
            The reference time for the episode.
        source : EpisodeType, optional
            The type of the episode. Defaults to EpisodeType.message.
        group_id : str
            An id for the graph partition the episode is a part of.
        uuid : str | None
            Optional uuid of the episode.
        entity_types : dict[str, BaseModel] | None
            Optional. Dictionary mapping entity type names to their Pydantic model definitions.
        excluded_entity_types : list[str] | None
            Optional. List of entity type names to exclude from the graph. Entities classified
            into these types will not be added to the graph. Can include 'Entity' to exclude
            the default entity type.
        previous_episode_uuids : list[str] | None
            Optional.  list of episode uuids to use as the previous episodes. If this is not provided,
            the most recent episodes by created_at date will be used.
        edge_types : dict[str, type[BaseModel]] | None
            Optional. A dictionary mapping edge type names to Pydantic models.
        edge_type_map : dict[tuple[str, str], list[str]] | None
            Optional. A mapping of (source_type, target_type) to allowed edge types.
        custom_extraction_instructions : str | None
            Optional. Custom extraction instructions string to be included in the extract entities and extract edges prompts.
            This allows for additional instructions or context to guide the extraction process.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate this episode with.
            If a string is provided and a saga with this name already exists in the group, the episode
            will be added to it. Otherwise, a new saga will be created. Sagas are connected to episodes
            via HAS_EPISODE edges, and consecutive episodes are linked via NEXT_EPISODE edges.
        saga_previous_episode_uuid : str | None
            Optional. UUID of the previous episode in the saga. If provided, skips the database
            query to find the most recent episode. Useful for efficiently adding multiple episodes
            to the same saga in sequence. The returned AddEpisodeResults.episode.uuid can be passed
            as this parameter for the next episode.
        identity_properties : dict[str, list[str]] | None
            Optional. Map entity type names to attribute names that identify entities.
            Graphiti extracts these attributes before node resolution.

        Returns
        -------
        AddEpisodeResults
            The episode and the nodes and edges that Graphiti added or updated.

        Notes
        -----
        This method performs several steps including node extraction, edge extraction,
        deduplication, and database updates. It also handles embedding generation
        and edge invalidation.

        It is recommended to run this method as a background process, such as in a queue.
        It's important that each episode is added sequentially and awaited before adding
        the next one. For web applications, consider using FastAPI's background tasks
        or a dedicated task queue like Celery for this purpose.

        Example using FastAPI background tasks:
            @app.post("/add_episode")
            async def add_episode_endpoint(episode_data: EpisodeData):
                background_tasks.add_task(graphiti.add_episode, **episode_data.model_dump())
                return {"message": "Episode processing started"}
        """
        start = time()
        now = utc_now()

        validate_entity_types(entity_types)
        validate_identity_properties(identity_properties, entity_types)
        validate_excluded_entity_types(excluded_entity_types, entity_types)

        # Resolve the driver and clients for this group without changing the shared driver.
        group_id, driver, clients = self._resolve_request_scope(group_id)

        await _validate_saga_scope(saga, group_id, driver)
        if saga is not None and saga_previous_episode_uuid is not None:
            await get_episode_by_uuid(driver, saga_previous_episode_uuid, group_id=group_id)

        if self._concurrent_ingestion_enabled(group_id):
            if uuid is not None:
                await get_episode_by_uuid(driver, uuid, group_id=group_id)
            if previous_episode_uuids is not None:
                await get_episodes_by_uuids(
                    driver, previous_episode_uuids, group_id=group_id, require_all=True
                )
            return await self._get_concurrent_ingestor().add_episode(
                name=name,
                episode_body=episode_body,
                source_description=source_description,
                reference_time=reference_time,
                source=source,
                group_id=group_id,
                uuid=uuid,
                entity_types=entity_types,
                excluded_entity_types=excluded_entity_types,
                previous_episode_uuids=previous_episode_uuids,
                edge_types=edge_types,
                edge_type_map=edge_type_map,
                custom_extraction_instructions=custom_extraction_instructions,
                saga=saga,
                saga_previous_episode_uuid=saga_previous_episode_uuid,
                identity_properties=identity_properties,
            )

        with self.tracer.start_span('add_episode') as span:
            try:
                # Retrieve previous episodes for context
                previous_episodes = (
                    await self.retrieve_episodes(
                        reference_time,
                        last_n=RELEVANT_SCHEMA_LIMIT,
                        group_ids=[group_id],
                        source=source,
                        driver=driver,
                    )
                    if previous_episode_uuids is None
                    else await get_episodes_by_uuids(
                        driver, previous_episode_uuids, group_id=group_id, require_all=True
                    )
                )

                if previous_episode_uuids is not None:
                    previous_episodes = _in_requested_uuid_order(
                        previous_episodes, previous_episode_uuids
                    )

                # Get or create episode
                episode = (
                    await get_episode_by_uuid(driver, uuid, group_id=group_id)
                    if uuid is not None
                    else EpisodicNode(
                        name=name,
                        group_id=group_id,
                        labels=[],
                        source=source,
                        content=episode_body,
                        source_description=source_description,
                        created_at=now,
                        valid_at=reference_time,
                    )
                )

                edge_type_map_default = default_edge_type_map(edge_types)

                # Extract and resolve nodes
                extracted_nodes, node_episode_index_map = await extract_nodes(
                    clients,
                    episode,
                    previous_episodes,
                    entity_types,
                    excluded_entity_types,
                    custom_extraction_instructions,
                )
                await classify_entity_subtypes(
                    clients,
                    extracted_nodes,
                    [episode],
                    node_episode_index_map,
                    entity_types,
                    custom_extraction_instructions,
                    excluded_entity_types=excluded_entity_types,
                )

                if identity_properties:
                    identity_nodes = [
                        node
                        for node in extracted_nodes
                        if identity_type_for_node(node, identity_properties, entity_types)
                        is not None
                    ]
                else:
                    identity_nodes = []
                if identity_nodes:
                    await extract_attributes_only_from_nodes(
                        clients,
                        identity_nodes,
                        episode,
                        previous_episodes,
                        entity_types,
                        validate_shape=False,
                    )

                nodes, uuid_map, _ = await resolve_extracted_nodes(
                    clients,
                    extracted_nodes,
                    episode,
                    previous_episodes,
                    entity_types,
                    identity_properties=identity_properties,
                )

                # Extract and resolve edges before node attribute extraction
                (
                    resolved_edges,
                    invalidated_edges,
                    new_edges,
                ) = await self._extract_and_resolve_edges(
                    episode,
                    extracted_nodes,
                    previous_episodes,
                    edge_type_map or edge_type_map_default,
                    group_id,
                    edge_types,
                    nodes,
                    uuid_map,
                    custom_extraction_instructions=custom_extraction_instructions,
                    entity_types=entity_types,
                    identity_properties=identity_properties,
                    clients=clients,
                )

                entity_edges = resolved_edges + invalidated_edges

                # Extract node attributes - only pass new edges for summary generation
                # to avoid duplicating facts that already exist in the graph
                hydrated_nodes = await extract_attributes_from_nodes(
                    clients,
                    nodes,
                    episode,
                    previous_episodes,
                    entity_types,
                    edges=new_edges,
                )

                # Process and save episode data (including saga association if provided)
                episodic_edges, episode = await self._process_episode_data(
                    episode,
                    hydrated_nodes,
                    entity_edges,
                    now,
                    group_id,
                    saga,
                    saga_previous_episode_uuid,
                    node_episode_index_map,
                    clients=clients,
                )

                end = time()

                # Add span attributes
                span.add_attributes(
                    {
                        'episode.uuid': episode.uuid,
                        'episode.source': source.value,
                        'episode.reference_time': reference_time.isoformat(),
                        'group_id': group_id,
                        'node.count': len(hydrated_nodes),
                        'edge.count': len(entity_edges),
                        'edge.invalidated_count': len(invalidated_edges),
                        'previous_episodes.count': len(previous_episodes),
                        'entity_types.count': len(entity_types) if entity_types else 0,
                        'edge_types.count': len(edge_types) if edge_types else 0,
                        'duration_ms': (end - start) * 1000,
                    }
                )

                logger.info(f'Completed add_episode in {(end - start) * 1000} ms')

                return AddEpisodeResults(
                    episode=episode,
                    episodic_edges=episodic_edges,
                    nodes=hydrated_nodes,
                    edges=entity_edges,
                    communities=[],
                    community_edges=[],
                )

            except Exception as e:
                span.set_status('error', str(e))
                span.record_exception(e)
                raise e

    async def add_episode_bulk(
        self,
        bulk_episodes: list[RawEpisode],
        entity_types: dict[str, type[BaseModel]] | None = None,
        excluded_entity_types: list[str] | None = None,
        edge_types: dict[str, type[BaseModel]] | None = None,
        edge_type_map: dict[tuple[str, str], list[str]] | None = None,
        strict_edge_types: bool = False,
        custom_extraction_instructions: str | None = None,
        saga: str | SagaNode | None = None,
        use_combined_extraction: bool = True,
        identity_properties: dict[str, list[str]] | None = None,
        *,
        group_id: str,
    ) -> AddBulkEpisodeResults:
        """
        Process multiple episodes in bulk and update the graph.

        This method extracts information from multiple episodes, creates nodes and edges,
        and updates the graph database accordingly, all in a single batch operation.

        Parameters
        ----------
        bulk_episodes : list[RawEpisode]
            A list of RawEpisode objects to be processed and added to the graph.
        group_id : str
            An id for the graph partition the episode is a part of.
        entity_types : dict[str, type[BaseModel]] | None
            Optional. A dictionary mapping entity type names to Pydantic models.
        excluded_entity_types : list[str] | None
            Optional. A list of entity type names to exclude from extraction.
        edge_types : dict[str, type[BaseModel]] | None
            Optional. A dictionary mapping edge type names to Pydantic models.
        edge_type_map : dict[tuple[str, str], list[str]] | None
            Optional. A mapping of (source_type, target_type) to allowed edge types.
        strict_edge_types : bool
            Optional. Whether to discard extracted edges that do not use one of the
            provided edge_types.
        custom_extraction_instructions : str | None
            Optional. Custom extraction instructions string to be included in the
            extract entities and extract edges prompts. This allows for additional
            instructions or context to guide the extraction process.
        saga : str | SagaNode | None
            Optional. Either a saga name (str) or a SagaNode object to associate all episodes with.
            If a string is provided and a saga with this name already exists in the group, the episodes
            will be added to it. Otherwise, a new saga will be created. Sagas are connected to episodes
            via HAS_EPISODE edges, and consecutive episodes are linked via NEXT_EPISODE edges.
        use_combined_extraction : bool
            If True, use one combined node-and-edge LLM call per episode. If False, use separate
            node and edge extraction.
        identity_properties : dict[str, list[str]] | None
            Optional. Map entity type names to attribute names that identify entities.
            Graphiti extracts these attributes before node resolution.

        Returns
        -------
        AddBulkEpisodeResults

        Notes
        -----
        This method performs several steps including:
        - Saving all episodes to the database
        - Retrieving previous episode context for each new episode
        - Extracting nodes and edges from all episodes
        - Generating embeddings for nodes and edges
        - Deduplicating nodes and edges
        - Saving nodes, episodic edges, and entity edges to the knowledge graph

        This bulk operation is designed for efficiency when processing multiple episodes
        at once. However, it's important to ensure that the bulk operation doesn't
        overwhelm system resources. Consider implementing rate limiting or chunking for
        very large batches of episodes.

        Edge invalidation and date extraction (``valid_at`` / ``invalid_at``) are
        performed in the bulk path as well: edges flow through ``extract_edges`` and
        ``resolve_extracted_edges`` just like in ``add_episode``, and any invalidated
        edges are persisted alongside the newly resolved ones.
        """
        if self.concurrent_ingestion is not None:
            concurrent_group_id, concurrent_driver, _ = self._resolve_request_scope(group_id)
            if self._concurrent_ingestion_enabled(concurrent_group_id):
                await _validate_saga_scope(saga, concurrent_group_id, concurrent_driver)
                validate_entity_types(entity_types)
                validate_identity_properties(identity_properties, entity_types)
                episode_uuids = [
                    episode.uuid for episode in bulk_episodes if episode.uuid is not None
                ]
                if episode_uuids:
                    await get_episodes_by_uuids(
                        concurrent_driver,
                        episode_uuids,
                        group_id=concurrent_group_id,
                        require_all=True,
                    )
                return await self._get_concurrent_ingestor().add_episode_bulk(
                    bulk_episodes=bulk_episodes,
                    group_id=concurrent_group_id,
                    entity_types=entity_types,
                    excluded_entity_types=excluded_entity_types,
                    edge_types=edge_types,
                    edge_type_map=edge_type_map,
                    strict_edge_types=strict_edge_types,
                    custom_extraction_instructions=custom_extraction_instructions,
                    saga=saga,
                    use_combined_extraction=use_combined_extraction,
                    identity_properties=identity_properties,
                )

        with self.tracer.start_span('add_episode_bulk') as bulk_span:
            bulk_span.add_attributes({'episode.count': len(bulk_episodes)})

            try:
                start = time()
                now = utc_now()
                validate_entity_types(entity_types)
                validate_identity_properties(identity_properties, entity_types)

                # Resolve a request-scoped driver/clients bundle rather than mutating
                # the shared ``self.driver``, so concurrent calls for different
                # group_ids cannot clobber each other's database target (issue #1676).
                group_id, driver, clients = self._resolve_request_scope(group_id)
                await _validate_saga_scope(saga, group_id, driver)

                edge_type_map_default = default_edge_type_map(edge_types)

                episodes = [
                    await get_episode_by_uuid(driver, episode.uuid, group_id=group_id)
                    if episode.uuid is not None
                    else EpisodicNode(
                        name=episode.name,
                        labels=[],
                        source=episode.source,
                        content=episode.content,
                        source_description=episode.source_description,
                        group_id=group_id,
                        created_at=now,
                        valid_at=episode.reference_time,
                    )
                    for episode in bulk_episodes
                ]

                # Save all episodes
                await add_nodes_and_edges_bulk(
                    driver=driver,
                    episodic_nodes=episodes,
                    episodic_edges=[],
                    entity_nodes=[],
                    entity_edges=[],
                    embedder=clients.embedder,
                )

                # Get previous episode context for each episode
                episode_context = await retrieve_previous_episodes_bulk(
                    driver, episodes, max_coroutines=self.max_coroutines
                )

                # Extract and dedupe nodes and edges
                (
                    nodes_by_episode,
                    uuid_map,
                    extracted_edges_bulk,
                ) = await self._extract_and_dedupe_nodes_bulk(
                    episode_context,
                    edge_type_map or edge_type_map_default,
                    edge_types,
                    entity_types,
                    excluded_entity_types,
                    strict_edge_types=strict_edge_types,
                    custom_extraction_instructions=custom_extraction_instructions,
                    use_combined_extraction=use_combined_extraction,
                    identity_properties=identity_properties,
                    clients=clients,
                )

                # Create Episodic Edges
                episodic_edges: list[EpisodicEdge] = []
                for episode_uuid, nodes in nodes_by_episode.items():
                    episodic_edges.extend(build_episodic_edges(nodes, episode_uuid, now))

                # Re-map edge pointers and dedupe edges
                extracted_edges_bulk_updated: list[list[EntityEdge]] = [
                    resolve_edge_pointers(edges, uuid_map) for edges in extracted_edges_bulk
                ]

                edges_by_episode = await dedupe_edges_bulk(
                    clients,
                    extracted_edges_bulk_updated,
                    episode_context,
                    edge_types or {},
                )

                # Resolve nodes and edges against the existing graph
                (
                    final_hydrated_nodes,
                    resolved_edges,
                    invalidated_edges,
                    final_uuid_map,
                ) = await self._resolve_nodes_and_edges_bulk(
                    nodes_by_episode,
                    edges_by_episode,
                    episode_context,
                    entity_types,
                    edge_types,
                    edge_type_map or edge_type_map_default,
                    episodes,
                    identity_properties=identity_properties,
                    clients=clients,
                    custom_extraction_instructions=custom_extraction_instructions,
                )

                # Resolved pointers for episodic edges
                resolved_episodic_edges = resolve_edge_pointers(episodic_edges, final_uuid_map)

                edges_to_save = coalesce_bulk_edge_updates(resolved_edges, invalidated_edges)
                for episode in episodes:
                    episode.entity_edges = [
                        edge.uuid for edge in edges_to_save if episode.uuid in edge.episodes
                    ]

                # save data to KG
                await add_nodes_and_edges_bulk(
                    driver,
                    episodes,
                    resolved_episodic_edges,
                    final_hydrated_nodes,
                    edges_to_save,
                    clients.embedder,
                )

                # Handle saga association if provided
                if saga is not None:
                    # Get or create saga node based on input type
                    if isinstance(saga, str):
                        # Anchor a newly minted saga to the earliest episode
                        # reference time in the bulk, so created_at reflects the
                        # episode window rather than the time this run started.
                        valid_ats = [ep.valid_at for ep in episodes if ep.valid_at is not None]
                        saga_created_at = min(valid_ats) if valid_ats else now
                        saga_node = await self._get_or_create_saga(
                            saga, group_id, saga_created_at, driver=driver
                        )
                    else:
                        saga_node = saga

                    # Sort episodes chronologically to splice NEXT_EPISODE chain in order
                    sorted_episodes = sort_saga_episodes(episodes)
                    await self._link_episodes_to_saga(
                        saga_node,
                        sorted_episodes,
                        group_id,
                        now,
                        driver,
                    )

                end = time()

                # Add span attributes
                bulk_span.add_attributes(
                    {
                        'group_id': group_id,
                        'node.count': len(final_hydrated_nodes),
                        'edge.count': len(edges_to_save),
                        'duration_ms': (end - start) * 1000,
                    }
                )

                logger.info(f'Completed add_episode_bulk in {(end - start) * 1000} ms')

                return AddBulkEpisodeResults(
                    episodes=episodes,
                    episodic_edges=resolved_episodic_edges,
                    nodes=final_hydrated_nodes,
                    edges=edges_to_save,
                    communities=[],
                    community_edges=[],
                )

            except Exception as e:
                bulk_span.set_status('error', str(e))
                bulk_span.record_exception(e)
                raise e

    @handle_multiple_group_ids
    async def build_communities(
        self, group_ids: list[str], driver: GraphDriver | None = None
    ) -> tuple[list[CommunityNode], list[CommunityEdge]]:
        """
        Use a community clustering algorithm to find communities of nodes. Create community nodes summarising
        the content of these communities.
        Parameters
        ----------
        group_ids : list[str]
            A non-empty list of group IDs for which to create communities.
        driver : GraphDriver | None
            The graph driver to use.
        """
        group_ids = require_group_ids(group_ids)
        if driver is None:
            driver = self.clients.driver

        # Clear existing communities (scoped: only the groups being rebuilt)
        await remove_communities(driver, group_ids=group_ids)

        # Prefer the resolved clients bundle (llm_runtime),
        # but honor an explicit driver override when provided.
        clients = self.clients
        if driver is not self.driver:
            clients = self.clients.model_copy(update={'driver': driver})
        community_nodes, community_edges = await build_communities(
            clients,
            group_ids,
            max_coroutines=self.max_coroutines,
        )

        await semaphore_gather(
            *[node.generate_name_embedding(clients.embedder) for node in community_nodes],
            max_coroutines=self.max_coroutines,
        )

        await semaphore_gather(
            *[driver.community_node_ops.save(driver, node) for node in community_nodes],
            max_coroutines=self.max_coroutines,
        )
        await semaphore_gather(
            *[driver.community_edge_ops.save(driver, edge) for edge in community_edges],
            max_coroutines=self.max_coroutines,
        )

        return community_nodes, community_edges

    @handle_multiple_group_ids
    async def search(
        self,
        query: str,
        *,
        group_ids: list[str],
        scope: SearchScope | str | Sequence[SearchScope | str] = SearchScope.edges,
        search_methods: Sequence[SearchMethod | str] | None = None,
        reranker: Reranker | str = Reranker.rrf,
        limit: int = DEFAULT_SEARCH_LIMIT,
        search_filters: SearchFilters | None = None,
        center_node_uuid: str | None = None,
        bfs_origin_node_uuids: list[str] | None = None,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
        bfs_max_depth: int = MAX_SEARCH_DEPTH,
        sim_min_score: float = DEFAULT_MIN_SCORE,
        reranker_min_score: float = 0,
        query_vector: list[float] | None = None,
        driver: GraphDriver | None = None,
    ) -> SearchResults:
        """Search the selected graph scopes with hybrid retrieval.

        Parameters
        ----------
        query : str
            The query string.
        group_ids : list[str]
            The graph partitions to search. Each group ID must be non-empty, and records saved with
            an empty group ID before version 1.0 must be moved to a named group before search can
            find them. On FalkorDB, each group ID selects the graph with that name.
        scope : SearchScope | str | Sequence[SearchScope | str], optional
            The scope or scopes to search. The default scope is ``edges``.
        search_methods : Sequence[SearchMethod | str] | None, optional
            The search methods to use. When omitted, Graphiti selects the methods for each scope.
        reranker : Reranker | str, optional
            The reranker to use for every selected scope.
        limit : int, optional
            The maximum number of results for each selected scope.
        search_filters : SearchFilters | None, optional
            Filters for the search.
        center_node_uuid : str | None, optional
            The center node UUID for the node-distance reranker.
        bfs_origin_node_uuids : list[str] | None, optional
            The node UUIDs that start breadth-first search.
        mmr_lambda : float, optional
            The MMR diversity value.
        bfs_max_depth : int, optional
            The maximum breadth-first search depth.
        sim_min_score : float, optional
            The minimum similarity score.
        reranker_min_score : float, optional
            The minimum score for reranked results.
        query_vector : list[float] | None, optional
            A query embedding to use instead of generating one.
        driver : GraphDriver | None, optional
            An internal driver override. The group-id decorator sets this for scoped calls.

        Returns
        -------
        SearchResults
            Search results for the selected scopes.

        """
        group_ids = require_group_ids(group_ids)
        config = build_search_config(
            scopes=[scope] if isinstance(scope, (SearchScope, str)) else scope,
            search_methods=search_methods,
            reranker=reranker,
            limit=limit,
            mmr_lambda=mmr_lambda,
            sim_min_score=sim_min_score,
            bfs_max_depth=bfs_max_depth,
            reranker_min_score=reranker_min_score,
            center_node_uuid=center_node_uuid,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
        )
        return await search(
            self.clients,
            query,
            group_ids=group_ids,
            config=config,
            search_filter=search_filters,
            center_node_uuid=center_node_uuid,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
            query_vector=query_vector,
            driver=driver,
        )

    async def get_nodes_and_edges_by_episode(
        self, episode_uuids: list[str], group_id: str
    ) -> SearchResults:
        """Get nodes and edges that episodes reference.

        Parameters
        ----------
        episode_uuids : list[str]
            The episode UUIDs.
        group_id : str
            The group that must contain the episode UUIDs. The method returns nodes and edges
            from this group.

        Raises
        ------
        NodeNotFoundError
            If an episode is not found in the selected group.
        """
        group_id, driver, _ = self._resolve_request_scope(group_id)

        episodes = await get_episodes_by_uuids(
            driver, episode_uuids, group_id=group_id, require_all=True
        )

        edges_list = await semaphore_gather(
            *[
                driver.entity_edge_ops.get_by_uuids(driver, episode.entity_edges, group_id=group_id)
                for episode in episodes
            ],
            max_coroutines=self.max_coroutines,
        )

        allowed_group_ids = {episode.group_id for episode in episodes}
        edges: list[EntityEdge] = [
            edge for lst in edges_list for edge in lst if edge.group_id in allowed_group_ids
        ]

        nodes = [
            node
            for node in await get_mentioned_nodes(driver, episodes)
            if node.group_id in allowed_group_ids
        ]

        return SearchResults(edges=edges, nodes=nodes)

    async def add_triplet(
        self,
        source_node: EntityNode,
        edge: EntityEdge,
        target_node: EntityNode,
        episode: EpisodicNode | None = None,
        identity_properties: dict[str, list[str]] | None = None,
    ) -> AddTripletResults:
        """Add a node-edge-node triplet and resolve nodes by configured identity properties.

        Pass ``identity_properties`` to match caller-provided node attributes against
        existing entities. The caller must supply these attributes on the nodes.
        """
        group_id = require_group_id(edge.group_id)
        require_group_id(source_node.group_id)
        require_group_id(target_node.group_id)
        if source_node.group_id != group_id or target_node.group_id != group_id:
            raise ValueError('triplet nodes and edge must belong to the same group')
        for value_name, value in (
            ('source node', source_node),
            ('target node', target_node),
            ('episode', episode),
        ):
            if value is not None:
                require_group_id(value.group_id)
            if value is not None and value.group_id != edge.group_id:
                raise ValueError(
                    f'{value_name} {value.uuid} does not belong to group {edge.group_id}'
                )
        group_id, driver, clients = self._resolve_request_scope(group_id)

        if edge.episodes:
            await get_episodes_by_uuids(driver, edge.episodes, group_id=group_id, require_all=True)

        if source_node.name_embedding is None:
            await source_node.generate_name_embedding(clients.embedder)
        if target_node.name_embedding is None:
            await target_node.generate_name_embedding(clients.embedder)
        if edge.fact_embedding is None:
            await edge.generate_embedding(clients.embedder)

        try:
            resolved_source = await driver.entity_node_ops.get_by_uuid(
                driver, source_node.uuid, group_id
            )
        except NodeNotFoundError:
            await _reject_uuid_in_another_group(driver, 'Entity', source_node.uuid, group_id)
            resolved_source_nodes, _, _ = await resolve_extracted_nodes(
                clients,
                [source_node],
                identity_properties=identity_properties or None,
            )
            resolved_source = resolved_source_nodes[0]
        if resolved_source.group_id != edge.group_id:
            raise NodeNotFoundError(source_node.uuid)

        try:
            resolved_target = await driver.entity_node_ops.get_by_uuid(
                driver, target_node.uuid, group_id
            )
        except NodeNotFoundError:
            await _reject_uuid_in_another_group(driver, 'Entity', target_node.uuid, group_id)
            resolved_target_nodes, _, _ = await resolve_extracted_nodes(
                clients,
                [target_node],
                identity_properties=identity_properties or None,
            )
            resolved_target = resolved_target_nodes[0]
        if resolved_target.group_id != edge.group_id:
            raise NodeNotFoundError(target_node.uuid)

        same_entity = resolved_source.uuid == resolved_target.uuid
        nodes = [resolved_source, resolved_target]

        # Merge user-provided properties from original nodes into resolved nodes (excluding uuid)
        if same_entity:
            # Both lookups return snapshots of the same stored node. Merge the
            # snapshots first, then apply caller updates in source-then-target
            # order so a stale snapshot cannot overwrite either update.
            resolved_source.attributes.update(resolved_target.attributes)
            resolved_source.attributes.update(source_node.attributes)
            resolved_source.attributes.update(target_node.attributes)
        else:
            if source_node.attributes:
                resolved_source.attributes.update(source_node.attributes)
            if target_node.attributes:
                resolved_target.attributes.update(target_node.attributes)

        # Update summary if provided by user (non-empty string)
        if source_node.summary:
            resolved_source.summary = source_node.summary
        if target_node.summary:
            resolved_target.summary = target_node.summary

        # Update labels (merge with existing)
        if source_node.labels:
            resolved_source.labels = list(set(resolved_source.labels) | set(source_node.labels))
        if target_node.labels:
            resolved_target.labels = list(set(resolved_target.labels) | set(target_node.labels))

        if same_entity:
            # Both endpoints resolve to the same entity. Persisting both node
            # objects would make the second full-property-map write overwrite
            # fields merged into the first one.
            if target_node.summary:
                resolved_source.summary = resolved_target.summary
            resolved_source.labels = list(set(resolved_source.labels) | set(resolved_target.labels))
            nodes = [resolved_source]

        edge.source_node_uuid = resolved_source.uuid
        edge.target_node_uuid = resolved_target.uuid

        # Check if an edge with this UUID already exists with different source/target nodes.
        # If so, generate a new UUID to create a new edge instead of overwriting.
        try:
            # Check for a UUID collision within the edge's group.
            existing_edge = await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid, group_id)
        except EdgeNotFoundError:
            # Edge doesn't exist yet, proceed normally
            pass
        else:
            if existing_edge.group_id != edge.group_id:
                raise EdgeNotFoundError(edge.uuid)
            # Edge exists - check if source/target nodes match
            if (
                existing_edge.source_node_uuid != edge.source_node_uuid
                or existing_edge.target_node_uuid != edge.target_node_uuid
            ):
                # Source/target mismatch - generate new UUID to create a new edge
                old_uuid = edge.uuid
                edge.uuid = str(uuid4())
                logger.info(
                    f'Edge UUID {old_uuid} already exists with different source/target nodes. '
                    f'Generated new UUID {edge.uuid} to avoid overwriting.'
                )

        edge_candidates = await gather_edge_candidates(
            clients,
            [edge],
            group_id_filter=True,
            use_semaphore_gather=False,
        )
        related_edges, existing_edges = edge_candidates[0]

        dedupe_episode = (
            episode
            if episode is not None
            else EpisodicNode(
                name='',
                source=EpisodeType.text,
                source_description='',
                content='',
                valid_at=edge.valid_at or utc_now(),
                entity_edges=[],
                group_id=edge.group_id,
            )
        )
        resolved_edge, invalidated_edges, _ = await resolve_extracted_edge(
            clients,
            edge,
            related_edges,
            existing_edges,
            dedupe_episode,
            None,
        )

        edges: list[EntityEdge] = [resolved_edge] + invalidated_edges
        if any(candidate.group_id != edge.group_id for candidate in edges):
            raise ValueError('triplet resolution crossed the requested group boundary')

        await create_entity_edge_embeddings(clients.embedder, edges)
        await create_entity_node_embeddings(clients.embedder, nodes)

        await add_nodes_and_edges_bulk(driver, [], [], nodes, edges, clients.embedder)
        return AddTripletResults(edges=edges, nodes=nodes)

    async def remove_episode(self, episode_uuid: str, group_id: str):
        """Remove an episode and its related nodes and edges.

        Parameters
        ----------
        episode_uuid : str
            The episode UUID.
        group_id : str
            The group that must contain the episode. The method changes or deletes data in this
            group.

        Raises
        ------
        NodeNotFoundError
            If the episode is not found in the selected group.
        """
        group_id, driver, clients = self._resolve_request_scope(group_id)

        # Find the episode to be deleted
        episode = await get_episode_by_uuid(driver, episode_uuid, group_id=group_id)
        group_id = episode.group_id

        # Find nodes mentioned by the episode
        nodes = [
            node
            for node in await get_mentioned_nodes(driver, [episode])
            if node.group_id == group_id
        ]
        # We should delete all nodes that are only mentioned in the deleted episode
        nodes_to_delete: list[EntityNode] = []
        for node in nodes:
            episode_count = await driver.entity_node_ops.get_episode_mention_count(
                driver, node.uuid, group_id
            )
            if episode_count == 1:
                nodes_to_delete.append(node)

        # add_episode may write to the group while this method runs. Each of the next two
        # statements reads again what it changes, so a fact that another episode now supports,
        # and an entity that another episode now mentions, are kept (#2159).

        # Keep the facts that other episodes also support.
        await driver.entity_edge_ops.remove_episode_from_edges(
            driver, episode.entity_edges, episode.uuid, group_id
        )
        deleted_node_uuids = set(
            await driver.entity_node_ops.delete_mentioned_only_by(
                driver, [node.uuid for node in nodes_to_delete], episode.uuid, group_id
            )
        )
        surviving_nodes = [node for node in nodes if node.uuid not in deleted_node_uuids]
        await driver.episode_node_ops.delete(driver, episode)

        async def rebuild_node_summary(node: EntityNode) -> None:
            old_summary = node.summary
            try:
                episodes = await driver.episode_node_ops.get_by_entity_node_uuid(
                    driver, node.uuid, group_id
                )
                remaining_episodes = sorted(
                    [
                        remaining
                        for remaining in episodes
                        if remaining.uuid != episode.uuid and remaining.group_id == group_id
                    ],
                    key=lambda remaining: remaining.valid_at or remaining.created_at,
                )
                node.summary = ''
                for batch_start in range(0, len(remaining_episodes), SUMMARY_REBUILD_BATCH_SIZE):
                    episode_batch = remaining_episodes[
                        batch_start : batch_start + SUMMARY_REBUILD_BATCH_SIZE
                    ]
                    await _extract_entity_summaries_batch(
                        clients,
                        [node],
                        episode_batch,
                        previous_episodes=None,
                        edges_by_node={},
                        skip_fact_appending=True,
                    )
                if not node.summary.strip() and old_summary:
                    # The rebuild prompt permits the model to skip an entity with
                    # no existing summary, and the summary was just cleared, so a
                    # skipped or unknown-named entity would be saved with an empty
                    # summary. Recover deterministically from the entity's
                    # remaining facts instead: edges the removed episode solely
                    # supported are already deleted at this point, so this is the
                    # same raw fact-append shape ingestion uses for short
                    # summaries, with no extra model call. Reconstruct only from
                    # facts that are still true: invalid_at is the fact's
                    # real-world end, while expired_at only records when Graphiti
                    # learned of that end and can already be set for a fact that
                    # ends in the future. Filtering on invalid_at therefore drops
                    # superseded facts without discarding future-ending facts.
                    # Survivors are ordered by valid_at, with created_at and uuid
                    # as tiebreakers, so character truncation is consistent across
                    # backends. With no current facts, store an empty summary
                    # rather than reintroducing information from the removed episode.
                    remaining_edges = await driver.entity_edge_ops.get_by_node_uuid(
                        driver, node.uuid, group_id
                    )
                    reference_time = utc_now()
                    current_edges = sorted(
                        (
                            edge
                            for edge in remaining_edges
                            if edge.group_id == group_id
                            and edge.fact
                            and (
                                (valid_at := ensure_utc(edge.valid_at)) is None
                                or valid_at <= reference_time
                            )
                            and (
                                edge.invalid_at is None
                                or (
                                    (invalid_at := ensure_utc(edge.invalid_at)) is not None
                                    and invalid_at > reference_time
                                )
                            )
                        ),
                        key=lambda edge: (
                            ensure_utc(edge.valid_at or edge.created_at) or reference_time,
                            edge.uuid,
                        ),
                    )
                    fact_summary = '\n'.join(edge.fact for edge in current_edges)
                    if fact_summary.strip():
                        node.summary = truncate_at_sentence(fact_summary, MAX_SUMMARY_CHARS)
                        logger.warning(
                            'Summary rebuild for entity %s after removal of episode %s returned '
                            'no summary; reconstructed it from %d remaining facts',
                            node.uuid,
                            episode.uuid,
                            len(current_edges),
                        )
                    else:
                        node.summary = ''
                        logger.warning(
                            'Summary rebuild for entity %s after removal of episode %s returned '
                            'no summary and the entity has no current facts; clearing the summary',
                            node.uuid,
                            episode.uuid,
                        )
                # A concurrent add may have changed other fields since we read this node.
                await driver.entity_node_ops.update_summary(
                    driver, node.uuid, group_id, node.summary
                )
            except Exception:
                node.summary = old_summary
                logger.exception(
                    'Failed to rebuild the summary of entity %s after removal of episode %s',
                    node.uuid,
                    episode.uuid,
                )

        await semaphore_gather(
            *[rebuild_node_summary(node) for node in surviving_nodes],
            max_coroutines=self.max_coroutines,
        )
