"""Queue service for managing episode processing."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import openai
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.nodes import EpisodeType
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def _is_transient_error(exception: BaseException) -> bool:
    pending = [exception]
    visited: set[int] = set()

    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))

        if isinstance(
            current,
            (
                RateLimitError,
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.APITimeoutError,
            ),
        ):
            return True

        status_codes = [
            getattr(current, 'status_code', None),
            getattr(current, 'code', None),
        ]
        response = getattr(current, 'response', None)
        if response is not None:
            status_codes.append(getattr(response, 'status_code', None))
        if any(
            isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600)
            for status_code in status_codes
        ):
            return True

        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)

    return False


class QueueService:
    """Service for managing sequential episode processing queues by group_id."""

    def __init__(
        self, max_retries: int = 3, retry_base_delay: float = 10.0, retry_max_delay: float = 120.0
    ):
        """Initialize the queue service."""
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        # Dictionary to store queues for each group_id
        self._episode_queues: dict[str, asyncio.Queue[Callable[[], Awaitable[None]]]] = {}
        # Dictionary to track if a worker is running for each group_id
        self._queue_workers: dict[str, bool] = {}
        # Store the graphiti client after initialization
        self._graphiti_client: Graphiti | None = None

    async def add_episode_task(
        self, group_id: str, process_func: Callable[[], Awaitable[None]]
    ) -> None:
        """Add an episode processing task to the queue.

        Args:
            group_id: The group ID for the episode
            process_func: The async function to process the episode

        """
        # Initialize queue for this group_id if it doesn't exist
        if group_id not in self._episode_queues:
            self._episode_queues[group_id] = asyncio.Queue()

        # Add the episode processing function to the queue
        await self._episode_queues[group_id].put(process_func)

        # Start a worker for this queue if one isn't already running. Set the flag
        # before the task starts: a call that arrives before the new worker runs
        # must see it, or the group gets a second worker and loses its order.
        if not self._queue_workers.get(group_id, False):
            self._queue_workers[group_id] = True
            asyncio.create_task(self._process_episode_queue(group_id))

    async def _process_episode_queue(self, group_id: str) -> None:
        """Process episodes for a specific group_id sequentially.

        This function runs as a long-lived task that processes episodes
        from the queue one at a time.
        """
        logger.info(f'Starting episode queue worker for group_id: {group_id}')

        try:
            while True:
                # Get the next episode processing function from the queue
                # This will wait if the queue is empty
                process_func = await self._episode_queues[group_id].get()

                try:
                    retries = 0
                    while True:
                        try:
                            await process_func()
                        except Exception as e:
                            if _is_transient_error(e) and retries < self.max_retries:
                                delay = min(
                                    self.retry_base_delay * 3**retries, self.retry_max_delay
                                )
                                logger.warning(
                                    'Retrying queued episode for group_id %s on attempt %d '
                                    'after %.2f seconds (%s)',
                                    group_id,
                                    retries + 2,
                                    delay,
                                    type(e).__name__,
                                )
                                await asyncio.sleep(delay)
                                retries += 1
                                continue

                            logger.error(
                                'Dropped queued episode for group_id %s after %d attempts (%s)',
                                group_id,
                                retries + 1,
                                type(e).__name__,
                            )
                        break
                finally:
                    # Mark the task as done regardless of success/failure
                    self._episode_queues[group_id].task_done()
        except asyncio.CancelledError:
            logger.info(f'Episode queue worker for group_id {group_id} was cancelled')
        except Exception as e:
            logger.error(f'Unexpected error in queue worker for group_id {group_id}: {str(e)}')
        finally:
            self._queue_workers[group_id] = False
            logger.info(f'Stopped episode queue worker for group_id: {group_id}')

    def initialize(self, graphiti_client: Graphiti) -> None:
        """Initialize the queue service with a graphiti client.

        Args:
            graphiti_client: The graphiti client instance to use for processing episodes
        """
        self._graphiti_client = graphiti_client
        logger.info('Queue service initialized with graphiti client')

    async def add_episode(
        self,
        group_id: str,
        name: str,
        content: str,
        source_description: str,
        episode_type: EpisodeType,
        entity_types: dict[str, type[BaseModel]] | None,
        uuid: str | None,
        reference_time: datetime | None = None,
        edge_types: dict[str, type[BaseModel]] | None = None,
        edge_type_map: dict[tuple[str, str], list[str]] | None = None,
        excluded_entity_types: list[str] | None = None,
        previous_episode_uuids: list[str] | None = None,
        custom_extraction_instructions: str | None = None,
        saga: str | None = None,
        saga_previous_episode_uuid: str | None = None,
    ) -> None:
        """Add an episode for processing.

        Args:
            group_id: The group ID for the episode
            name: Name of the episode
            content: Episode content
            source_description: Description of the episode source
            episode_type: Type of the episode
            entity_types: Entity types for extraction
            uuid: Episode UUID
            reference_time: Event occurrence time for the episode. Defaults to
                the current UTC time when not provided (bi-temporal model).
            edge_types: Optional mapping of edge (fact) type name to Pydantic model
            edge_type_map: Optional mapping of (source, target) entity type pairs to
                allowed edge type names
            excluded_entity_types: Optional list of entity type names to exclude
                from extraction
            previous_episode_uuids: Optional explicit list of prior episode UUIDs to
                use as context (overrides automatic retrieval)
            custom_extraction_instructions: Optional extra natural-language
                instructions for the extraction LLM
            saga: Optional saga name/id to attach this episode to
            saga_previous_episode_uuid: Optional UUID of the prior episode in the saga

        """
        graphiti_client = self._graphiti_client
        if graphiti_client is None:
            raise RuntimeError('Queue service not initialized. Call initialize() first.')

        effective_reference_time = reference_time or datetime.now(UTC)

        async def process_episode():
            """Process the episode using the graphiti client."""
            try:
                logger.info(f'Processing episode {uuid} for group {group_id}')

                # Process the episode using the graphiti client
                await graphiti_client.add_episode(
                    name=name,
                    episode_body=content,
                    source_description=source_description,
                    source=episode_type,
                    group_id=group_id,
                    reference_time=effective_reference_time,
                    entity_types=entity_types,
                    edge_types=edge_types,
                    edge_type_map=edge_type_map,
                    excluded_entity_types=excluded_entity_types,
                    previous_episode_uuids=previous_episode_uuids,
                    custom_extraction_instructions=custom_extraction_instructions,
                    saga=saga,
                    saga_previous_episode_uuid=saga_previous_episode_uuid,
                    uuid=uuid,
                )

                logger.info(f'Successfully processed episode {uuid} for group {group_id}')

            except Exception as e:
                logger.error(f'Failed to process episode {uuid} for group {group_id}: {str(e)}')
                raise

        # Use the existing add_episode_task method to queue the processing
        await self.add_episode_task(group_id, process_episode)
