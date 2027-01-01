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

from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel

from graphiti_core.nodes import EpisodicNode, SagaNode
from graphiti_core.utils.datetime_utils import ensure_utc


class SagaLink(BaseModel):
    """The saga records that the commit writes for one episode."""

    saga_uuid: str
    episode_uuid: str
    previous_episode_uuid: str | None = None
    next_episode_uuid: str | None = None
    has_episode_edge_uuid: str
    next_episode_edge_uuid: str | None = None
    to_next_episode_edge_uuid: str | None = None
    replaced_next_episode_target_uuid: str | None = None
    created_at: datetime


def _validate_saga_group(saga: str | SagaNode | None, group_id: str) -> None:
    if isinstance(saga, SagaNode) and saga.group_id != group_id:
        raise ValueError(f'saga {saga.uuid} does not belong to group {group_id}')


def sort_saga_episodes(episodes: Sequence[EpisodicNode]) -> list[EpisodicNode]:
    """Return episodes ordered by (valid_at, created_at), preserving input order on ties."""
    epoch = datetime.min.replace(tzinfo=UTC)
    return sorted(
        episodes,
        key=lambda episode: (
            ensure_utc(episode.valid_at) or epoch,
            ensure_utc(episode.created_at) or epoch,
        ),
    )


async def plan_saga_links(
    saga_uuid: str,
    episodes: Sequence[EpisodicNode],
    now: datetime,
    *,
    find_previous: Callable[[EpisodicNode, list[str]], Awaitable[str | None]],
    find_next: Callable[[EpisodicNode, list[str]], Awaitable[str | None]],
    find_next_after: Callable[[str, list[str]], Awaitable[str | None]],
    explicit_previous_episode_uuid: str | None = None,
    is_new_saga: bool = False,
) -> list[SagaLink]:
    """Build chronological SagaLink records for one or more sorted episodes.

    Existing episodes partition the saga timeline into gaps ``(pred, succ)``. Because
    ``episodes`` is already sorted monotonically by ``(valid_at, created_at)``, their
    gaps are monotonically non-decreasing: any contiguous run sharing a gap splices
    as ``pred -> run[0] -> ... -> run[-1] -> succ`` while removing the replaced
    ``pred -> succ`` bridging edge.
    """
    if not episodes:
        return []

    exclude_uuids = [episode.uuid for episode in episodes]
    runs: list[tuple[str | None, str | None, list[EpisodicNode]]] = []

    if is_new_saga:
        runs.append((explicit_previous_episode_uuid, None, list(episodes)))
    elif explicit_previous_episode_uuid is not None:
        successor_uuid = await find_next_after(explicit_previous_episode_uuid, exclude_uuids)
        runs.append((explicit_previous_episode_uuid, successor_uuid, list(episodes)))
    else:
        gaps: dict[int, tuple[str | None, str | None]] = {}

        async def gap_for(index: int) -> tuple[str | None, str | None]:
            if index not in gaps:
                episode = episodes[index]
                previous_uuid = await find_previous(episode, exclude_uuids)
                next_uuid = await find_next(episode, exclude_uuids)
                gaps[index] = (previous_uuid, next_uuid)
            return gaps[index]

        async def resolve_range(lo: int, hi: int) -> None:
            gap_lo = await gap_for(lo)
            if lo == hi:
                return
            gap_hi = await gap_for(hi)
            if gap_lo == gap_hi:
                for idx in range(lo + 1, hi):
                    gaps[idx] = gap_lo
                return
            if hi - lo == 1:
                return
            mid = (lo + hi) // 2
            await resolve_range(lo, mid)
            await resolve_range(mid, hi)

        await resolve_range(0, len(episodes) - 1)

        for idx, episode in enumerate(episodes):
            pred_uuid, succ_uuid = gaps[idx]
            if runs and runs[-1][0] == pred_uuid and runs[-1][1] == succ_uuid:
                runs[-1][2].append(episode)
            else:
                runs.append((pred_uuid, succ_uuid, [episode]))

    links: list[SagaLink] = []
    for pred_uuid, succ_uuid, run_episodes in runs:
        prev_uuid = pred_uuid
        for idx, episode in enumerate(run_episodes):
            is_first_in_run = idx == 0
            is_last_in_run = idx == len(run_episodes) - 1
            next_uuid = succ_uuid if is_last_in_run else None
            replaced_target = (
                succ_uuid
                if (is_first_in_run and pred_uuid is not None and succ_uuid is not None)
                else None
            )
            links.append(
                SagaLink(
                    saga_uuid=saga_uuid,
                    episode_uuid=episode.uuid,
                    previous_episode_uuid=prev_uuid,
                    next_episode_uuid=next_uuid,
                    has_episode_edge_uuid=str(uuid4()),
                    next_episode_edge_uuid=str(uuid4()) if prev_uuid is not None else None,
                    to_next_episode_edge_uuid=str(uuid4()) if next_uuid is not None else None,
                    replaced_next_episode_target_uuid=replaced_target,
                    created_at=now,
                )
            )
            prev_uuid = episode.uuid
    return links


def update_saga_endpoints(saga_node: SagaNode, links: Sequence[SagaLink]) -> None:
    """Update first_episode_uuid and last_episode_uuid only when links extend the range."""
    if not links:
        return
    if saga_node.first_episode_uuid is None or links[0].previous_episode_uuid is None:
        saga_node.first_episode_uuid = links[0].episode_uuid
    if links[-1].next_episode_uuid is None:
        saga_node.last_episode_uuid = links[-1].episode_uuid
    elif saga_node.last_episode_uuid is None:
        saga_node.last_episode_uuid = links[-1].next_episode_uuid
