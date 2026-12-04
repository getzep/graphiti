import logging

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import CommunityEdge
from graphiti_core.graphiti_types import GraphitiClients, generate_prompt_response
from graphiti_core.helpers import semaphore_gather
from graphiti_core.nodes import CommunityNode, EntityNode
from graphiti_core.prompts.summarize_nodes import Summary, SummaryDescription
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.edge_operations import build_community_edges
from graphiti_core.utils.text_utils import MAX_SUMMARY_CHARS, truncate_at_sentence

MAX_COMMUNITY_BUILD_CONCURRENCY = 10

logger = logging.getLogger(__name__)


async def get_community_clusters(
    driver: GraphDriver,
    group_ids: list[str] | None,
    max_coroutines: int | None = None,
) -> list[list[EntityNode]]:
    return await driver.graph_ops.get_community_clusters(driver, group_ids, max_coroutines)


async def summarize_pair(
    clients: GraphitiClients,
    summary_pair: tuple[str, str],
) -> str:
    """Summarize a pair of node summaries."""
    # Prepare context for LLM
    context = {
        'node_summaries': [{'summary': summary} for summary in summary_pair],
    }

    llm_response = await generate_prompt_response(
        clients.llm_client,
        'summarize_nodes.summarize_pair',
        context,
        clients=clients,
        response_model=Summary,
    )

    pair_summary = llm_response.get('summary', '')

    return truncate_at_sentence(pair_summary, MAX_SUMMARY_CHARS)


async def generate_summary_description(
    clients: GraphitiClients,
    summary: str,
) -> str:
    """Generate a description for a community summary."""
    context = {
        'summary': summary,
    }

    llm_response = await generate_prompt_response(
        clients.llm_client,
        'summarize_nodes.summary_description',
        context,
        clients=clients,
        response_model=SummaryDescription,
    )

    description = llm_response.get('description', '')

    return description


async def build_community(
    clients: GraphitiClients,
    community_cluster: list[EntityNode],
    *,
    max_coroutines: int | None = None,
) -> tuple[CommunityNode, list[CommunityEdge]]:
    """Build one community from its nodes."""
    summaries = [entity.summary for entity in community_cluster]
    length = len(summaries)
    while length > 1:
        odd_one_out: str | None = None
        if length % 2 == 1:
            odd_one_out = summaries.pop()
            length -= 1
        new_summaries: list[str] = list(
            await semaphore_gather(
                *[
                    summarize_pair(
                        clients,
                        (str(left_summary), str(right_summary)),
                    )
                    for left_summary, right_summary in zip(
                        summaries[: int(length / 2)], summaries[int(length / 2) :], strict=False
                    )
                ],
                max_coroutines=max_coroutines,
            )
        )
        if odd_one_out is not None:
            new_summaries.append(odd_one_out)
        summaries = new_summaries
        length = len(summaries)

    summary = truncate_at_sentence(summaries[0], MAX_SUMMARY_CHARS)
    name = await generate_summary_description(clients, summary)
    now = utc_now()
    community_node = CommunityNode(
        name=name,
        group_id=community_cluster[0].group_id,
        labels=['Community'],
        created_at=now,
        summary=summary,
    )
    community_edges = build_community_edges(community_cluster, community_node, now)

    logger.debug(f'Built community {community_node.uuid} with {len(community_edges)} edges')

    return community_node, community_edges


async def build_communities(
    clients: GraphitiClients,
    group_ids: list[str] | None,
    *,
    max_coroutines: int | None = None,
) -> tuple[list[CommunityNode], list[CommunityEdge]]:
    """Build communities for the requested groups."""
    community_clusters = await get_community_clusters(
        clients.driver, group_ids, max_coroutines=max_coroutines
    )

    # A nonzero `max_coroutines` value overrides `MAX_COMMUNITY_BUILD_CONCURRENCY`.
    communities: list[tuple[CommunityNode, list[CommunityEdge]]] = list(
        await semaphore_gather(
            *[
                build_community(
                    clients,
                    cluster,
                    max_coroutines=max_coroutines,
                )
                for cluster in community_clusters
            ],
            max_coroutines=max_coroutines or MAX_COMMUNITY_BUILD_CONCURRENCY,
        )
    )

    community_nodes: list[CommunityNode] = []
    community_edges: list[CommunityEdge] = []
    for community in communities:
        community_nodes.append(community[0])
        community_edges.extend(community[1])

    return community_nodes, community_edges


async def remove_communities(driver: GraphDriver, group_ids: list[str] | None = None):
    return await driver.graph_ops.remove_communities(driver, group_ids)
