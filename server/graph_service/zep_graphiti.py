from typing import Annotated

from fastapi import Depends, HTTPException
from graphiti_core import Graphiti  # type: ignore
from graphiti_core.driver.driver import GraphDriver  # type: ignore
from graphiti_core.driver.neo4j_driver import Neo4jDriver  # type: ignore
from graphiti_core.edges import EntityEdge  # type: ignore
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.llm_client import (  # type: ignore
    LLMConfig,
    LLMRuntime,
    LLMTransport,
    OpenAIClient,
)
from graphiti_core.llm_client.openai_base_client import DEFAULT_MODEL  # type: ignore
from graphiti_core.nodes import EntityNode  # type: ignore

from graph_service.config import ZepEnvDep
from graph_service.dto import FactResult


class ZepGraphiti(Graphiti):
    def __init__(
        self,
        graph_driver: GraphDriver,
        **kwargs,
    ):
        super().__init__(graph_driver=graph_driver, **kwargs)  # type: ignore

    async def save_entity_node(self, name: str, uuid: str, group_id: str, summary: str = ''):
        new_node = EntityNode(
            name=name,
            uuid=uuid,
            group_id=group_id,
            summary=summary,
        )
        await new_node.generate_name_embedding(self.embedder)
        return await self.nodes.entity.save(new_node)

    async def get_entity_edge(self, uuid: str, group_id: str):
        try:
            edge = await self.edges.entity.get_by_uuid(uuid, group_id)
            return edge
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_group(self, group_id: str):
        await self.edges.entity.delete_by_group_id(group_id)
        await self.nodes.entity.delete_by_group_id(group_id)
        await self.nodes.episode.delete_by_group_id(group_id)

    async def delete_entity_edge(self, uuid: str, group_id: str):
        try:
            edge = await self.edges.entity.get_by_uuid(uuid, group_id)
            await self.edges.entity.delete(edge)
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_episodic_node(self, uuid: str, group_id: str):
        try:
            episode = await self.nodes.episode.get_by_uuid(uuid, group_id)
            await self.nodes.episode.delete(episode)
        except NodeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e


def _create_llm_runtime(settings: ZepEnvDep) -> LLMRuntime:
    """Create the OpenAI runtime from the service settings."""
    llm_client = OpenAIClient(
        config=LLMConfig(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.model_name,
        )
    )
    return LLMRuntime(model=LLMTransport(llm_client).model(settings.model_name or DEFAULT_MODEL))


def _create_graphiti_client(settings: ZepEnvDep) -> ZepGraphiti:
    """Create a ZepGraphiti client based on the configured database backend."""
    if settings.db_backend == 'falkordb':
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        driver = FalkorDriver(  # type: ignore
            host=settings.falkordb_host or 'localhost',  # type: ignore
            port=settings.falkordb_port or 6379,  # type: ignore
            database=settings.falkordb_database or 'default_db',  # type: ignore
        )
        return ZepGraphiti(graph_driver=driver, llm_runtime=_create_llm_runtime(settings))  # type: ignore
    else:
        # Validate Neo4j settings are present
        if not settings.neo4j_uri or not settings.neo4j_user or not settings.neo4j_password:
            raise ValueError(
                'Neo4j configuration (neo4j_uri, neo4j_user, neo4j_password) is required '
                "when db_backend is 'neo4j'"
            )
        return ZepGraphiti(
            graph_driver=Neo4jDriver(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=settings.neo4j_password,
            ),
            llm_runtime=_create_llm_runtime(settings),
        )


async def get_graphiti(settings: ZepEnvDep):
    client = _create_graphiti_client(settings)

    try:
        yield client
    finally:
        await client.close()


async def initialize_graphiti(settings: ZepEnvDep):
    client = _create_graphiti_client(settings)
    try:
        await client.build_indices_and_constraints()
    finally:
        await client.close()


def get_fact_result_from_edge(edge: EntityEdge):
    return FactResult(
        uuid=edge.uuid,
        name=edge.name,
        fact=edge.fact,
        valid_at=edge.valid_at,
        invalid_at=edge.invalid_at,
        created_at=edge.created_at,
        expired_at=edge.expired_at,
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
        episodes=edge.episodes or [],
    )


ZepGraphitiDep = Annotated[ZepGraphiti, Depends(get_graphiti)]
