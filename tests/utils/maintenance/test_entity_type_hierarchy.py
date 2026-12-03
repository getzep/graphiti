from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.maintenance import entity_type_hierarchy as hierarchy
from graphiti_core.utils.maintenance import node_operations
from graphiti_core.utils.maintenance.dedup_helpers import (
    _identity_key_for_node,
    _identity_type_for_node,
    _promote_resolved_node,
)
from graphiti_core.utils.maintenance.node_operations import (
    _build_entity_types_context,
    _entity_type_for_node,
    _get_entity_type_description,
)
from tests.llm_runtime_helpers import make_llm_runtime


def _entity_type(name: str, parent: str | None = None, description: str | None = None):
    model = create_model(name)
    setattr(model, hierarchy.PARENT_ENTITY_TYPE_ATTR, parent)
    model.__doc__ = description
    return model


def _entity_types() -> dict[str, type[BaseModel]]:
    return {
        'Person': _entity_type('Person', description='A person.'),
        'Employee': _entity_type('Employee', 'Person', 'An employee.'),
        'Contractor': _entity_type('Contractor', 'Person', 'A contractor.'),
        'Organization': _entity_type('Organization', description='An organization.'),
    }


def _episode(content: str = 'Mira joined the team.') -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='hierarchy-test',
        source=EpisodeType.text,
        source_description='test',
        content=content,
        valid_at=datetime.now(UTC),
    )


def _clients() -> GraphitiClients:
    return GraphitiClients.model_construct(
        llm_runtime=make_llm_runtime(object()),
        max_coroutines=2,
    )


def test_entity_hierarchy_helpers_select_the_most_specific_type():
    entity_types = _entity_types()

    assert hierarchy.parent_entity_type(entity_types['Employee']) == 'Person'
    assert hierarchy.entity_type_depth('Employee', entity_types) == 1
    assert (
        hierarchy.most_specific_entity_type_name(['Entity', 'Person', 'Employee'], entity_types)
        == 'Employee'
    )
    assert hierarchy.top_level_entity_types(entity_types) == {
        'Person': entity_types['Person'],
        'Organization': entity_types['Organization'],
    }
    assert hierarchy.build_entity_type_hierarchy(entity_types) == {
        'Person': ['Contractor', 'Employee'],
    }


def test_entity_type_context_lists_only_top_level_types():
    names = [item['entity_type_name'] for item in _build_entity_types_context(_entity_types())]

    assert names == ['Entity', 'Person', 'Organization']


def test_attribute_identity_and_dedup_use_the_most_specific_type():
    entity_types = _entity_types()
    person = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Person'])
    employee = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )

    response_model = _entity_type_for_node(employee, entity_types)
    assert response_model is not None
    assert issubclass(response_model, entity_types['Employee'])
    assert _get_entity_type_description(employee.labels, entity_types) == 'An employee.'
    assert (
        _identity_type_for_node(
            employee,
            {'Person': ['name'], 'Employee': ['name']},
            entity_types,
        )
        == 'Employee'
    )

    resolved = _promote_resolved_node(employee, person, entity_types)
    assert resolved.labels == ['Entity', 'Person', 'Employee']


def test_promote_resolved_node_allows_equal_depth_label_supersets():
    entity_types = _entity_types()
    resolved = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )
    extracted = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee', 'Contractor'],
    )

    promoted = _promote_resolved_node(extracted, resolved, entity_types)

    assert promoted.labels == ['Entity', 'Person', 'Employee', 'Contractor']


@pytest.mark.asyncio
async def test_attribute_extraction_uses_the_most_specific_type(monkeypatch):
    person_type = _entity_type('Person')
    employee_type = create_model('Employee', title=(str | None, None))
    setattr(employee_type, hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    generate_prompt = AsyncMock(return_value={'title': 'Engineer'})
    monkeypatch.setattr(node_operations, 'generate_prompt_response', generate_prompt)
    node = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )

    await node_operations.extract_attributes_only_from_nodes(
        _clients(),
        [node],
        _episode(),
        entity_types={'Person': person_type, 'Employee': employee_type},
    )

    args, kwargs = generate_prompt.await_args
    response_model = kwargs['response_model']
    assert issubclass(response_model, employee_type)
    assert set(response_model.model_fields) == {'title'}
    assert args[2]['node']['entity_types'] == ['Employee']
    assert node.attributes == {'title': 'Engineer'}


@pytest.mark.asyncio
async def test_subtype_attribute_extraction_includes_parent_identity_fields(monkeypatch):
    person_type = create_model(
        'Person',
        email=(str | None, None),
        level=(str | None, None),
    )
    employee_type = create_model(
        'Employee',
        level=(int | None, None),
        role=(str | None, None),
    )
    setattr(employee_type, hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    generate_prompt = AsyncMock(
        return_value={'email': 'mira@example.com', 'level': 2, 'role': 'engineer'}
    )
    monkeypatch.setattr(node_operations, 'generate_prompt_response', generate_prompt)
    node = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )

    await node_operations.extract_attributes_only_from_nodes(
        _clients(),
        [node],
        _episode(),
        entity_types={'Person': person_type, 'Employee': employee_type},
    )

    _, kwargs = generate_prompt.await_args
    response_model = kwargs['response_model']
    assert set(response_model.model_fields) == {'email', 'level', 'role'}
    assert response_model.model_fields['level'].annotation == int | None
    assert _identity_key_for_node(node, {'Person': ['email']}, {'Person': person_type}) == (
        'Person',
        (('email', 'mira@example.com'),),
    )


def test_subtype_extraction_model_preserves_parent_validation_settings():
    person_type = create_model(
        'Person',
        email=(str, Field(alias='emailAddress')),
        level=(str | None, None),
        __config__=ConfigDict(populate_by_name=True),
    )
    employee_type = create_model(
        'Employee',
        level=(int | None, None),
        role=(str, 'engineer'),
    )
    setattr(employee_type, hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    node = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )

    response_model = _entity_type_for_node(
        node,
        {'Person': person_type, 'Employee': employee_type},
    )
    assert response_model is not None

    result = response_model.model_validate({'email': 'mira@example.com', 'level': 2})

    assert result.email == 'mira@example.com'
    assert result.level == 2
    assert result.role == 'engineer'
    assert response_model.model_fields['email'].alias == 'emailAddress'


def test_subtype_extraction_model_uses_subtype_validation_settings():
    person_type = create_model(
        'Person',
        name=(str, ...),
        __config__=ConfigDict(extra='forbid'),
    )
    employee_type = create_model(
        'Employee',
        role=(str, ...),
        __config__=ConfigDict(extra='allow'),
    )
    setattr(employee_type, hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    node = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
    )
    response_model = _entity_type_for_node(
        node,
        {'Person': person_type, 'Employee': employee_type},
    )
    assert response_model is not None

    result = response_model.model_validate(
        {'name': 'Mira', 'role': 'engineer', 'department': 'operations'}
    )

    assert result.department == 'operations'


@pytest.mark.asyncio
async def test_summary_extraction_uses_the_most_specific_type(monkeypatch):
    generate_prompt = AsyncMock(
        return_value={'summaries': [{'name': 'Mira', 'summary': 'Updated summary.'}]}
    )
    monkeypatch.setattr(node_operations, 'generate_prompt_response', generate_prompt)
    node = EntityNode(
        name='Mira',
        group_id='hierarchy-test',
        labels=['Entity', 'Person', 'Employee'],
        summary='Previous summary.',
    )
    entity_types = _entity_types()

    await node_operations._extract_entity_summaries_batch(
        object(),
        [node],
        _episode(),
        [],
        None,
        {},
        skip_fact_appending=True,
        entity_types=entity_types,
        include_type_descriptions=True,
    )

    args, _ = generate_prompt.await_args
    assert args[2]['entities'][0]['entity_types'] == ['Employee']
    assert args[2]['entity_type_descriptions'] == {'Employee': 'An employee.'}


@pytest.mark.asyncio
async def test_entity_classifier_selects_a_subtype_and_uses_episode_context(monkeypatch):
    generate_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    node = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Person'])
    episode = _episode()

    await hierarchy.classify_entity_subtypes(
        _clients(),
        [node],
        [episode],
        {node.uuid: [0]},
        _entity_types(),
        'Prefer a specific match.',
    )

    assert node.labels == ['Entity', 'Person', 'Contractor']
    generate_prompt.assert_awaited_once()
    args, kwargs = generate_prompt.await_args
    assert args[1] == 'classify_entity_subtype.classify'
    assert args[2]['episode_content'] == [episode.content]
    assert args[2]['custom_extraction_instructions'] == 'Prefer a specific match.'
    assert kwargs['group_id'] == node.group_id


@pytest.mark.asyncio
async def test_entity_classifier_does_not_offer_excluded_subtypes(monkeypatch):
    generate_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    node = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Person'])

    await hierarchy.classify_entity_subtypes(
        _clients(),
        [node],
        [_episode()],
        {node.uuid: [0]},
        _entity_types(),
        excluded_entity_types=['Contractor'],
    )

    assert node.labels == ['Entity', 'Person', 'Employee']
    args, _ = generate_prompt.await_args
    assert [candidate['name'] for candidate in args[2]['candidates']] == ['Employee']


@pytest.mark.asyncio
async def test_entity_classifier_does_not_call_the_llm_without_valid_parents(monkeypatch):
    generate_prompt = AsyncMock()
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    entity_types = {
        'Person': _entity_type('Person'),
        'Orphan': _entity_type('Orphan', 'Missing'),
    }
    node = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Person'])

    await hierarchy.classify_entity_subtypes(
        _clients(),
        [node],
        [_episode()],
        {node.uuid: [0]},
        entity_types,
    )

    generate_prompt.assert_not_awaited()


@pytest.mark.asyncio
async def test_entity_classifier_stops_at_maximum_depth(monkeypatch):
    generate_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    entity_types = {
        f'Type{index}': _entity_type(
            f'Type{index}',
            f'Type{index - 1}' if index else None,
        )
        for index in range(hierarchy.MAX_ENTITY_TYPE_SUBTYPE_DEPTH + 2)
    }
    node = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Type0'])

    await hierarchy.classify_entity_subtypes(
        _clients(),
        [node],
        [_episode()],
        {node.uuid: [0]},
        entity_types,
    )

    assert node.labels[-1] == f'Type{hierarchy.MAX_ENTITY_TYPE_SUBTYPE_DEPTH}'
    assert generate_prompt.await_count == hierarchy.MAX_ENTITY_TYPE_SUBTYPE_DEPTH
