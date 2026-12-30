"""The edge prompt keeps single-entity value facts as value endpoints (#2358)."""

from graphiti_core.prompts import extract_edges, extract_nodes_and_edges
from tests.prompts.test_prompt_rendering import PROMPT_CONTEXT


def _render_edge_prompt() -> str:
    return '\n'.join(message.content for message in extract_edges.edge(PROMPT_CONTEXT))


def test_entity_name_rule_allows_value_endpoints() -> None:
    rendered = _render_edge_prompt()

    assert (
        '   - **CRITICAL**: Using names not in the list will cause the edge to be rejected, '
        'EXCEPT for a value/attribute endpoint created under rule 3a.'
    ) in rendered


def test_value_exception_follows_single_entity_skip_rule() -> None:
    rendered = _render_edge_prompt()
    skip_rule = 'apply rule 3a when it qualifies; otherwise skip the fact.'

    assert skip_rule + '\n3a. EXCEPTION for values:' in rendered
    assert 'do NOT skip the fact. Create a value/attribute endpoint instead' in rendered
    assert 'use a relation_type such as HAS_METRIC' in rendered
    assert 'state the value WITH its unit in the fact' in rendered
    assert 'must use this value/attribute endpoint, not a self-loop.' in rendered


def test_task_allows_listed_source_and_value_endpoint() -> None:
    rendered = _render_edge_prompt()
    task = rendered.split('# TASK', 1)[1].split('# EXTRACTION RULES', 1)[0]

    assert 'two ENTITIES from the list, or a listed source and a value/attribute endpoint' in task


def test_combined_extraction_adds_distinct_value_target_to_entities() -> None:
    rendered = '\n'.join(
        message.content for message in extract_nodes_and_edges.extract_message(PROMPT_CONTEXT)
    )

    assert 'add a distinct value/attribute endpoint to extracted_entities' in rendered
    assert 'Keep the value and its unit in the fact text' in rendered
    assert 'Do not use a self-loop for this case.' in rendered


def test_value_exception_only_in_edge_prompt() -> None:
    for prompt in (extract_edges.extract_timestamps, extract_edges.extract_timestamps_batch):
        rendered = '\n'.join(message.content for message in prompt(PROMPT_CONTEXT))
        assert '3a. EXCEPTION for values' not in rendered
