"""The edge prompt keeps single-entity value facts as value endpoints (#2358)."""

from graphiti_core.prompts import extract_edges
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
    skip_rule = (
        'Only skip the fact when no second entity in the ENTITIES list can anchor the detail.'
    )

    assert skip_rule + '\n3a. EXCEPTION for values:' in rendered
    assert 'do NOT skip the fact. Create a value/attribute endpoint instead' in rendered
    assert 'use a relation_type such as HAS_METRIC' in rendered
    assert 'state the value WITH its unit in the fact' in rendered
    assert 'must use this value/attribute endpoint, not a self-loop.' in rendered


def test_value_exception_only_in_edge_prompt() -> None:
    for prompt in (extract_edges.extract_timestamps, extract_edges.extract_timestamps_batch):
        rendered = '\n'.join(message.content for message in prompt(PROMPT_CONTEXT))
        assert '3a. EXCEPTION for values' not in rendered
