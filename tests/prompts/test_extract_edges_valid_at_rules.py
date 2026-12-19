"""valid_at rules in the extract_edges prompts honor an explicit start date (#2357)."""

import pytest

from graphiti_core.prompts import extract_edges
from tests.prompts.test_prompt_rendering import PROMPT_CONTEXT

EXPLICIT_START_RULE = (
    '- If the fact states an explicit start date that is not later than REFERENCE_TIME '
    '("effective June 1, 2026", "since 2023", "as of March 3"), set valid_at to that date, '
    'even when the fact is in the present tense.'
)
NO_START_DATE_RULE = (
    '- If the fact is ongoing (present tense) and states no start date, '
    'set valid_at to REFERENCE_TIME.'
)
OLD_RULE_PREFIX = '- If the fact is ongoing (present tense), set'


@pytest.mark.parametrize('prompt_name', ['edge', 'extract_timestamps', 'extract_timestamps_batch'])
def test_valid_at_rules_prefer_explicit_start_date(prompt_name: str) -> None:
    messages = getattr(extract_edges, prompt_name)(PROMPT_CONTEXT)
    rendered = '\n'.join(message.content for message in messages)

    assert EXPLICIT_START_RULE in rendered
    assert NO_START_DATE_RULE in rendered
    assert OLD_RULE_PREFIX not in rendered
    # The explicit-date rule must come before the ongoing-fact fallback.
    assert rendered.index(EXPLICIT_START_RULE) < rendered.index(NO_START_DATE_RULE)
