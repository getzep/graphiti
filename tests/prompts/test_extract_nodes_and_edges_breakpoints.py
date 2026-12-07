import pytest
from graphiti_core.prompts.extract_nodes_and_edges import (
    _C2_INSTRUCTION_TEXT,
    extract_message,
)
from graphiti_core.prompts.models import ChatPrompt, Message, UserMessage
from pydantic import ValidationError


def _context() -> dict:
    return {
        'entity_types': '[{"entity_type_id": 0, "entity_type_name": "Entity"}]',
        'edge_types': [
            {'fact_type_name': 'WORKS_AT', 'fact_type_description': 'Employment relation'}
        ],
        'strict_edge_types': False,
        'custom_extraction_instructions': 'Prefer full personal names.',
        'previous_episodes': [{'content': 'User: hi', 'timestamp': None}],
        'episode_content': '[Episode 0]\nUser: Marina plans to change into a sweater.',
    }


def test_extract_message_marks_two_breakpoints():
    messages = extract_message(_context())

    assert len(messages) == 2
    user_message = messages[1]
    content = user_message.content
    assert user_message.cache_breakpoints == [
        len(_C2_INSTRUCTION_TEXT),
        content.index('<PREVIOUS MESSAGES>'),
    ]
    # First breakpoint ends exactly at the end of the fixed instructions.
    assert content[: user_message.cache_breakpoints[0]] == _C2_INSTRUCTION_TEXT
    # Second breakpoint ends after the per-graph types and custom instructions.
    middle = content[user_message.cache_breakpoints[0] : user_message.cache_breakpoints[1]]
    assert '<ENTITY TYPES>' in middle
    assert '<FACT TYPES>' in middle
    assert '<CUSTOM INSTRUCTIONS>' in middle
    assert '<PREVIOUS MESSAGES>' not in middle
    # The breakpoints split the content without changing it.
    breakpoints = [0, *user_message.cache_breakpoints, len(content)]
    segments = [content[breakpoints[i] : breakpoints[i + 1]] for i in range(len(breakpoints) - 1)]
    assert ''.join(segments) == content


def test_chat_prompt_carries_breakpoints():
    prompt = ChatPrompt.from_messages(extract_message(_context()))

    messages = prompt.as_messages(append_unicode_note=False)

    assert messages[1].cache_breakpoints == extract_message(_context())[1].cache_breakpoints
    assert messages[1].content == extract_message(_context())[1].content


@pytest.mark.parametrize(
    'breakpoints',
    [[0], [-1], [5, 5], [7, 5]],
)
def test_message_rejects_invalid_breakpoints(breakpoints):
    with pytest.raises(ValidationError):
        Message(role='user', content='abcdefghij', cache_breakpoints=breakpoints)


def test_message_rejects_breakpoint_past_content():
    with pytest.raises(ValidationError):
        Message(role='user', content='abcdefghij', cache_breakpoints=[11])


def test_user_message_rejects_invalid_breakpoints():
    with pytest.raises(ValidationError):
        UserMessage(content='abcdefghij', cache_breakpoints=[3, 3])


def test_message_without_breakpoints_is_unchanged():
    message = Message(role='user', content='hi')

    assert message.cache_breakpoints == []
    # Breakpoints are a transport hint, not content: they must not leak into
    # serializations such as the LLM cache key.
    assert 'cache_breakpoints' not in message.model_dump()
