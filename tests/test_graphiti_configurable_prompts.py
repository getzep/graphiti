"""Tests for the Graphiti constructor llm_runtime wiring."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client import LLMRuntime, OpenAIClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.openai_base_client import DEFAULT_MODEL
from graphiti_core.llm_client.prompt_config import LLMTransport
from graphiti_core.prompts import create_prompt_library, default_chat_prompt_library
from graphiti_core.prompts.classify_edge_subtype import DefaultEdgeSubtypePrompts
from graphiti_core.prompts.classify_entity_subtype import DefaultEntitySubtypePrompts
from graphiti_core.prompts.lib import (
    BUILTIN_PROMPT_SPECS,
    PROMPT_GROUPS,
    ChatPromptLibrary,
    ensure_prompt_library_wrapped,
    validate_prompt_library,
)
from graphiti_core.prompts.models import ChatPrompt, SystemMessage, UserMessage
from graphiti_core.prompts.prompt_helpers import DO_NOT_ESCAPE_UNICODE


def _custom_extract_message(context: dict) -> ChatPrompt:
    return ChatPrompt(
        system=SystemMessage(content='custom system'),
        user=UserMessage(content='custom user'),
    )


def _runtime(library=None) -> LLMRuntime:
    llm = MagicMock(spec=LLMClient)
    return LLMRuntime(model=LLMTransport(llm).model('gpt-4.1-mini'), library=library)


def _make_graphiti(**kwargs) -> Graphiti:
    with patch(
        'graphiti_core.graphiti.GraphitiClients',
        side_effect=lambda **kw: GraphitiClients.model_construct(**kw),
    ):
        return Graphiti(
            graph_driver=MagicMock(),
            embedder=MagicMock(),
            cross_encoder=MagicMock(),
            **kwargs,
        )


@pytest.mark.parametrize('removed', ['llm_client', 'prompt_library'])
def test_graphiti_rejects_removed_llm_parameters(removed):
    with pytest.raises(TypeError, match=removed):
        _make_graphiti(**{removed: MagicMock()})


def test_graphiti_llm_parameters_are_keyword_only():
    with pytest.raises(TypeError):
        Graphiti(None, None, None, MagicMock())  # type: ignore[misc]


def test_graphiti_builds_default_openai_runtime_when_unconfigured(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    graphiti = _make_graphiti()
    assert isinstance(graphiti.llm_runtime, LLMRuntime)
    assert isinstance(graphiti.llm_client, OpenAIClient)
    assert graphiti.llm_runtime.model.id == DEFAULT_MODEL
    assert graphiti.clients.llm_runtime is graphiti.llm_runtime
    assert graphiti.llm_runtime.library.extract_nodes is not None


def test_graphiti_stores_runtime_and_aliases_its_client():
    runtime = _runtime()
    graphiti = _make_graphiti(llm_runtime=runtime)
    assert graphiti.llm_runtime is runtime
    assert graphiti.clients.llm_runtime is runtime
    assert graphiti.llm_client is runtime.client


def test_graphiti_has_no_prompt_library_attribute():
    graphiti = _make_graphiti(llm_runtime=_runtime())
    assert not hasattr(graphiti, 'prompt_library')
    assert 'prompt_library' not in GraphitiClients.model_fields


def test_graphiti_uses_runtime_prompt_library():
    custom = create_prompt_library({'extract_nodes': {'extract_message': _custom_extract_message}})
    graphiti = _make_graphiti(llm_runtime=_runtime(custom))
    prompt = graphiti.llm_runtime.library.extract_nodes.extract_message({})
    assert prompt.system.content == 'custom system'


def test_graphiti_instances_isolate_runtime_prompt_libraries():
    custom_a = create_prompt_library(
        {'extract_nodes': {'extract_message': _custom_extract_message}}
    )

    def other_extract(context: dict) -> ChatPrompt:
        return ChatPrompt(
            system=SystemMessage(content='other'),
            user=UserMessage(content='other'),
        )

    custom_b = create_prompt_library({'extract_nodes': {'extract_message': other_extract}})
    a = _make_graphiti(llm_runtime=_runtime(custom_a))
    b = _make_graphiti(llm_runtime=_runtime(custom_b))
    assert a.llm_runtime.library is not b.llm_runtime.library
    assert a.llm_runtime.library.extract_nodes.extract_message({}).system.content == 'custom system'
    assert b.llm_runtime.library.extract_nodes.extract_message({}).system.content == 'other'


def test_runtime_accepts_complete_prompt_library():
    complete = create_prompt_library()
    validate_prompt_library(complete)
    assert _runtime(complete).library is complete


def test_legacy_chat_prompt_library_subclass_inherits_subtype_defaults():
    legacy_groups = set(PROMPT_GROUPS) - {
        'classify_entity_subtype',
        'classify_edge_subtype',
    }
    namespace = {
        group_name: property(
            lambda self, name=group_name: getattr(default_chat_prompt_library, name)
        )
        for group_name in legacy_groups
    }
    namespace['specs'] = property(lambda self: default_chat_prompt_library.specs)
    legacy_library = type('LegacyChatPromptLibrary', (ChatPromptLibrary,), namespace)()

    wrapped = ensure_prompt_library_wrapped(legacy_library)

    assert isinstance(wrapped.classify_entity_subtype, DefaultEntitySubtypePrompts)
    assert isinstance(wrapped.classify_edge_subtype, DefaultEdgeSubtypePrompts)


def test_legacy_prompt_specs_are_extended_with_builtin_subtype_specs():
    legacy_specs = {
        name: spec
        for name, spec in BUILTIN_PROMPT_SPECS.items()
        if not name.startswith(('classify_entity_subtype.', 'classify_edge_subtype.'))
    }
    legacy_library = SimpleNamespace(
        **{
            group_name: getattr(default_chat_prompt_library, group_name)
            for group_name in PROMPT_GROUPS
        },
        specs=legacy_specs,
    )

    wrapped = ensure_prompt_library_wrapped(legacy_library)

    assert wrapped is not legacy_library
    assert set(wrapped.specs) == set(BUILTIN_PROMPT_SPECS)
    assert all(wrapped.specs[name] is spec for name, spec in legacy_specs.items())


def test_duck_typed_prompt_library_gets_missing_subtype_defaults():
    legacy_groups = set(PROMPT_GROUPS) - {
        'classify_entity_subtype',
        'classify_edge_subtype',
    }
    legacy_library = SimpleNamespace(
        **{
            group_name: getattr(default_chat_prompt_library, group_name)
            for group_name in legacy_groups
        }
    )

    wrapped = ensure_prompt_library_wrapped(legacy_library)

    assert isinstance(wrapped.classify_entity_subtype, DefaultEntitySubtypePrompts)
    assert isinstance(wrapped.classify_edge_subtype, DefaultEdgeSubtypePrompts)


def _hand_built_complete_library():
    def raw(_context: dict) -> ChatPrompt:
        return ChatPrompt(
            system=SystemMessage(content='hand-built system'),
            user=UserMessage(content='hand-built user'),
        )

    return SimpleNamespace(
        **{
            group_name: SimpleNamespace(**{fn_name: raw for fn_name in fn_names})
            for group_name, fn_names in PROMPT_GROUPS.items()
        }
    )


def test_runtime_wraps_hand_built_complete_prompt_library():
    hand_built = _hand_built_complete_library()
    graphiti = _make_graphiti(llm_runtime=_runtime(hand_built))  # type: ignore[arg-type]
    library = graphiti.llm_runtime.library
    messages = library.extract_nodes.extract_message({}).as_messages()
    assert messages[0].content.startswith('hand-built system')
    assert messages[0].content.endswith(DO_NOT_ESCAPE_UNICODE)
    assert not messages[1].content.endswith(DO_NOT_ESCAPE_UNICODE)
    assert hasattr(library, 'specs')


def test_ensure_prompt_library_wrapped_preserves_library_with_specs():
    custom = create_prompt_library({'extract_nodes': {'extract_message': _custom_extract_message}})
    assert ensure_prompt_library_wrapped(custom) is custom


def test_runtime_rejects_complete_library_missing_group():
    incomplete = SimpleNamespace()
    with pytest.raises(ValueError, match='Prompt library missing group: extract_nodes'):
        _runtime(incomplete)  # type: ignore[arg-type]


def test_runtime_rejects_complete_library_missing_function():
    group = SimpleNamespace()
    incomplete = SimpleNamespace(**{name: group for name in PROMPT_GROUPS})
    with pytest.raises(
        ValueError,
        match='Prompt library missing function: classify_entity_subtype.classify',
    ):
        _runtime(incomplete)  # type: ignore[arg-type]


def test_runtime_rejects_complete_library_non_callable_function():
    def make_group(function_names):
        return SimpleNamespace(**{name: 'not-callable' for name in function_names})

    incomplete = SimpleNamespace(**{group: make_group(fns) for group, fns in PROMPT_GROUPS.items()})
    with pytest.raises(ValueError, match='Prompt library function must be callable:'):
        _runtime(incomplete)  # type: ignore[arg-type]


def test_create_prompt_library_does_not_mutate_default_prompt_library():
    context = {
        'episode_content': 'hi',
        'previous_episodes': [],
        'custom_extraction_instructions': '',
        'entity_types': [],
        'source_description': 'test',
    }
    before = default_chat_prompt_library.extract_nodes.extract_message(context).system.content
    _ = create_prompt_library({'extract_nodes': {'extract_message': _custom_extract_message}})
    assert (
        default_chat_prompt_library.extract_nodes.extract_message(context).system.content == before
    )
    assert before != 'custom system'
