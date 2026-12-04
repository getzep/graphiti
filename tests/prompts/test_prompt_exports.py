"""Tests for public prompt package exports."""

import graphiti_core.prompts as prompts_pkg
import graphiti_core.prompts.lib as prompts_lib
import graphiti_core.prompts.models as prompts_models
from graphiti_core.prompts import (
    ChatPrompt,
    ChatPromptFunction,
    ChatPromptLibrary,
    DefaultChatPromptLibrary,
    Message,
    PromptGroup,
    PromptName,
    PromptOverrides,
    PromptSpec,
    SystemMessage,
    UserMessage,
    create_prompt_library,
    default_chat_prompt_library,
    validate_prompt_library,
)


def test_default_chat_prompt_library_import_and_call():
    assert default_chat_prompt_library is not None
    assert hasattr(default_chat_prompt_library, 'extract_nodes')
    prompt = default_chat_prompt_library.extract_nodes.extract_message(
        {
            'episode_content': 'hi',
            'previous_episodes': [],
            'custom_extraction_instructions': '',
            'entity_types': [],
            'source_description': 'test',
        }
    )
    assert isinstance(prompt, ChatPrompt)
    messages = prompt.as_messages()
    assert isinstance(messages, list)
    assert isinstance(messages[0], Message)


def test_prompt_customization_exports_available():
    assert Message is not None
    assert ChatPrompt is not None
    assert SystemMessage is not None
    assert UserMessage is not None
    assert ChatPromptFunction is not None
    assert ChatPromptLibrary is not None
    assert DefaultChatPromptLibrary is not None
    assert PromptGroup is not None
    assert PromptName is not None
    assert PromptOverrides is not None
    assert PromptSpec is not None
    assert callable(create_prompt_library)
    assert callable(validate_prompt_library)
    assert default_chat_prompt_library is not None
    assert hasattr(default_chat_prompt_library, 'specs')


def test_legacy_prompt_library_symbols_removed():
    assert not hasattr(prompts_pkg, 'prompt_library')
    assert not hasattr(prompts_pkg, 'PromptFunction')
    assert not hasattr(prompts_pkg, 'PromptVersion')
    assert not hasattr(prompts_lib, 'prompt_library')
    assert not hasattr(prompts_lib, 'PromptLibrary')
    assert not hasattr(prompts_lib, 'PromptLibraryImpl')
    assert not hasattr(prompts_lib, 'PROMPT_LIBRARY_IMPL')
    assert not hasattr(prompts_lib, 'VersionWrapper')
    assert not hasattr(prompts_lib, 'ensure_prompt_library_wrapped')
    assert not hasattr(prompts_models, 'PromptFunction')
    assert not hasattr(prompts_models, 'PromptVersion')
    assert not hasattr(default_chat_prompt_library, 'eval')
