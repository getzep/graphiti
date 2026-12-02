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

from abc import ABC, abstractmethod
from typing import Any, Protocol, TypedDict

from pydantic import BaseModel, Field

from .models import ChatPrompt, Message, PromptFunction, PromptVersion


class EntitySubtypeClassification(BaseModel):
    subtype_index: int = Field(
        ...,
        description='1-based index of the best subtype, or 0 when no subtype fits',
    )


class Prompt(Protocol):
    classify: PromptVersion


class Versions(TypedDict):
    classify: PromptFunction


def classify(context: dict[str, Any]) -> list[Message]:
    chain = '\n'.join(
        f'- {item["name"]}: {item["description"] or "No description"}' for item in context['chain']
    )
    candidates = '\n'.join(
        f'{item["index"]}. {item["name"]}: {item["description"] or "No description"}'
        for item in context['candidates']
    )
    raw_episode_content = context['episode_content']
    episode_content = (
        '\n\n'.join(raw_episode_content)
        if isinstance(raw_episode_content, list)
        else raw_episode_content
    )
    instructions = context.get('custom_extraction_instructions') or ''
    return [
        Message(
            role='system',
            content=(
                'Classify one entity into exactly one subtype of its current type, or 0 when '
                'no subtype fits. Output only the integer in the subtype_index JSON field.'
            ),
        ),
        Message(
            role='user',
            content=f"""
<EPISODE TEXT>
{episode_content}
</EPISODE TEXT>
<ENTITY>
{context['entity_name']}
</ENTITY>
<TYPE CHAIN>
{chain}
</TYPE CHAIN>
<CANDIDATE SUBTYPES>
{candidates}
</CANDIDATE SUBTYPES>
<CUSTOM EXTRACTION INSTRUCTIONS>
{instructions}
</CUSTOM EXTRACTION INSTRUCTIONS>
""",
        ),
    ]


versions: Versions = {'classify': classify}


class EntitySubtypePrompts(ABC):
    @abstractmethod
    def classify(self, context: dict[str, Any]) -> ChatPrompt: ...


class DefaultEntitySubtypePrompts(EntitySubtypePrompts):
    def classify(self, context: dict[str, Any]) -> ChatPrompt:
        return ChatPrompt.from_messages(classify(context))
