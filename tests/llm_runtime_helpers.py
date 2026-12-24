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

from typing import Any

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client import LLMModel, LLMRuntime, LLMTransport
from graphiti_core.prompts.lib import ChatPromptLibrary

TEST_MODEL_ID = 'test-model'


def make_llm_runtime(
    llm_client: Any,
    *,
    library: ChatPromptLibrary | None = None,
    model_id: str = TEST_MODEL_ID,
) -> LLMRuntime:
    """Build a one-model runtime around a test double that is not an ``LLMClient``."""
    transport = object.__new__(LLMTransport)
    transport.client = llm_client
    transport.models = None
    return LLMRuntime(model=LLMModel(id=model_id, transport=transport), library=library)


def make_clients_for(
    llm_client: Any,
    *,
    library: ChatPromptLibrary | None = None,
    **client_values: Any,
) -> GraphitiClients:
    return GraphitiClients.model_construct(
        llm_runtime=make_llm_runtime(llm_client, library=library),
        **client_values,
    )
