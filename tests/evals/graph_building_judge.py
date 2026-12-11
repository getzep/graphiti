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

from pydantic import BaseModel, Field

from graphiti_core.llm_client import LLMClient
from graphiti_core.prompts.models import ChatPrompt, Message, SystemMessage, UserMessage


class EvalAddEpisodeResults(BaseModel):
    candidate_is_worse: bool = Field(
        ...,
        description='boolean if the baseline extraction is higher quality than the candidate extraction.',
    )
    reasoning: str = Field(
        ..., description='why you determined the response was correct or incorrect'
    )


def eval_add_episode_results(context: dict[str, Any]) -> list[Message]:
    sys_prompt = """You are a judge that determines whether a baseline graph building result from a list of messages is better
        than a candidate graph building result based on the same messages."""

    user_prompt = f"""
    Given the following PREVIOUS MESSAGES and MESSAGE, determine if the BASELINE graph data extracted from the
    conversation is higher quality than the CANDIDATE graph data extracted from the conversation.

    Set candidate_is_worse to True if the BASELINE extraction is better, and False otherwise. If the CANDIDATE
    extraction and BASELINE extraction are nearly identical in quality, return False. Add your reasoning for your
    decision to the reasoning field

    <PREVIOUS MESSAGES>
    {context['previous_messages']}
    </PREVIOUS MESSAGES>
    <MESSAGE>
    {context['message']}
    </MESSAGE>

    <BASELINE>
    {context['baseline']}
    </BASELINE>

    <CANDIDATE>
    {context['candidate']}
    </CANDIDATE>
    """
    return ChatPrompt(
        system=SystemMessage(content=sys_prompt),
        user=UserMessage(content=user_prompt),
    ).as_messages()


def score_judge_response(llm_response: dict[str, Any]) -> int:
    """Return 1 if the judge says the candidate is not worse than the baseline, else 0.

    A response without a boolean ``candidate_is_worse`` field counts as a failure, so a
    malformed judge reply can never raise the candidate's score.
    """
    candidate_is_worse = llm_response.get('candidate_is_worse')
    if not isinstance(candidate_is_worse, bool):
        return 0
    return 0 if candidate_is_worse else 1


async def judge_episode_result(
    llm_client: LLMClient, context: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Ask the judge to compare one baseline/candidate pair and score the reply."""
    llm_response = await llm_client.generate_response(
        eval_add_episode_results(context),
        response_model=EvalAddEpisodeResults,
    )
    return score_judge_response(llm_response), llm_response
