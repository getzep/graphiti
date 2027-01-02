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

# Offline sanity checks for the judge used by tests/evals/eval_e2e_graph_building.py.
# They pin the polarity of the baseline/candidate comparison (getzep/graphiti#2318).

import re
from typing import Any

from graphiti_core.llm_client import LLMClient, LLMConfig
from tests.evals.graph_building_judge import judge_episode_result, score_judge_response

BASELINE = 'nodes: [Alice, Acme Corp]; edges: [Alice WORKS_AT Acme Corp]'


class ObedientJudge(LLMClient):
    """Stub judge that follows the prompt's own instruction for `candidate_is_worse`.

    It treats the baseline as better only when the candidate block is empty and the
    baseline is not, then answers in whatever polarity the prompt asks for. A prompt
    whose instruction contradicts the response field therefore produces a wrong score.
    """

    def __init__(self) -> None:
        super().__init__(LLMConfig(model='stub-judge'))

    async def _generate_response(
        self,
        messages,
        response_model=None,
        max_tokens=None,
        model_size=None,
        *,
        model,
    ) -> dict[str, Any]:
        prompt = ' '.join(messages[-1].content.split())
        baseline = re.search(r'<BASELINE>(.*)</BASELINE>', prompt)
        candidate = re.search(r'<CANDIDATE>(.*)</CANDIDATE>', prompt)
        assert baseline is not None and candidate is not None
        baseline_is_better = bool(baseline.group(1).strip()) and not candidate.group(1).strip()

        if 'True if the BASELINE extraction is better' in prompt:
            answer = baseline_is_better
        elif 'False if the BASELINE extraction is better' in prompt:
            answer = not baseline_is_better
        else:
            raise AssertionError('prompt does not say how to answer when the baseline is better')
        return {'candidate_is_worse': answer, 'reasoning': 'stub'}


def _context(candidate: str) -> dict[str, Any]:
    return {
        'baseline': BASELINE,
        'candidate': candidate,
        'message': 'Alice started at Acme Corp.',
        'previous_messages': [],
    }


async def test_identical_candidate_scores_one():
    score, response = await judge_episode_result(ObedientJudge(), _context(BASELINE))
    assert response['candidate_is_worse'] is False
    assert score == 1


async def test_empty_candidate_scores_zero():
    score, response = await judge_episode_result(ObedientJudge(), _context(''))
    assert response['candidate_is_worse'] is True
    assert score == 0


def test_missing_field_scores_zero():
    assert score_judge_response({'reasoning': 'no verdict'}) == 0


def test_non_boolean_field_scores_zero():
    assert score_judge_response({'candidate_is_worse': None}) == 0


def test_field_maps_to_score():
    assert score_judge_response({'candidate_is_worse': True}) == 0
    assert score_judge_response({'candidate_is_worse': False}) == 1
