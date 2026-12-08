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

from datetime import datetime

from pydantic import BaseModel

import graphiti_core.helpers
from graphiti_core.helpers import decode_nested_attribute_values, lucene_sanitize


def test_graph_safe_attribute_values_preserves_supported_values():
    timestamp = datetime.now()
    attributes = {
        'name': 'Example',
        'count': 3,
        'ratio': 0.5,
        'enabled': True,
        'missing': None,
        'labels': ['one', 2, False, None],
        'created_at': timestamp,
    }

    result = graphiti_core.helpers.graph_safe_attribute_values(attributes)

    assert result == attributes
    assert result['created_at'] is timestamp


def test_graph_safe_attribute_values_serializes_nested_values():
    attributes = {
        'address': {'city': 'X'},
        'places': [{'city': 'X'}],
        'nested_lists': [[1, 2]],
    }

    assert graphiti_core.helpers.graph_safe_attribute_values(attributes) == {
        'address': '{"city": "X"}',
        'places': '[{"city": "X"}]',
        'nested_lists': '[[1, 2]]',
    }


def test_decode_nested_attribute_values():
    class Address(BaseModel):
        city: str

    class Attributes(BaseModel):
        address: Address
        places: list[dict[str, str]]
        note: str
        invalid: Address

    attributes = {
        'address': '{"city": "X"}',
        'places': '[{"city": "X"}]',
        'note': '{"city": "X"}',
        'invalid': 'not-json',
        'extra': '{"city": "X"}',
    }

    assert decode_nested_attribute_values(attributes, Attributes) == {
        'address': {'city': 'X'},
        'places': [{'city': 'X'}],
        'note': '{"city": "X"}',
        'invalid': 'not-json',
        'extra': '{"city": "X"}',
    }


def test_lucene_sanitize():
    queries = [
        (
            'This has every escape character + - && || ! ( ) { } [ ] ^ " ~ * ? : \\ /',
            '\\This has every escape character \\+ \\- \\&\\& \\|\\| \\! \\( \\) \\{ \\} \\[ \\] \\^ \\" \\~ \\* \\? \\: \\\\ \\/',
        ),
        ('this has no escape characters', 'this has no escape characters'),
    ]

    for query, expected in queries:
        assert lucene_sanitize(query) == expected
