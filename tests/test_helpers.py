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
from typing import Any, Self

from pydantic import BaseModel, Json, model_validator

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


def test_decode_nested_attribute_values_handles_recursive_self_annotations():
    class Node(BaseModel):
        child: Self | None = None

    attributes = {'child': '{"child": null}'}

    assert decode_nested_attribute_values(attributes, Node) == {'child': {'child': None}}


def test_decode_nested_attribute_values_handles_before_model_validator():
    class Address(BaseModel):
        city: str

        @model_validator(mode='before')
        @classmethod
        def validate_city(cls, data: Any) -> Any:
            data.get('city')
            return data

    class Attributes(BaseModel):
        address: Address | None = None

    assert decode_nested_attribute_values({'address': '{"city": "X"}'}, Attributes) == {
        'address': {'city': 'X'}
    }


def test_decode_nested_attribute_values_keeps_json_string_fields():
    class Attributes(BaseModel):
        metadata: Json[dict[str, str]]

    value = '{"city": "X"}'

    assert decode_nested_attribute_values({'metadata': value}, Attributes) == {'metadata': value}


def test_decode_nested_attribute_values_keeps_json_numbers_in_string_union():
    class Attributes(BaseModel):
        value: str | int

    assert decode_nested_attribute_values({'value': '123'}, Attributes) == {'value': '123'}


def test_decode_nested_attribute_values_does_not_mutate_input():
    class Attributes(BaseModel):
        address: dict[str, str]
        settings: dict[str, Any]

        @model_validator(mode='before')
        @classmethod
        def add_flag(cls, data: Any) -> Any:
            settings = data.get('settings') if isinstance(data, dict) else None
            if isinstance(settings, dict):
                settings['flag'] = True
            return data

    attributes = {
        'address': '{"city": "X"}',
        'settings': {'theme': 'light'},
    }

    decoded = decode_nested_attribute_values(attributes, Attributes)

    assert decoded == {'address': {'city': 'X'}, 'settings': {'theme': 'light'}}
    assert attributes == {'address': '{"city": "X"}', 'settings': {'theme': 'light'}}


def test_decode_nested_attribute_values_handles_model_error_without_field_location():
    class Attributes(BaseModel):
        address: dict[str, str]

        @model_validator(mode='before')
        @classmethod
        def reject_string_address(cls, data: Any) -> Any:
            if isinstance(data, dict) and isinstance(data.get('address'), str):
                raise ValueError('Address must be decoded.')
            return data

    assert decode_nested_attribute_values({'address': '{"city": "X"}'}, Attributes) == {
        'address': {'city': 'X'}
    }


def test_lucene_sanitize():
    queries = [
        (
            'This has every escape character + - && || ! ( ) { } [ ] ^ " ~ * ? : \\ /',
            'This has every escape character \\+ \\- \\&\\& \\|\\| \\! \\( \\) \\{ \\} \\[ \\] \\^ \\" \\~ \\* \\? \\: \\\\ \\/',
        ),
        ('this has no escape characters', 'this has no escape characters'),
        # Uppercase boolean operators as whole words are quoted, since Lucene
        # only treats the uppercase spellings as operators and backslash
        # escaping a letter is not a Lucene escape.
        ('AND OR NOT', '"AND" "OR" "NOT"'),
        ('AND:x', '"AND"\\:x'),
        # Lowercase spellings are ordinary terms.
        ('and or not', 'and or not'),
        ('fish and chips', 'fish and chips'),
        # Operators already inside a quoted phrase are left alone.
        ('say "AND" now', 'say \\"AND\\" now'),
        # Boolean operator letters inside other words are not touched.
        ('Order Random NOTICE', 'Order Random NOTICE'),
        ('default', 'default'),
    ]

    for query, expected in queries:
        assert lucene_sanitize(query) == expected
