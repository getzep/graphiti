"""
Copyright 2026, Zep Software, Inc.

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

from graph_service.config import Settings


def test_empty_falkordb_port_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    monkeypatch.setenv('FALKORDB_PORT', '')

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.falkordb_port is None


def test_falkordb_port_is_parsed_when_set(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    monkeypatch.setenv('FALKORDB_PORT', '16379')

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.falkordb_port == 16379
