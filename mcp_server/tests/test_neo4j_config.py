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

from pathlib import Path

import pytest

from config.schema import GraphitiConfig


@pytest.mark.parametrize('filename', ['config.yaml', 'config-docker-neo4j.yaml'])
@pytest.mark.parametrize('legacy_value', ['', 'unsupported'])
def test_bundled_config_ignores_unused_parallel_runtime_env(
    filename, legacy_value, monkeypatch, tmp_path
):
    config_file = Path(__file__).resolve().parents[1] / 'config' / filename
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CONFIG_PATH', str(config_file))
    monkeypatch.setenv('USE_PARALLEL_RUNTIME', legacy_value)

    neo4j = GraphitiConfig().database.providers.neo4j

    assert neo4j is not None
    assert neo4j.use_parallel_runtime is False


def test_custom_config_still_accepts_the_legacy_parallel_runtime_field(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / 'legacy.yaml'
    config_file.write_text(
        'database:\n  providers:\n    neo4j:\n      use_parallel_runtime: true\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('CONFIG_PATH', str(config_file))

    neo4j = GraphitiConfig().database.providers.neo4j

    assert neo4j is not None
    assert neo4j.use_parallel_runtime is True
