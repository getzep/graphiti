"""Regression coverage for the root ``make test`` target.

``make test`` used to invoke pytest with no path, so collection walked the
whole repo. Server tests import ``graph_service``, which is not installed in
the core environment, and collection failed before any core tests ran.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = REPO_ROOT / 'Makefile'


def _makefile_recipe_lines(target: str) -> list[str]:
    lines = MAKEFILE.read_text().splitlines()
    recipe: list[str] = []
    in_target = False
    for line in lines:
        if line.startswith(f'{target}:'):
            in_target = True
            continue
        if in_target:
            if line.startswith('\t'):
                recipe.append(line[1:])
                continue
            if line.startswith('#') or line.strip() == '':
                continue
            break
    return recipe


def test_make_test_collects_only_the_core_suite():
    recipe = _makefile_recipe_lines('test')
    assert recipe, 'Makefile is missing a test target'

    pytest_line = next((line for line in recipe if 'pytest' in line or '$(PYTEST)' in line), None)
    assert pytest_line is not None, f'test target does not invoke pytest: {recipe}'
    assert 'tests/' in pytest_line
    assert '-m "not integration"' in pytest_line


def test_root_conftest_ignores_packaged_server_suites():
    conftest = (REPO_ROOT / 'conftest.py').read_text()
    assert 'mcp_server/*' in conftest
    assert 'server/*' in conftest
