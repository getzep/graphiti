import pytest

from graphiti_core.errors import GroupIdValidationError
from graphiti_core.helpers import require_group_id, require_group_ids


@pytest.mark.parametrize('group_id', [None, '', 'invalid value'])
def test_require_group_id_rejects_invalid_values(group_id):
    with pytest.raises(GroupIdValidationError):
        require_group_id(group_id)


@pytest.mark.parametrize('group_ids', [None, [], ['']])
def test_require_group_ids_rejects_empty_values(group_ids):
    with pytest.raises(GroupIdValidationError):
        require_group_ids(group_ids)


def test_require_group_helpers_return_valid_values():
    assert require_group_id('group_1') == 'group_1'
    assert require_group_ids(['group_1', 'group-2']) == ['group_1', 'group-2']
