import datetime

from graphiti_core.driver.neptune_driver import NeptuneDriver

INDIA = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
LOCAL = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=INDIA)
LOCAL_AS_UTC = '2026-01-01T06:30:00+00:00'


def _driver() -> NeptuneDriver:
    return NeptuneDriver.__new__(NeptuneDriver)


def test_scalar_datetime_normalized_to_utc():
    params = {'reference_time': LOCAL}
    _driver()._sanitize_parameters('RETURN $reference_time', params)
    assert params['reference_time'] == LOCAL_AS_UTC


def test_naive_datetime_treated_as_utc():
    params = {'t': datetime.datetime(2026, 1, 1, 12, 0)}
    _driver()._sanitize_parameters('RETURN $t', params)
    assert params['t'] == '2026-01-01T12:00:00+00:00'


def test_nested_and_list_datetimes_normalized_to_utc():
    params = {'rows': [{'valid_at': LOCAL}], 'times': [LOCAL]}
    query = _driver()._sanitize_parameters('RETURN $times', params)
    assert params['rows'][0]['valid_at'] == LOCAL_AS_UTC
    assert params['times'] == [LOCAL_AS_UTC]
    assert f'datetime("{LOCAL_AS_UTC}")' in query
