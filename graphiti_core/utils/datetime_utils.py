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

from datetime import UTC, datetime
from typing import overload


def utc_now() -> datetime:
    """Returns the current UTC datetime with timezone information."""
    return datetime.now(UTC)


@overload
def ensure_utc(dt: datetime) -> datetime: ...


@overload
def ensure_utc(dt: None) -> None: ...


@overload
def ensure_utc(dt: datetime | None) -> datetime | None: ...


def ensure_utc(dt: datetime | None) -> datetime | None:
    """
    Ensures a datetime is timezone-aware and in UTC.
    If the datetime is naive (no timezone), assumes it's in UTC.
    If the datetime has a different timezone, converts it to UTC.
    Returns None if input is None.
    """
    if dt is None:
        return None

    if dt.tzinfo is None:
        # If datetime is naive, assume it's UTC
        return dt.replace(tzinfo=UTC)
    elif dt.tzinfo != UTC:
        # If datetime has a different timezone, convert to UTC
        return dt.astimezone(UTC)

    return dt


def convert_datetimes_to_strings(obj):
    if isinstance(obj, dict):
        return {k: convert_datetimes_to_strings(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_datetimes_to_strings(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_datetimes_to_strings(item) for item in obj)
    elif isinstance(obj, datetime):
        # Normalize to UTC before serializing. The resulting ISO strings are
        # compared lexicographically by drivers that store datetimes as strings
        # (e.g. FalkorDB), which is only correct when all offsets are identical.
        utc_dt = ensure_utc(obj)
        assert utc_dt is not None
        return utc_dt.isoformat()
    else:
        return obj
