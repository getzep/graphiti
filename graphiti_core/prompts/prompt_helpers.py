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

import json
from typing import Any

DO_NOT_ESCAPE_UNICODE = '\nDo not escape unicode characters.\n'


def to_prompt_json(data: Any) -> str:
    """
    Serialize data to JSON for use in prompts.

    Args:
        data: The data to serialize
    Returns:
        JSON string representation of the data
    """
    return json.dumps(data, ensure_ascii=False)


def custom_instructions_section(context: dict[str, Any]) -> str:
    """Render the caller's custom extraction instructions, or nothing when there are none."""
    instructions = (context.get('custom_extraction_instructions') or '').strip()
    return f'\n{instructions}\n' if instructions else ''
