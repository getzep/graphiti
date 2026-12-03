from graphiti_core.helpers import lucene_sanitize, validate_group_ids


def build_fulltext_query(
    query: str,
    group_ids: list[str] | None = None,
    max_query_length: int = 128,
) -> str:
    validate_group_ids(group_ids)
    lucene_query = lucene_sanitize(query)
    if len(lucene_query.split()) + len(group_ids or []) >= max_query_length:
        return ''
    return f'({lucene_query})'
