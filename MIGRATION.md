# Graphiti 1.0 migration

## Driver database selection

`GraphDriver.with_database()` has been removed. To use a different Neo4j database, pass `database=`
to the `Neo4jDriver` constructor.

## Environment files

Graphiti does not load a `.env` file when you import `graphiti_core`. Before 1.0, the import loaded the `.env` file in the current directory into the process environment. If your application uses a `.env` file, load it before you create the Graphiti clients:

```python
from dotenv import load_dotenv

load_dotenv()
```

Graphiti continues to read its environment variables, for example `OPENAI_API_KEY`.

## Removed search helpers

`graphiti_core.search.search_utils.get_episodes_by_mentions` has been removed. No Graphiti code called it.
