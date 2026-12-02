# Graphiti 1.0 migration

## Driver database selection

`GraphDriver.with_database()` has been removed. To use a different Neo4j database, pass `database=`
to the `Neo4jDriver` constructor.
