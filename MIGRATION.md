# Graphiti 1.0 migration

## Driver database selection

`GraphDriver.with_database()` has been removed. Use `GraphDriver.clone(database=...)` to select
a database.
