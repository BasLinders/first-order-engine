# listing projects without a project set

`DataEngine.from_credentials(credentials)` without a `project` no longer fails when no default
project can be found in the environment. Before, building the engine raised `Project was not
passed and could not be determined from the environment`, often after a delay, so
`list_projects()`, the call you need to pick a project, could not be reached.

The BigQuery client is now built when a method that needs it is first called. `list_projects()`
and `list_datasets(project=...)` work without a project. Queries, dry runs and usage reports on an
engine without a project still need a default project from the environment, and raise a
`RuntimeError` saying to pass `project=` when there is none.
