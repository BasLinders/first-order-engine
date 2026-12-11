"""
foe/data/sql: pure SQL-string builders for GA4 BigQuery exports.

No BigQuery client, no network access -- every build_* function here
returns a SQL string, most of them built from a Pydantic params model
(foe.core.models). See foe/data/engine.py's DataEngine for execution.
"""
