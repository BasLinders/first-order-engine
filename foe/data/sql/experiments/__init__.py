"""
foe/data/sql/experiments

SQL builders for the experiment-extraction modes (baseline, binomial,
continuous, sequential, interaction) plus auto-detect probes. Params are
Pydantic models nested under `connection`/`date_range` (foe.core.models);
string literals interpolated into SQL are escaped via
foe.data.sql.ga4.escape_literal; and match_strategy/filter_type are str
Enums (MatchStrategy, UserFilterType), which compare equal to their string
values.

Every build_* function returns a SQL string -- a complete query or script
for DataEngine to run -- except the *_from_shared_scan builders, which
return a CTE chain to wrap with build_experiment_single_output_sql or
build_experiment_session_output_sql. No framework or BigQuery-client code
lives here.

Import from this package (``from foe.data.sql import experiments``); the
submodules are an implementation detail.
"""

from .baseline import (
    build_baseline,
)
from .binomial import (
    build_binomial,
)
from .continuous import (
    build_continuous,
)
from .shared_scan import (
    experiment_shared_scan_flags,
    experiment_shared_scan_param_keys,
    experiment_shared_scan_needs_geo_country,
    build_shared_scan_select,
    build_binomial_from_shared_scan,
    build_continuous_from_shared_scan,
    build_experiment_single_output_sql,
    build_experiment_shared_scan_temp_table_sql,
    build_experiment_session_output_sql,
)
from .sequential import (
    build_sequential,
)
from .interaction import (
    build_interaction,
    build_interaction_from_shared_scan,
)
from .units import (
    build_variants_seen,
)
from .autodetect import (
    build_autodetect_variants_query,
    build_autodetect_event_names_query,
    build_autodetect_kpi_query,
)

__all__ = [
    "build_baseline",
    "build_binomial",
    "build_continuous",
    "experiment_shared_scan_flags",
    "experiment_shared_scan_param_keys",
    "experiment_shared_scan_needs_geo_country",
    "build_shared_scan_select",
    "build_binomial_from_shared_scan",
    "build_continuous_from_shared_scan",
    "build_experiment_single_output_sql",
    "build_experiment_shared_scan_temp_table_sql",
    "build_experiment_session_output_sql",
    "build_sequential",
    "build_interaction",
    "build_interaction_from_shared_scan",
    "build_variants_seen",
    "build_autodetect_variants_query",
    "build_autodetect_event_names_query",
    "build_autodetect_kpi_query",
]
