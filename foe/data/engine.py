"""
foe/data/engine.py

DataEngine: a wrapper around BigQuery connectivity, execution, and GA4
extraction recipes. This is the one deliberate I/O exception in foe (see
README and foe/core/models/extraction.py) -- gated behind the
`foe[bigquery]` extra so importing foe itself never requires
google-cloud-bigquery.

What DataEngine owns:
  * OAuth (framework-free -- no session/cookie/secrets-manager assumptions;
    implemented in foe/data/oauth.py, which explains how state survives
    the redirect without server-side storage).
  * A bigquery.Client factory, project/dataset discovery, dry-run cost
    estimation, monthly free-tier usage, and query execution (including
    session-scoped shared scans).
  * Delegating extraction requests to foe.data.sql.* builders and running
    the resulting SQL.

What it deliberately does NOT own: any UI, any session/cookie storage, any
secrets-manager integration. A caller's web framework (Streamlit, Flask,
FastAPI, a bare CLI) decides how build_auth_url's returned URL is served
and how exchange_code's returned Credentials are persisted between
requests -- DataEngine only knows about Google's OAuth/BigQuery APIs.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from foe.core.models import (
    BaselineExtractionParams,
    BinomialExtractionParams,
    BQConnectionConfig,
    ContinuousExtractionParams,
    EventLogExtractionParams,
    InteractionExtractionParams,
    QueryCostEstimate,
    SequentialExtractionParams,
    UnitExtractionParams,
    VariantsSeen,
    TimeSeriesExtractionParams,
    UsageReport,
)
from foe.data import oauth as _oauth
from foe.data.sql import event_log as _event_log_sql
from foe.data.sql import experiments as _experiments_sql
from foe.data.sql import timeseries as _timeseries_sql

if TYPE_CHECKING:
    import pandas as pd
    from google.cloud import bigquery
    from google.oauth2.credentials import Credentials

try:
    from google.cloud import bigquery as _bigquery
    from google.cloud import resourcemanager_v3 as _resourcemanager_v3

    _BIGQUERY_AVAILABLE = True
except ImportError:
    _BIGQUERY_AVAILABLE = False


_FREE_TIER_BYTES = 1_000_000_000_000  # 1 TB


def _require_bigquery_deps() -> None:
    if not _BIGQUERY_AVAILABLE:
        raise ImportError(
            "DataEngine's BigQuery/OAuth features require the optional 'bigquery' extra. "
            "Install with: pip install 'foe[bigquery]'"
        )


def _format_bytes(n: int) -> str:
    if n < 1_000:
        return f"{n} B"
    if n < 1_000_000:
        return f"{n / 1_000:.1f} KB"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f} MB"
    return f"{n / 1_000_000_000:.2f} GB"


class DataEngine:
    """
    BigQuery connectivity + GA4 extraction, decoupled from any UI framework.
    Construct via from_credentials()/from_client() once a caller has
    obtained credentials however fits its own auth flow (build_auth_url/
    exchange_code below, or any other means -- a service account, an
    already-built bigquery.Client, etc.).
    """

    def __init__(self, client: Optional[bigquery.Client] = None,
                 credentials: Optional[Credentials] = None, project: Optional[str] = None):
        _require_bigquery_deps()
        self._client_obj, self._credentials, self._project = client, credentials, project

    @property
    def _client(self) -> bigquery.Client:
        # Built on first use, so an engine without a project can still list_projects().
        if self._client_obj is None:
            try:
                self._client_obj = _bigquery.Client(
                    credentials=self._credentials, project=self._project)
            except OSError as e:  # no project passed and none in the environment
                raise RuntimeError(f"{e} Pass project= to from_credentials().") from e
        return self._client_obj

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    @classmethod
    def from_credentials(cls, credentials: Credentials, project: Optional[str] = None) -> "DataEngine":
        _require_bigquery_deps()
        return cls(credentials=credentials, project=project)

    @classmethod
    def from_client(cls, client: bigquery.Client) -> "DataEngine":
        """
        Wraps an already-built bigquery.Client (e.g. from a service account
        or Application Default Credentials). list_projects()/cross-project
        list_datasets() are unavailable this way -- they need the raw
        Credentials object, not just a Client scoped to one project; use
        from_credentials() if you need those.
        """
        return cls(client=client)

    # ------------------------------------------------------------------ #
    # OAuth -- framework-free; see foe/data/oauth.py
    # ------------------------------------------------------------------ #

    build_auth_url = staticmethod(_oauth.build_auth_url)
    exchange_code = staticmethod(_oauth.exchange_code)
    refresh_if_expired = staticmethod(_oauth.refresh_if_expired)
    credentials_to_dict = staticmethod(_oauth.credentials_to_dict)
    credentials_from_dict = staticmethod(_oauth.credentials_from_dict)

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #

    def list_projects(self) -> Dict[str, str]:
        """Projects accessible to the current credentials. {project_id: display_name}."""
        if self._credentials is None:
            raise RuntimeError(
                "list_projects() needs the raw Credentials object -- construct DataEngine "
                "via from_credentials() rather than from_client()."
            )
        rm_client = _resourcemanager_v3.ProjectsClient(credentials=self._credentials)
        result = {p.project_id: p.display_name or "" for p in rm_client.search_projects()}
        return dict(sorted(result.items()))

    def list_datasets(self, project: Optional[str] = None) -> Dict[str, str]:
        """Datasets in `project` (default: the engine's own project). {dataset_id: friendly_name}."""
        if project and project != getattr(self._client_obj, "project", self._project):
            if self._credentials is None:
                raise RuntimeError(
                    "Listing datasets in a different project needs the raw Credentials object "
                    "-- construct DataEngine via from_credentials() rather than from_client()."
                )
            client = _bigquery.Client(credentials=self._credentials, project=project)
        else:
            client = self._client
        result = {d.dataset_id: d.friendly_name or "" for d in client.list_datasets()}
        return dict(sorted(result.items()))

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #

    def dry_run(self, sql: str) -> QueryCostEstimate:
        """Estimated bytes scanned via a BigQuery dry run. Does NOT work for
        scripts containing DDL/DML (e.g. SequentialExtractionParams output) --
        see QueryCostEstimate.is_dml."""
        try:
            job_config = _bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
            job = self._client.query(sql, job_config=job_config)
            bytes_processed = job.total_bytes_processed or 0
            gb = bytes_processed / 1e9
            return QueryCostEstimate(
                bytes_processed=bytes_processed,
                gb_processed=round(gb, 2),
                display=_format_bytes(bytes_processed),
                free_tier_pct=round((gb / (_FREE_TIER_BYTES / 1e9)) * 100, 3),
                is_dml=False,
                error=None,
            )
        except Exception as e:
            err_str = str(e)
            is_dml = any(kw in err_str.upper()
                         for kw in ("DDL", "DML", "SCRIPT", "CREATE", "INSERT"))
            return QueryCostEstimate(
                bytes_processed=0,
                gb_processed=0.0,
                display="N/A",
                free_tier_pct=0.0,
                is_dml=is_dml,
                error=err_str,
            )

    def run(self, sql: str) -> pd.DataFrame:
        """Executes SQL and returns a DataFrame."""
        return self._client.query(sql).result().to_dataframe()

    def preview(self, sql: str, limit: int = 25) -> pd.DataFrame:
        """Strips a trailing semicolon, appends LIMIT unless the last line has
        one, runs the query. Pure SELECT queries only (no DDL/DML scripts)."""
        clean = sql.rstrip().rstrip(";")
        last_line = clean.upper().rsplit("\n", 1)[-1]
        if "LIMIT" not in last_line:
            clean = clean + f"\nLIMIT {limit}"
        return self.run(clean)

    def create_scan_session(self, create_temp_table_sql: str) -> str:
        """Runs a `CREATE TEMP TABLE ... AS SELECT ...` with a BigQuery session
        enabled and returns the session_id, so later queries can read that temp
        table via run_in_session."""
        job_config = _bigquery.QueryJobConfig(create_session=True)
        job = self._client.query(create_temp_table_sql, job_config=job_config)
        job.result()
        return job.session_info.session_id

    def run_in_session(self, sql: str, session_id: str) -> pd.DataFrame:
        """Runs `sql` against an existing BigQuery session (e.g. to read a TEMP
        TABLE created by create_scan_session)."""
        job_config = _bigquery.QueryJobConfig(
            connection_properties=[_bigquery.ConnectionProperty(
                key="session_id", value=session_id)]
        )
        job = self._client.query(sql, job_config=job_config)
        return job.result().to_dataframe()

    def run_shared_scan(self, create_temp_sql: str, select_sqls: Dict[str, str]) -> Dict[str, pd.DataFrame]:
        """Materializes a shared scan once (via a BigQuery session), then runs
        each labeled SELECT against it in that session -- e.g.
        {"binomial": df, "continuous": df} -- billing the big scan only once."""
        session_id = self.create_scan_session(create_temp_sql)
        return {label: self.run_in_session(sql, session_id) for label, sql in select_sqls.items()}

    def monthly_usage(self, dataset: str, project: Optional[str] = None) -> UsageReport:
        """
        Queries INFORMATION_SCHEMA.JOBS_BY_PROJECT for bytes processed this
        calendar month and derives remaining 1TB free-tier budget.
        INFORMATION_SCHEMA queries are themselves free.
        """
        project = project or self._client.project
        result = dict(
            used_bytes=0,
            used_gb=0.0,
            used_display="0 B",
            remaining_bytes=_FREE_TIER_BYTES,
            remaining_gb=round(_FREE_TIER_BYTES / 1e9, 2),
            remaining_display=_format_bytes(_FREE_TIER_BYTES),
            used_pct=0.0,
            free_tier_bytes=_FREE_TIER_BYTES,
            permission_denied=False,
            error=None,
        )
        try:
            region = self._dataset_region(dataset, project)
            sql = f"""
SELECT IFNULL(SUM(total_bytes_processed), 0) AS bytes_used
FROM `{region}`.INFORMATION_SCHEMA.JOBS_BY_PROJECT
WHERE DATE(creation_time) >= DATE_TRUNC(CURRENT_DATE(), MONTH)
  AND job_type = 'QUERY'
  AND state = 'DONE'
  AND cache_hit = FALSE
"""
            rows = list(self._client.query(sql).result())
            used = int(rows[0]["bytes_used"]) if rows else 0
            remaining = max(_FREE_TIER_BYTES - used, 0)
            result.update(
                used_bytes=used,
                used_gb=round(used / 1e9, 2),
                used_display=_format_bytes(used),
                remaining_bytes=remaining,
                remaining_gb=round(remaining / 1e9, 2),
                remaining_display=_format_bytes(remaining),
                used_pct=min(round((used / _FREE_TIER_BYTES) * 100, 2), 100.0),
            )
        except Exception as e:
            err = str(e)
            result["error"] = err
            result["permission_denied"] = (
                "ACCESS_DENIED" in err.upper()
                or "PERMISSION_DENIED" in err.upper()
                or "does not have bigquery.jobs.list" in err
            )
        return UsageReport(**result)

    def _dataset_region(self, dataset_id: str, project: Optional[str] = None) -> str:
        """INFORMATION_SCHEMA region prefix for a dataset's location, e.g. 'EU' -> 'region-eu'.
        Falls back to 'region-eu' on error."""
        try:
            ds = self._client.get_dataset(
                f"{project or self._client.project}.{dataset_id}")
            return f"region-{ds.location.lower()}"
        except Exception:
            return "region-eu"

    # ------------------------------------------------------------------ #
    # Extraction recipes
    # ------------------------------------------------------------------ #

    def extract_baseline(self, params: BaselineExtractionParams, limit: int = 0) -> pd.DataFrame:
        return self.run(_experiments_sql.build_baseline(params, limit=limit))

    def extract_binomial(self, params: BinomialExtractionParams, limit: int = 0) -> pd.DataFrame:
        return self.run(_experiments_sql.build_binomial(params, limit=limit))

    def extract_continuous(self, params: ContinuousExtractionParams, limit: int = 0) -> pd.DataFrame:
        return self.run(_experiments_sql.build_continuous(params, limit=limit))

    def extract_interaction(
        self, params: InteractionExtractionParams, limit: int = 0, use_shared_scan: bool = False
    ) -> pd.DataFrame:
        """
        Interaction export. use_shared_scan reads events_* once and builds
        every CTE from that scan, instead of scanning once per CTE (exposures,
        transactions, add-to-cart, each custom KPI). Same output either way;
        dry_run both SQL variants to see which bills less for a given dataset.
        """
        if not use_shared_scan:
            return self.run(_experiments_sql.build_interaction(params, limit=limit))
        shared_select = _experiments_sql.build_shared_scan_select(
            params.connection.project,
            params.connection.dataset,
            params.date_range.start_date.isoformat(),
            params.date_range.end_date.isoformat(),
            params.param_key,
            need_geo_country=_experiments_sql.experiment_shared_scan_needs_geo_country(
                params, None),
            event_param_keys=tuple(
                _experiments_sql.experiment_shared_scan_param_keys(params, None)),
            revenue_source=params.revenue_source,
            revenue_param=params.revenue_param,
        )
        cte_chain = _experiments_sql.build_interaction_from_shared_scan(params)
        return self.run(_experiments_sql.build_experiment_single_output_sql(shared_select, cte_chain, limit=limit))

    def extract_sequential(self, params: SequentialExtractionParams) -> pd.DataFrame:
        """
        Runs the sequential-test script (creates/updates a persistent
        cumulative table as a side effect) and returns its final aggregation.
        This is a multi-statement script, not a pure SELECT -- dry_run() will
        report is_dml=True rather than a cost estimate; there is no
        preview()-safe variant.
        """
        return self.run(_experiments_sql.build_sequential(params))

    def extract_variants_seen(self, params: UnitExtractionParams) -> List[VariantsSeen]:
        """
        An experiment's users per combination of variants they were exposed to, for
        ``foe.analysis.check_unit_counts``. A user in more than one variant is invisible in the
        other exports, which keep each user's first exposure. Reads the event parameters of the
        date range in a scan of its own; users without a user_pseudo_id are not counted.
        """
        found = self.run(_experiments_sql.build_variants_seen(params))
        return [VariantsSeen(variants=json.loads(v), units=int(n))
                for v, n in zip(found["variants"], found["units"])]

    def extract_combined_experiment(
        self,
        binomial: Optional[BinomialExtractionParams] = None,
        continuous: Optional[ContinuousExtractionParams] = None,
        limit: int = 0,
    ) -> Dict[str, pd.DataFrame]:
        """
        Extracts binomial and/or continuous experiment data. When both are
        given, they must share connection, date_range, param_key, revenue_source
        and revenue_param -- the underlying
        events_* scan is materialized once (via a BigQuery session) and both
        outputs are read from it, billing the scan a single time instead of
        twice.
        """
        if binomial is None and continuous is None:
            raise ValueError("At least one of binomial or continuous must be given.")
        if binomial is not None and continuous is not None:
            if (
                binomial.connection != continuous.connection
                or binomial.date_range != continuous.date_range
                or binomial.param_key != continuous.param_key
                or binomial.revenue_source != continuous.revenue_source
                or binomial.revenue_param != continuous.revenue_param
            ):
                raise ValueError(
                    "binomial and continuous must share the same connection, date_range, "
                    "param_key, revenue_source and revenue_param to be extracted from a "
                    "single shared scan (the scan is built from whichever one is passed as "
                    "`binomial` -- a mismatched `continuous` would otherwise be silently "
                    "queried against the wrong project/dataset or revenue definition)."
                )

        anchor = binomial or continuous
        shared_select = _experiments_sql.build_shared_scan_select(
            anchor.connection.project,
            anchor.connection.dataset,
            anchor.date_range.start_date.isoformat(),
            anchor.date_range.end_date.isoformat(),
            anchor.param_key,
            need_geo_country=_experiments_sql.experiment_shared_scan_needs_geo_country(
                binomial, continuous),
            event_param_keys=tuple(
                _experiments_sql.experiment_shared_scan_param_keys(binomial, continuous)),
            revenue_source=anchor.revenue_source,
            revenue_param=anchor.revenue_param,
        )

        if binomial is not None and continuous is not None:
            temp_table_sql = _experiments_sql.build_experiment_shared_scan_temp_table_sql(
                shared_select)
            select_sqls = {
                "binomial": _experiments_sql.build_experiment_session_output_sql(
                    _experiments_sql.build_binomial_from_shared_scan(binomial), limit=limit
                ),
                "continuous": _experiments_sql.build_experiment_session_output_sql(
                    _experiments_sql.build_continuous_from_shared_scan(continuous), limit=limit
                ),
            }
            return self.run_shared_scan(temp_table_sql, select_sqls)

        cte_chain = (
            _experiments_sql.build_binomial_from_shared_scan(binomial)
            if binomial is not None
            else _experiments_sql.build_continuous_from_shared_scan(continuous)
        )
        sql = _experiments_sql.build_experiment_single_output_sql(
            shared_select, cte_chain, limit=limit)
        label = "binomial" if binomial is not None else "continuous"
        return {label: self.run(sql)}

    def extract_event_log(self, params: EventLogExtractionParams, limit: int = 0) -> pd.DataFrame:
        """Raw GA4 event rows shaped for process mining (one row per case/activity/timestamp)."""
        return self.run(_event_log_sql.build_event_log(params, limit=limit))

    def preview_columns(
        self, params: EventLogExtractionParams, sample_rows: int = 20, sample_days: int = 1
    ) -> pd.DataFrame:
        """
        Cheap sample of build_event_log()'s output columns, for a caller to check data is
        actually present before committing to a full extract_event_log() run -- meant to run
        eagerly in a UI, unlike the explicit extraction call, so the row count is
        hard-capped and the scanned window narrowed to sample_days (see
        build_event_log_preview for why: LIMIT alone doesn't shrink what a wildcard-table scan
        bills, and BigQuery doesn't support TABLESAMPLE on wildcard tables).
        """
        sql = _event_log_sql.build_event_log_preview(
            params, sample_rows=sample_rows, sample_days=sample_days)
        return self.run(sql)

    def extract_timeseries(self, params: TimeSeriesExtractionParams, limit: int = 0) -> pd.DataFrame:
        """Daily time series for ForecastingEngine's date_col/conversions_col/revenue_col contract."""
        return self.run(_timeseries_sql.build_timeseries(params, limit=limit))

    # ------------------------------------------------------------------ #
    # Auto-detect helpers
    # ------------------------------------------------------------------ #
    # All three sample a short recent window rather than the full (possibly
    # months-long) date range -- what they're looking for (a variant string,
    # a known KPI event, an event name) is stable over the course of an
    # experiment, so scanning the whole range buys no extra accuracy, only
    # extra cost.

    def autodetect_variants(
        self,
        connection: BQConnectionConfig,
        start_date: date,
        end_date: date,
        param_key: str,
        prefix: str,
        sample_days: int = 1,
    ) -> List[str]:
        sample_start, sample_end = _sample_recent_window(
            start_date, end_date, sample_days)
        sql = _experiments_sql.build_autodetect_variants_query(
            connection.project, connection.dataset, sample_start.isoformat(
            ), sample_end.isoformat(), param_key, prefix
        )
        df = self.run(sql)
        return df["variant_string"].tolist() if not df.empty else []

    def autodetect_event_names(
        self,
        connection: BQConnectionConfig,
        start_date: date,
        end_date: date,
        limit: int = 100,
        sample_days: int = 2,
    ) -> List[str]:
        sample_start, sample_end = _sample_recent_window(
            start_date, end_date, sample_days)
        sql = _experiments_sql.build_autodetect_event_names_query(
            connection.project, connection.dataset, sample_start.isoformat(), sample_end.isoformat(), limit
        )
        df = self.run(sql)
        return df["event_name"].tolist() if not df.empty else []

    def autodetect_kpis(
        self, connection: BQConnectionConfig, start_date: date, end_date: date, sample_days: int = 2
    ) -> List[str]:
        sample_start, sample_end = _sample_recent_window(
            start_date, end_date, sample_days)
        sql = _experiments_sql.build_autodetect_kpi_query(
            connection.project, connection.dataset, sample_start.isoformat(), sample_end.isoformat()
        )
        df = self.run(sql)
        return df["event_name"].tolist() if not df.empty else []


def _sample_recent_window(start_date: date, end_date: date, days: int) -> Tuple[date, date]:
    """Clamps to [end_date - days, end_date] (inclusive: days + 1 daily tables)
    within [start_date, end_date]. Only auto-detect probes use this narrower
    window; the actual extraction query keeps the full range."""
    start_dt = max(end_date - timedelta(days=days), start_date)
    return start_dt, end_date
