"""
Data extraction (BigQuery / GA4) models: connection, date range, filters,
KPIs, and per-analysis experiment extraction params.

foe.data is a deliberate, opt-in exception to this package's "no I/O"
design (see README): it is gated behind the `foe[bigquery]` extra and
isolated from every stats engine. The models below describe *what*
to extract and *how to shape it*; like ContinuousMetricConfig and
ForecastingEngineConfig, they never carry row-level data themselves --
that stays a pandas.DataFrame, produced by DataEngine and handed to the
relevant engine (PretestEngine, ForecastingEngine, or an external
process-mining tool) exactly like a hand-built CSV would be.
"""

from enum import Enum
from datetime import date
from typing import Annotated, List, Optional, Union
from pydantic import AfterValidator, Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel


class BQConnectionConfig(FoeModel):
    """Identifies which BigQuery project/dataset a DataEngine reads from."""

    model_config = ConfigDict(frozen=True)

    project: str = Field(..., min_length=1)
    dataset: str = Field(
        ..., min_length=1, description="GA4 export dataset, e.g. 'analytics_123456789'."
    )
    location: Optional[str] = Field(
        default=None,
        description=(
            "BigQuery location (e.g. 'EU', 'US'). Not currently read by "
            "DataEngine: BigQuery infers each job's location from the dataset "
            "it reads, whatever this is set to."
        ),
    )


class DateRange(FoeModel):
    """An inclusive start/end date pair for a GA4 events_* extraction."""

    model_config = ConfigDict(frozen=True)

    start_date: date
    end_date: date

    @model_validator(mode="after")
    def check_order(self) -> "DateRange":
        if self.start_date > self.end_date:
            raise ValueError(
                f"start_date ({self.start_date}) must be on or before end_date ({self.end_date})."
            )
        return self


class QueryCostEstimate(FoeModel):
    """Result of a BigQuery dry run: a bytes/cost estimate, no rows returned."""

    model_config = ConfigDict(frozen=True)

    bytes_processed: int = Field(..., ge=0)
    gb_processed: float = Field(..., ge=0.0)
    display: str = Field(..., description="Human-readable size, e.g. '482.3 MB'.")
    free_tier_pct: float = Field(
        ..., ge=0.0, description="Percent of the 1 TB monthly free tier this query would consume."
    )
    is_dml: bool = Field(
        default=False,
        description=(
            "True if the dry run failed because the SQL is a DDL/DML script "
            "(dry run only estimates pure SELECT queries) -- see SequentialExtractionParams."
        ),
    )
    error: Optional[str] = None


class UsageReport(FoeModel):
    """Monthly BigQuery free-tier usage, from INFORMATION_SCHEMA.JOBS_BY_PROJECT."""

    model_config = ConfigDict(frozen=True)

    used_bytes: int = Field(..., ge=0)
    used_gb: float = Field(..., ge=0.0)
    used_display: str
    remaining_bytes: int = Field(..., ge=0)
    remaining_gb: float = Field(..., ge=0.0)
    remaining_display: str
    used_pct: float = Field(..., ge=0.0, le=100.0)
    free_tier_bytes: int = Field(..., gt=0)
    permission_denied: bool = Field(
        default=False,
        description="True if the caller lacks bigquery.jobs.list on the project (usage could not be read).",
    )
    error: Optional[str] = None


class MatchStrategy(str, Enum):
    """How a raw GA4 event-param string is matched against a known variant string."""

    EXACT = "exact"
    LIKE = "like"


class UserFilterType(str, Enum):
    """
    Scopes an extraction to a subset of users. CONTAINS/REGEX match a
    page_view's page_location; EVENT matches users who fired a named event
    at least once during the date range -- more robust than a URL match
    whenever the URL itself can't differentiate page types.
    """

    CONTAINS = "contains"
    REGEX = "regex"
    EVENT = "event"


class DeviceFilter(str, Enum):
    """
    Restricts an extraction to one GA4 device.category. ALL (the default)
    applies no filter. Event-level builders (baseline, time series, event
    log) keep only events from that device; experiment builders keep only
    users whose first experiment exposure happened on it (continuous keeps
    its long-standing primary-device rule -- see ContinuousExtractionParams).
    """

    ALL = "all"
    DESKTOP = "desktop"
    MOBILE = "mobile"


_DEVICE_FILTER_DESCRIPTION = (
    "Restrict to one device category ('desktop' or 'mobile'). 'all' (default) applies no filter."
)
_COUNTRY_FILTER_DESCRIPTION = (
    "Restrict to one country, matched case-insensitively against GA4's geo.country -- an "
    "English country name such as 'Netherlands' or 'United States', not an ISO code. "
    "'all' (default) applies no filter."
)
_EVENT_SEGMENT_NOTE = " Applied per event: only events matching the filter are counted."
_EXPOSURE_SEGMENT_NOTE = (
    " Applied per user, on the user's first experiment exposure -- a pre-treatment attribute, "
    "so a user exposed on one device/country who converts on another keeps that conversion."
)


class KpiEvent(FoeModel):
    """
    Maps a GA4 event -- optionally narrowed by one event_params condition --
    to a named KPI: the number of users who fired it. The mapping step that
    lets any site (ecommerce, SaaS, lead-gen) define its own KPIs instead of
    the builders' built-in ecommerce ones. Examples:

      KpiEvent(name="signups", event_name="sign_up")
      KpiEvent(name="trial_starts", event_name="begin_trial")
      KpiEvent(name="pricing_views", event_name="page_view",
               param_key="page_location", param_value="/pricing")

    Each KPI comes out as a column named kpi_<name> (the prefix keeps it
    clear of every built-in column); the baseline's aggregate shape adds
    total_/mobile_/desktop_ in front, like its other columns. In experiment
    exports it respects post_exposure_filter like the built-in KPIs do.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        ...,
        pattern=r"^[A-Za-z][A-Za-z0-9_]{0,59}$",
        description="KPI name (letters, digits, underscore); the output column is kpi_<name>.",
    )
    event_name: str = Field(..., min_length=1,
                            description="GA4 event_name that counts toward this KPI.")
    param_key: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_]+$",
        description="Optional event_params key to narrow the event by (e.g. 'page_location').",
    )
    param_value: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Value param_key's string_value must match -- required together with param_key.",
    )
    param_match: MatchStrategy = Field(
        default=MatchStrategy.LIKE,
        description="'like' (default): param_value is a substring. 'exact': whole-value match.",
    )

    @model_validator(mode="after")
    def check_param_key_and_value_together(self) -> "KpiEvent":
        if (self.param_key is None) != (self.param_value is None):
            raise ValueError(
                "param_key and param_value must be given together (or neither).")
        return self

    @property
    def column(self) -> str:
        return f"kpi_{self.name}"


def _check_unique_kpi_names(kpis: List[KpiEvent]) -> List[KpiEvent]:
    # BigQuery column names are case-insensitive, so 'Signups' and 'signups' collide.
    seen = set()
    for k in kpis:
        key = k.name.lower()
        if key in seen:
            raise ValueError(
                f"custom_kpis has two KPIs named '{k.name}' (names are case-insensitive).")
        seen.add(key)
    return kpis


CustomKpis = Annotated[List[KpiEvent], AfterValidator(_check_unique_kpi_names)]


class RevenueSource(str, Enum):
    """
    Where revenue/transactions are read from on the revenue event.
    ECOMMERCE (default): GA4's ecommerce block -- ecommerce.purchase_revenue,
    ecommerce.transaction_id, ecommerce.total_item_quantity -- populated by a
    standard GA4 ecommerce implementation. EVENT_PARAM: a numeric
    event_params value (revenue_param, GA4's convention is 'value'), for
    sites that send revenue without the ecommerce block (common for SaaS
    and lead-gen); each revenue event then counts as one transaction and
    item quantity is unavailable (NULL).
    """

    ECOMMERCE = "ecommerce"
    EVENT_PARAM = "event_param"


_CUSTOM_KPIS_DESCRIPTION = (
    "Extra KPIs mapped from events -- see KpiEvent. Each adds a kpi_<name> column."
)
_REVENUE_EVENT_DESCRIPTION = (
    "Event that carries transactions and revenue (default 'purchase'). E.g. 'subscribe' for a SaaS "
    "site that only sends revenue on subscription start."
)
_REVENUE_SOURCE_DESCRIPTION = "Where revenue is read from on revenue_event -- see RevenueSource."
_REVENUE_PARAM_DESCRIPTION = (
    "event_params key holding revenue when revenue_source='event_param' (GA4 convention: 'value')."
)


class VariantPair(FoeModel):
    """Maps a human-readable variant label ('A', 'B', ...) to its raw GA4 variant string."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(..., min_length=1)
    string: str = Field(..., min_length=1)


class ExperimentDefinition(FoeModel):
    """One experiment's identity and variant map, used by the *ExtractionParams models below."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str = Field(..., min_length=1)
    prefix: str = Field(
        ...,
        min_length=1,
        description="Substring shared by all this experiment's variant strings, used for LIKE matching.",
    )
    variants: List[VariantPair] = Field(..., min_length=1)


class BaselineOutputType(str, Enum):
    BINOMIAL = "binomial"
    REVENUE = "revenue"


class BaselineOutputShape(str, Enum):
    AGGREGATE = "aggregate"
    DAILY = "daily"
    PER_USER = "per_user"  # revenue only -- one row per order, for pre-test distribution fitting


class BaselineExtractionParams(FoeModel):
    """
    Settings for a site-wide baseline export -- feeds PretestEngine's
    sample-size planning, not a running experiment.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    output_type: BaselineOutputType = BaselineOutputType.BINOMIAL
    output_shape: BaselineOutputShape = BaselineOutputShape.AGGREGATE
    # Adds add-to-cart conversion counts alongside purchase-based ones.
    # Binomial only -- revenue mode has no "conversion" concept to extend.
    kpi_add_to_cart: bool = False
    conversion_event: str = Field(
        default="purchase",
        min_length=1,
        description="Event counted as a conversion in binomial output (e.g. 'sign_up' for a SaaS site).",
    )
    revenue_event: str = Field(default="purchase", min_length=1,
                               description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    # Binomial only, like kpi_add_to_cart.
    custom_kpis: CustomKpis = Field(
        default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE
    )
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_per_user_is_revenue_only(self) -> "BaselineExtractionParams":
        if (
            self.output_shape == BaselineOutputShape.PER_USER
            and self.output_type != BaselineOutputType.REVENUE
        ):
            raise ValueError(
                "output_shape='per_user' is only meaningful for output_type='revenue'.")
        return self


class BinomialExtractionParams(FoeModel):
    """Settings for a binomial (conversion-rate) experiment export."""

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(
        ...,
        min_length=1,
        description="GA4 event-param key carrying the variant string, e.g. 'exp_variant_string'.",
    )
    match_strategy: MatchStrategy
    # Exactly one -- unlike InteractionExtractionParams, this builder
    # processes a single experiment per call (build_binomial only ever
    # reads experiments[0]). A list of length > 1 would silently have its
    # extra entries ignored, so it's capped at 1 here rather than left to
    # surprise a caller who reasonably assumed a list meant "one or more".
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    post_exposure_filter: bool = True
    # KPI toggles -- zero-cost group on the shared scan (build_binomial's
    # raw-table path scans again for transactions, add-to-cart and devices)
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False  # legacy one-off; prefer custom_kpis
    kpi_device_split: bool = True
    # KPI toggles -- cost-warning group (adds a page_view scan). Built-in
    # KpiEvent mappings for a Magento-style shop: login = a page_view of
    # '/customer/account/login', create account = '/customer/account/register',
    # iDEAL = add_payment_info with payment_type 'iDEAL'. They keep their
    # historical output columns; for anything else, use custom_kpis.
    kpi_login: bool = False
    kpi_create_account: bool = False
    revenue_event: str = Field(default="purchase", min_length=1,
                               description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(
        default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE
    )
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)


class ContinuousQueryMode(str, Enum):
    ALL_USERS = "all_users"
    REVENUE_ONLY = "revenue_only"


class ContinuousExtractionParams(FoeModel):
    """Settings for a continuous-metric (revenue/AOV) experiment export."""

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    match_strategy: MatchStrategy
    # Exactly one -- see BinomialExtractionParams.experiments for why.
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL,
        description=(
            _DEVICE_FILTER_DESCRIPTION
            + " Applied per user on their primary device (whichever of desktop/mobile they fired "
            "more events on across the date range) -- unlike the other experiment exports, "
            "which use the device of the first exposure."
        ),
    )
    query_mode: ContinuousQueryMode = ContinuousQueryMode.ALL_USERS
    post_exposure_filter: bool = True
    revenue_event: str = Field(default="purchase", min_length=1,
                               description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)


class SequentialExtractionParams(FoeModel):
    """
    Settings for a sequential-test export. Unlike the other extraction
    modes, this compiles to a full DDL/DML script (it creates/reads a
    persistent cumulative table), not a pure SELECT -- BigQuery dry run
    cannot cost it (see QueryCostEstimate.is_dml).
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    # Exactly one -- see BinomialExtractionParams.experiments for why.
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    use_persistence: bool = True
    reset_cumulative_data: bool = False
    cumulative_table: str = Field(
        default="",
        description=(
            "Fully-qualified 'project.dataset.table' to persist cumulative results to. "
            "Defaults to a placeholder table name when omitted."
        ),
    )
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False  # legacy one-off; prefer custom_kpis
    kpi_device_split: bool = True
    kpi_login: bool = False
    kpi_create_account: bool = False
    revenue_event: str = Field(default="purchase", min_length=1,
                               description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    # With use_persistence, each KPI is a column in the cumulative table:
    # changing the KPI set needs reset_cumulative_data or a new cumulative_table.
    custom_kpis: CustomKpis = Field(
        default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL,
        description=(
            _DEVICE_FILTER_DESCRIPTION
            + _EXPOSURE_SEGMENT_NOTE
            + " With use_persistence, changing a filter between runs mixes segments in the "
            "cumulative table -- set reset_cumulative_data when you change it."
        ),
    )
    country_filter: str = Field(
        default="all",
        description=(
            _COUNTRY_FILTER_DESCRIPTION
            + _EXPOSURE_SEGMENT_NOTE
            + " With use_persistence, changing a filter between runs mixes segments in the "
            "cumulative table -- set reset_cumulative_data when you change it."
        ),
    )


class UnitExtractionParams(FoeModel):
    """
    Settings for counting an experiment's users per combination of variants they were exposed to
    (``DataEngine.extract_variants_seen``). With the settings of an export, the same users.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    match_strategy: MatchStrategy
    # Exactly one -- see BinomialExtractionParams.experiments for why.
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE
    )
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)


class InteractionExtractionParams(FoeModel):
    """
    Settings for an interaction export -- classifies users by which
    combination of two-or-more experiments' variants they were exposed to.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    experiments: List[ExperimentDefinition] = Field(
        ...,
        min_length=2,
        description="Two or more experiments; each experiment's variants must be labeled 'A' and 'B'.",
    )
    match_strategy: MatchStrategy = Field(
        default=MatchStrategy.EXACT,
        description=(
            "'exact' (default): a variant string must equal the GA4 value. 'like': it only has to "
            "appear in it, and exposures are scoped by each experiment's prefix -- the same "
            "semantics as BinomialExtractionParams.match_strategy."
        ),
    )
    post_exposure_filter: bool = Field(
        default=False,
        description=(
            "Count KPI events (transactions, add-to-cart, custom_kpis) only at or after the user's "
            "first exposure to any of the experiments. Off by default here -- unlike the other "
            "experiment exports -- so existing interaction outputs don't change; turning it on is "
            "the more accurate choice."
        ),
    )
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    revenue_event: str = Field(default="purchase", min_length=1,
                               description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(
        default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE
    )
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_each_experiment_has_a_and_b_variants(self) -> "InteractionExtractionParams":
        # build_interaction's classification CASE WHEN looks up each
        # experiment's 'A'/'B'-labeled variant strings specifically, and an
        # experiment with neither label contributes '' to every user's
        # combined label. A typo'd or differently-labeled variant (e.g.
        # 'Control'/'Treatment' instead of 'A'/'B') wouldn't error -- that
        # experiment would silently drop out of every combination, and if no
        # experiment had the labels, every user would classify as '' and be
        # excluded by the final WHERE clause.
        for exp in self.experiments:
            labels = {v.label for v in exp.variants}
            if not {"A", "B"}.issubset(labels):
                raise ValueError(
                    f"Experiment '{exp.experiment_id}' must have variants labeled 'A' and 'B' "
                    f"for interaction classification -- got labels {sorted(labels)}."
                )
        return self


ExperimentExtractionParams = Union[
    BinomialExtractionParams,
    ContinuousExtractionParams,
    SequentialExtractionParams,
    InteractionExtractionParams,
]
