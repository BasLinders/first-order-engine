"""Event log extraction (process mining) models."""

from typing import List, Optional
from pydantic import Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel

from foe.core.models.extraction import (
    _COUNTRY_FILTER_DESCRIPTION,
    _DEVICE_FILTER_DESCRIPTION,
    _EVENT_SEGMENT_NOTE,
    BQConnectionConfig,
    DateRange,
    DeviceFilter,
    UserFilterType,
)


class EventLogExtractionParams(FoeModel):
    """
    Settings for a raw GA4 event-log export shaped for process mining: one
    row per (case, activity, timestamp) -- the standard XES-style triple --
    plus any caller-requested attribute columns. No aggregation: downstream
    process-mining tools (e.g. pm4py) expect row-level events, not summaries.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    case_id_col: str = Field(
        default="user_pseudo_id",
        description=(
            "GA4 column identifying a case (default: one case per user, across the whole date "
            "range). Ignored when session_id_param is set."
        ),
    )
    session_id_param: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "A nested event_params key, INT-valued (e.g. 'ga_session_id'), to use as the case "
            "identifier instead of case_id_col -- gives one case per session rather than one "
            "case per user across the whole date range. GA4's session id isn't a flat column, "
            "so it can't be passed via case_id_col; this builds the correlated event_params "
            "lookup instead. Session numbers reset per user and aren't globally unique alone -- "
            "pair with user_id (see include_user_id) to build a composite case key downstream, "
            "the way downstream process-mining tools do. Mutually exclusive with a non-default case_id_col."
        ),
    )
    include_user_id: bool = Field(
        default=True,
        description=(
            "Emit user_pseudo_id as its own 'user_id' column, separate from whatever is used as "
            "case_id. Needed to build a composite case key (user_id + session id) downstream -- "
            "e.g. a process-mining tool whose case-key logic expects both. Only reason to "
            "disable: case_id_col is already user_pseudo_id and a duplicate column adds nothing."
        ),
    )
    activity_col: str = Field(
        default="event_name",
        description="GA4 column identifying an activity. Almost always 'event_name'."
    )
    event_names: List[str] = Field(
        default_factory=list,
        description=(
            "Restrict to these event names (matched against activity_col). "
            "Empty = every event in range."
        ),
    )
    attribute_params: List[str] = Field(
        default_factory=list,
        description=(
            "event_params keys to unnest as extra STRING event-attribute columns (e.g. "
            "['page_location', 'page_title']). Pulls each key's string_value only -- for "
            "int/float/double-valued params (e.g. 'value', 'engagement_time_msec'), use "
            "numeric_attribute_params instead; string_value comes back NULL for those."
        ),
    )
    numeric_attribute_params: List[str] = Field(
        default_factory=list,
        description=(
            "event_params keys to unnest as extra NUMERIC (FLOAT64) event-attribute columns, "
            "e.g. ['value', 'engagement_time_msec']. Reads whichever of "
            "int_value/float_value/double_value is populated, instead of attribute_params' "
            "string_value-only read (which returns NULL for every numeric param)."
        ),
    )
    include_purchase_revenue: bool = Field(
        default=False,
        description=(
            "Add a 'revenue' column from ecommerce.purchase_revenue -- GA4's flat, typed "
            "FLOAT64 purchase-revenue field, populated directly on 'purchase' events (NULL "
            "elsewhere). Preferred over numeric_attribute_params=['value'] for purchase revenue "
            "specifically: it's a top-level column, not an event_params lookup, so there's no "
            "key-matching or typing ambiguity for the field most process-mining revenue "
            "analysis needs (AOV, revenue trend, value-based segmentation)."
        ),
    )
    include_device: bool = Field(
        default=False,
        description="Add a 'device_category' column from device.category (e.g. 'desktop', 'mobile')."
    )
    include_traffic_source: bool = Field(
        default=False,
        description=(
            "Add 'traffic_source' and 'traffic_medium' columns for session-level attribution. "
            "Reads session_traffic_source_last_click.manual_campaign.{source,medium} (session-"
            "scoped last-click, the more correct source for a session_id_param extraction) with "
            "a COALESCE fallback to the event-level traffic_source.{source,medium} struct, which "
            "is present in every GA4 export schema version -- session_traffic_source_last_click "
            "was added later and would otherwise come back NULL against an older export."
        ),
    )
    include_item_category: bool = Field(
        default=False,
        description=(
            "Add a 'category' column: the first item's item_category from the repeated `items` "
            "field. Matches the expression a downstream tool's static SQL template uses for CSV-export "
            "users, so both of that tool's GA4 data paths agree on this column."
        ),
    )
    include_geo: bool = Field(
        default=False,
        description=(
            "Add a 'geo_country' column from geo.country. Unlike include_item_category, this is "
            "populated automatically by GA4's own IP geolocation -- no ecommerce/GTM "
            "implementation work required on the site's part -- so it's a reliably-populated, "
            "low-cardinality segment dimension even on properties where item_category is empty."
        ),
    )
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE
    )
    country_filter: str = Field(
        default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_case_id_source(self) -> "EventLogExtractionParams":
        if self.session_id_param and self.case_id_col != "user_pseudo_id":
            raise ValueError(
                "session_id_param and a custom case_id_col are mutually exclusive -- "
                "session_id_param already determines case_id (as a session-level identifier); "
                "leave case_id_col at its default ('user_pseudo_id') when using session_id_param."
            )
        return self

    @model_validator(mode="after")
    def check_purchase_revenue_needs_purchase_event(self) -> "EventLogExtractionParams":
        # GA4 only ever populates ecommerce.purchase_revenue on 'purchase' events -- if
        # event_names is restricted and doesn't include it, every returned row would carry
        # revenue=NULL, which reads as "the column is broken" rather than "the event that
        # carries it was filtered out".
        if self.include_purchase_revenue and self.event_names and "purchase" not in self.event_names:
            raise ValueError(
                "include_purchase_revenue=True but event_names is restricted and doesn't "
                "include 'purchase' -- GA4 only populates ecommerce.purchase_revenue on "
                "'purchase' events, so every extracted row would come back with revenue=NULL. "
                "Add 'purchase' to event_names, or drop include_purchase_revenue."
            )
        return self
