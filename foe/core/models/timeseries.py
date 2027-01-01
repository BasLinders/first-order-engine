"""Time-series extraction (forecasting) models."""

from enum import Enum
from typing import List, Optional
from pydantic import Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel

from foe.core.models.extraction import (
    _COUNTRY_FILTER_DESCRIPTION,
    _CUSTOM_KPIS_DESCRIPTION,
    _DEVICE_FILTER_DESCRIPTION,
    _EVENT_SEGMENT_NOTE,
    _REVENUE_PARAM_DESCRIPTION,
    _REVENUE_SOURCE_DESCRIPTION,
    BQConnectionConfig,
    CustomKpis,
    DateRange,
    DeviceFilter,
    RevenueSource,
    UserFilterType,
)


class TimeSeriesMetric(str, Enum):
    """A metric extract_timeseries can compute per day."""

    VISITORS = "visitors"
    CONVERSIONS = "conversions"
    REVENUE = "revenue"
    TRANSACTIONS = "transactions"
    EVENT_COUNT = "event_count"  # distinct users who fired a caller-named event


class TimeSeriesExtractionParams(FoeModel):
    """
    Settings for a daily time-series export -- feeds ForecastingEngine's
    date_col/conversions_col/revenue_col contract directly. Always pulled
    at daily grain: ForecastingEngine resamples to weekly/monthly itself
    (see foe.forecasting.engine), so pulling anything coarser here
    would throw away information for no benefit.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    metrics: List[TimeSeriesMetric] = Field(..., min_length=1)
    conversion_event: str = Field(
        default="purchase",
        description="Event name counted for the 'conversions' metric."
    )
    custom_event_name: Optional[str] = Field(
        default=None,
        description="Required when metrics includes EVENT_COUNT -- the event to count."
    )
    revenue_event: str = Field(
        default="purchase",
        min_length=1,
        description="Event the 'revenue' and 'transactions' metrics read from (default 'purchase').",
    )
    revenue_source: RevenueSource = Field(
        default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(
        default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(
        default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    segment_col: Optional[str] = Field(
        default=None,
        description=(
            "Optional column to split rows by (e.g. 'device.category'), producing one row "
            "per date+segment instead of one row per date."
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
    def check_event_count_has_event_name(self) -> "TimeSeriesExtractionParams":
        if TimeSeriesMetric.EVENT_COUNT in self.metrics and not self.custom_event_name:
            raise ValueError(
                "custom_event_name is required when metrics includes EVENT_COUNT.")
        return self
