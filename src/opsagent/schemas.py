"""Pydantic schemas for OpsAgent."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RootCauseEnum(str, Enum):
    """Catalog of known fault root causes plus unknown and normal."""

    STUCK_COOLING_VALVE = "stuck_cooling_valve"
    FAILED_FAN_BELT = "failed_fan_belt"
    SENSOR_DRIFT = "sensor_drift"
    CHILLER_LOW_REFRIGERANT = "chiller_low_refrigerant"
    CLOGGED_FILTER = "clogged_filter"
    VAV_DAMPER_STUCK = "vav_damper_stuck"
    PUMP_CAVITATION = "pump_cavitation"
    SETPOINT_MISCONFIGURATION = "setpoint_misconfiguration"
    UNKNOWN = "unknown"
    NONE = "none"


class PriorityEnum(str, Enum):
    """Standard work order priorities."""

    P1 = "P1"  # Emergency / Critical equipment failure
    P2 = "P2"  # High priority / Performance degradation
    P3 = "P3"  # Medium priority / Maintenance needed
    P4 = "P4"  # Low priority / Advisory or minor tuning


class Asset(BaseModel):
    """Building asset model."""

    asset_id: str
    name: str
    asset_type: str
    location: str
    model: str
    installed_date: str
    status: str


class Alarm(BaseModel):
    """Building telemetry alarm model."""

    alarm_id: str
    asset_id: str
    alarm_type: str
    severity: str
    triggered_at: str
    status: str = "open"
    description: str


class Diagnosis(BaseModel):
    """Structured diagnosis of an alarm investigation."""

    root_cause: RootCauseEnum = Field(
        ...,
        description="Identified root cause from the fixed enum, or 'unknown' if uncertain.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="List of specific observed sensor readings, thresholds, or historical patterns.",
    )
    is_false_alarm: bool = Field(
        default=False,
        description="True if the alarm was a self-resolving spike or transient sensor noise.",
    )


class WorkOrder(BaseModel):
    """Maintenance work order specification."""

    work_order_id: str | None = Field(
        default=None,
        description="Assigned unique identifier for created work orders.",
    )
    asset_id: str = Field(..., description="Target asset identifier.")
    title: str = Field(..., description="Concise summary title of the maintenance work.")
    priority: PriorityEnum = Field(..., description="Priority level P1-P4.")
    root_cause: str = Field(..., description="Diagnosed root cause requiring remediation.")
    steps: list[str] = Field(
        default_factory=list,
        description="Step-by-step remediation procedures retrieved from runbooks.",
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Citations and evidence supporting the work order.",
    )
    approval_token: str | None = Field(
        default=None,
        description="Cryptographic token signed during the human approval step.",
    )
    status: str = Field(
        default="draft",
        description="Status: draft, approved, rejected, or completed.",
    )
    created_at: str | None = Field(
        default=None,
        description="Timestamp of creation.",
    )


class TelemetrySummary(BaseModel):
    """Summary statistics and downsampled series for telemetry queries."""

    asset_id: str
    metric: str
    start: str
    end: str
    count: int
    summary: dict[str, Any]
    series: list[dict[str, Any]]
