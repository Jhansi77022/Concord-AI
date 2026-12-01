"""
Pydantic models.

Two jobs:
1. Structured outputs for CrewAI tasks (`output_pydantic`) so each agent
   is forced to return parseable fields instead of free text we'd have
   to regex out of an LLM reply.
2. Request/response models for the FastAPI layer.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Structured task outputs (one per agent)
# --------------------------------------------------------------------------


class PriorityAssessment(BaseModel):
    """Output of the Patient Priority Agent."""

    triage_level: int = Field(..., ge=1, le=5, description="ESI-style 1 (most urgent) to 5 (least urgent)")
    triage_category: Literal[
        "Resuscitation", "Emergent", "Urgent", "Less Urgent", "Non-Urgent"
    ]
    recommended_ward: Literal["Emergency", "ICU", "General", "Pediatrics", "Maternity"]
    required_specialty: str = Field(..., description="e.g. 'Critical Care', 'Pediatrics'")
    required_equipment: list[str] = Field(default_factory=list)
    rationale: str


class BedAllocationResult(BaseModel):
    """Output of the Bed Allocation Agent."""

    bed_found: bool
    bed_id: Optional[str] = None
    ward: Optional[str] = None
    fallback_ward_used: bool = False
    rationale: str


class StaffAllocationResult(BaseModel):
    """Output of the Staff Coordination Agent."""

    staff_found: bool
    staff_id: Optional[str] = None
    staff_name: Optional[str] = None
    role: Optional[str] = None
    rationale: str


class ResourceOptimizationResult(BaseModel):
    """Output of the Resource Optimization Agent."""

    equipment_reserved: list[str] = Field(default_factory=list)
    equipment_unavailable: list[str] = Field(default_factory=list)
    predicted_shortages: list[str] = Field(default_factory=list)
    optimization_notes: str


class SupervisorDecision(BaseModel):
    """Final, reviewed output of the Supervisor Agent."""

    approved: bool
    final_bed_id: Optional[str] = None
    final_staff_id: Optional[str] = None
    conflicts_found: list[str] = Field(default_factory=list)
    conflict_resolution: str = ""
    estimated_wait_minutes: int = Field(..., ge=0)
    escalation_required: bool = False
    summary: str


# --------------------------------------------------------------------------
# API models
# --------------------------------------------------------------------------


class Vitals(BaseModel):
    heart_rate_bpm: Optional[int] = None
    systolic_bp: Optional[int] = None
    diastolic_bp: Optional[int] = None
    spo2_pct: Optional[int] = None
    temperature_c: Optional[float] = None
    respiratory_rate: Optional[int] = None


class PatientCaseIn(BaseModel):
    name: str
    age: int = Field(..., ge=0, le=130)
    chief_complaint: str
    symptoms: str = Field(..., description="Free-text symptom description")
    vitals: Vitals = Field(default_factory=Vitals)
    notes: Optional[str] = None


class AgentStep(BaseModel):
    agent: str
    output: str


class CaseResult(BaseModel):
    case_id: str
    patient_name: str
    submitted_at: str
    priority: Optional[PriorityAssessment] = None
    bed: Optional[BedAllocationResult] = None
    staffing: Optional[StaffAllocationResult] = None
    resources: Optional[ResourceOptimizationResult] = None
    decision: Optional[SupervisorDecision] = None
    agent_trace: list[AgentStep] = Field(default_factory=list)
    status: Literal["processing", "completed", "failed"] = "processing"
    error: Optional[str] = None
