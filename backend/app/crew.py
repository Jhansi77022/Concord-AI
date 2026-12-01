"""
Assembles the 5-agent Crew and exposes `run_case`, which the FastAPI
layer calls for each new patient case.

Process.sequential is used deliberately over CrewAI's hierarchical
process: the problem statement calls for the Supervisor to be one of
the five named agents reviewing the others' work, rather than an
invisible manager orchestrating them, so each step's output is passed
forward as context and the Supervisor task runs last with visibility
into everything before it.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from crewai import Crew, Process

from .agents import build_agents
from .data_store import hospital
from .schemas import (
    AgentStep,
    BedAllocationResult,
    CaseResult,
    PatientCaseIn,
    PriorityAssessment,
    ResourceOptimizationResult,
    StaffAllocationResult,
    SupervisorDecision,
)
from .tasks import build_tasks


def _format_vitals(case: PatientCaseIn) -> str:
    v = case.vitals
    parts = []
    if v.heart_rate_bpm is not None:
        parts.append(f"HR {v.heart_rate_bpm} bpm")
    if v.systolic_bp is not None and v.diastolic_bp is not None:
        parts.append(f"BP {v.systolic_bp}/{v.diastolic_bp} mmHg")
    if v.spo2_pct is not None:
        parts.append(f"SpO2 {v.spo2_pct}%")
    if v.temperature_c is not None:
        parts.append(f"Temp {v.temperature_c}°C")
    if v.respiratory_rate is not None:
        parts.append(f"RR {v.respiratory_rate}/min")
    return ", ".join(parts) if parts else "not recorded"


def run_case(case: PatientCaseIn) -> CaseResult:
    case_id = hospital.new_case_id()
    submitted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    result = CaseResult(
        case_id=case_id,
        patient_name=case.name,
        submitted_at=submitted_at,
        status="processing",
    )
    # Make the in-progress case visible to GET /cases immediately.
    hospital.save_case(case_id, result.model_dump())

    agents = build_agents()
    tasks = build_tasks(agents)

    max_rpm_env = int(os.getenv("CREW_MAX_RPM", "4"))
    crew = Crew(
        agents=[agents["priority"], agents["bed"], agents["staff"], agents["resource"], agents["supervisor"]],
        tasks=[tasks["priority"], tasks["bed"], tasks["staff"], tasks["resource"], tasks["supervisor"]],
        process=Process.sequential,
        max_rpm=max_rpm_env if max_rpm_env > 0 else None,
        verbose=True,
    )

    inputs = {
        "case_id": case_id,
        "patient_name": case.name,
        "age": case.age,
        "chief_complaint": case.chief_complaint,
        "symptoms": case.symptoms,
        "vitals": _format_vitals(case),
        "notes": case.notes or "none",
    }

    try:
        crew_output = crew.kickoff(inputs=inputs)

        trace: list[AgentStep] = []
        for task_output in crew_output.tasks_output:
            trace.append(AgentStep(agent=task_output.agent, output=task_output.raw))

        priority_out = tasks["priority"].output.pydantic
        bed_out = tasks["bed"].output.pydantic
        staff_out = tasks["staff"].output.pydantic
        resource_out = tasks["resource"].output.pydantic
        supervisor_out = tasks["supervisor"].output.pydantic

        result = CaseResult(
            case_id=case_id,
            patient_name=case.name,
            submitted_at=submitted_at,
            priority=priority_out if isinstance(priority_out, PriorityAssessment) else None,
            bed=bed_out if isinstance(bed_out, BedAllocationResult) else None,
            staffing=staff_out if isinstance(staff_out, StaffAllocationResult) else None,
            resources=resource_out if isinstance(resource_out, ResourceOptimizationResult) else None,
            decision=supervisor_out if isinstance(supervisor_out, SupervisorDecision) else None,
            agent_trace=trace,
            status="completed",
        )
    except Exception as exc:  # noqa: BLE001 - surface any LLM/tool failure to the API caller
        result.status = "failed"
        msg = (str(exc) or str(getattr(exc, "message", ""))).strip()
        result.error = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

    hospital.save_case(case_id, result.model_dump())
    return result
