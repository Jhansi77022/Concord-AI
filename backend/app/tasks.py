"""
Tasks for one patient case, run sequentially so each agent sees the
previous agents' work as context (CrewAI passes prior task outputs to
any task listed in its `context`).

Placeholders like {case_id} are filled by Crew.kickoff(inputs=...).
"""

from crewai import Agent, Task

from .schemas import (
    BedAllocationResult,
    PriorityAssessment,
    ResourceOptimizationResult,
    StaffAllocationResult,
    SupervisorDecision,
)

CASE_BRIEF = (
    "Case ID: {case_id}\n"
    "Patient: {patient_name}, age {age}\n"
    "Chief complaint: {chief_complaint}\n"
    "Symptoms: {symptoms}\n"
    "Vitals: {vitals}\n"
    "Additional notes: {notes}\n"
)


def build_tasks(agents: dict[str, Agent]) -> dict[str, Task]:
    priority_task = Task(
        description=(
            CASE_BRIEF
            + "\nAssess this case's urgency. Decide an ESI-style triage "
            "level 1-5 (1=most urgent, e.g. resuscitation, 5=least "
            "urgent), the triage category, the single most appropriate "
            "ward (must be one of: Emergency, ICU, General, Pediatrics, "
            "Maternity), the clinical specialty needed (must be one of: "
            "Emergency Medicine, Critical Care, Internal Medicine, "
            "Pediatrics, Obstetrics, General Surgery), and any equipment "
            "this case will likely need from: ventilator, defibrillator, "
            "infusion_pump, portable_xray, cardiac_monitor, crash_cart. "
            "You may call Get Resource Shortage Report to sanity-check "
            "against current hospital pressure, but your triage decision "
            "must be based on clinical urgency, not bed availability."
        ),
        expected_output=(
            "A structured triage assessment with triage_level, "
            "triage_category, recommended_ward, required_specialty, "
            "required_equipment, and a short clinical rationale."
        ),
        agent=agents["priority"],
        output_pydantic=PriorityAssessment,
    )

    bed_task = Task(
        description=(
            "Using the Patient Priority Agent's recommended ward and "
            "urgency for case {case_id}, call Check Bed Availability for "
            "that ward. If no bed is free there, consider one clinically "
            "sensible fallback ward (e.g. Emergency -> General for a "
            "stable patient; General -> ICU if it's actually the "
            "specialty match) and check that ward too. Once you find a "
            "free bed, call Allocate Bed to reserve it for {case_id}. If "
            "truly nothing is available anywhere reasonable, report "
            "bed_found=false rather than inventing a bed ID."
        ),
        expected_output=(
            "A structured result with bed_found, bed_id, ward, "
            "fallback_ward_used, and rationale."
        ),
        agent=agents["bed"],
        context=[priority_task],
        output_pydantic=BedAllocationResult,
    )

    staff_task = Task(
        description=(
            "Using the Patient Priority Agent's required specialty for "
            "case {case_id}, call Check Staff Availability for that "
            "specialty (optionally narrowed to the ward the Bed "
            "Allocation Agent assigned). Once you find an available "
            "staff member, call Assign Staff to assign them to "
            "{case_id}. If nobody in that specialty is free, report "
            "staff_found=false rather than assigning the wrong "
            "specialty."
        ),
        expected_output=(
            "A structured result with staff_found, staff_id, "
            "staff_name, role, and rationale."
        ),
        agent=agents["staff"],
        context=[priority_task],
        output_pydantic=StaffAllocationResult,
    )

    resource_task = Task(
        description=(
            "For case {case_id}, take the required_equipment list from "
            "the Patient Priority Agent's assessment. For each item, "
            "call Reserve Equipment (quantity 1) directly — it checks "
            "availability and reserves in one step; list anything that "
            "could not be reserved. Then call Get Resource Shortage Report "
            "and list any pools at warning/critical level as "
            "predicted_shortages, regardless of whether they relate to "
            "this specific case — this is also how the hospital gets "
            "early warning of systemic shortages."
        ),
        expected_output=(
            "A structured result with equipment_reserved, "
            "equipment_unavailable, predicted_shortages, and "
            "optimization_notes."
        ),
        agent=agents["resource"],
        context=[priority_task, bed_task, staff_task],
        output_pydantic=ResourceOptimizationResult,
    )

    supervisor_task = Task(
        description=(
            "Review the full allocation plan assembled for case "
            "{case_id} by the Patient Priority, Bed Allocation, Staff "
            "Coordination, and Resource Optimization Agents above. Call "
            "Get Full Resource Snapshot to independently verify their "
            "claims. Check specifically for: (1) a bed or staff member "
            "reported as assigned that the snapshot shows as still "
            "available elsewhere or inconsistent (treat as a possible "
            "stale read, not fatal, but note it); (2) an allocation that "
            "doesn't match the stated triage urgency (e.g. a triage "
            "level 1 case given no bed while lower-urgency cases might "
            "hold one); (3) any predicted shortage from the Resource "
            "Optimization Agent that should block or delay this "
            "allocation. Resolve any conflicts you find, decide whether "
            "to approve the plan as-is, and give an honest "
            "estimated_wait_minutes (0 if bed+staff were both secured "
            "now; otherwise your best estimate of the delay). Set "
            "escalation_required=true if a triage level 1 or 2 case "
            "could not be fully resourced."
        ),
        expected_output=(
            "A structured final decision with approved, final_bed_id, "
            "final_staff_id, conflicts_found, conflict_resolution, "
            "estimated_wait_minutes, escalation_required, and a short "
            "plain-language summary for the care team."
        ),
        agent=agents["supervisor"],
        context=[priority_task, bed_task, staff_task, resource_task],
        output_pydantic=SupervisorDecision,
    )

    return {
        "priority": priority_task,
        "bed": bed_task,
        "staff": staff_task,
        "resource": resource_task,
        "supervisor": supervisor_task,
    }
