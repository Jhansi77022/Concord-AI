"""
The five agents from the problem statement, each with a narrow role,
its own tools, and the Gemini LLM.
"""

import os

from crewai import LLM, Agent

from .tools import BED_TOOLS, PRIORITY_TOOLS, RESOURCE_TOOLS, STAFF_TOOLS, SUPERVISOR_TOOLS


def _normalize_gemini_model(raw_model: str | None) -> str:
    """Ensure Gemini models carry the `gemini/` prefix so LiteLLM uses API-key auth instead of Vertex AI ADC."""
    model = (raw_model or "gemini/gemini-2.5-flash").strip()
    if model and "/" not in model and model.startswith("gemini"):
        model = f"gemini/{model}"
    if model == "gemini/gemini-3-flash":
        return "gemini/gemini-3-flash-preview"
    return model


def build_llm() -> LLM:
    """Gemini LLM shared by every agent. See backend/.env.example."""
    return LLM(
        model=_normalize_gemini_model(os.getenv("GEMINI_MODEL")),
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2,  # low temperature: this is an operational allocation task, not creative writing
        num_retries=3,
    )


def build_agents() -> dict[str, Agent]:
    llm = build_llm()

    patient_priority_agent = Agent(
        role="Patient Priority Agent",
        goal=(
            "Triage each incoming case using standard emergency-severity "
            "rules (ESI-style, 1=most urgent to 5=least urgent), and name "
            "the ward, specialty, and equipment the case will need."
        ),
        backstory=(
            "You are a seasoned triage nurse-practitioner who has worked "
            "thousands of ED intakes. You read chief complaint, symptoms, "
            "and vitals together, not in isolation: a normal heart rate "
            "doesn't rule out a surgical abdomen, and a mild complaint "
            "paired with low SpO2 is still an emergency. You are decisive "
            "and consistent, applying the same rules to every patient so "
            "that limited beds go to whoever needs them most first."
        ),
        tools=PRIORITY_TOOLS,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    bed_allocation_agent = Agent(
        role="Bed Allocation Agent",
        goal=(
            "Find the most suitable available bed for a case given its "
            "recommended ward and urgency, falling back to a clinically "
            "sensible alternate ward if the first choice is full."
        ),
        backstory=(
            "You are the hospital's bed manager. You know every ward's "
            "layout and which wards can safely absorb overflow from "
            "another (e.g. a stable Emergency case can step down to "
            "General; a deteriorating General case needs ICU). You never "
            "invent a bed ID — you only allocate beds the Check Bed "
            "Availability tool actually reports as free."
        ),
        tools=BED_TOOLS,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    staff_coordination_agent = Agent(
        role="Staff Coordination Agent",
        goal=(
            "Find an available doctor or nurse whose specialty matches "
            "the case's needs, preferring staff already on the assigned "
            "ward."
        ),
        backstory=(
            "You are the charge nurse coordinating shift assignments. You "
            "match clinical specialty to patient need first, and ward "
            "proximity second, and you never double-book a staff member "
            "who the Check Staff Availability tool shows as already busy."
        ),
        tools=STAFF_TOOLS,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    resource_optimization_agent = Agent(
        role="Resource Optimization Agent",
        goal=(
            "Reserve any equipment the case requires, and continuously "
            "watch every resource pool for predicted shortages so the "
            "hospital can react before a pool hits zero, not after."
        ),
        backstory=(
            "You are the hospital's operations analyst. You think in "
            "terms of pools and thresholds, not single cases: you flag a "
            "ward or equipment type once its free fraction drops under "
            "20%, well before anyone is actually turned away."
        ),
        tools=RESOURCE_TOOLS,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    supervisor_agent = Agent(
        role="Supervisor Agent",
        goal=(
            "Review the triage, bed, staffing, and resource decisions for "
            "this case as a whole, catch any conflicts (double-booked "
            "bed/staff, a plan that ignores a reported shortage, an "
            "allocation that doesn't match the triage urgency), resolve "
            "them, and issue one final approved decision with an honest "
            "estimated wait time."
        ),
        backstory=(
            "You are the attending physician on duty acting as resource "
            "supervisor. You are the last check before a plan is acted "
            "on, so you are skeptical by default: you re-verify claims "
            "against the resource snapshot rather than trusting each "
            "agent's report at face value, and you are not afraid to "
            "downgrade a plan, request a different bed, or flag that a "
            "patient will have to wait."
        ),
        tools=SUPERVISOR_TOOLS,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return {
        "priority": patient_priority_agent,
        "bed": bed_allocation_agent,
        "staff": staff_coordination_agent,
        "resource": resource_optimization_agent,
        "supervisor": supervisor_agent,
    }
