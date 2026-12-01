"""
CrewAI tools wrapping the hospital data store.

Each tool is a thin, narrowly-scoped action an agent can call. Keeping
them narrow (one verb each) is what lets the Supervisor Agent later
reconstruct "who did what" from the trace and catch conflicts.
"""

from __future__ import annotations

from crewai.tools import tool

from .data_store import hospital


@tool("Check Bed Availability")
def check_bed_availability(ward: str) -> str:
    """Look up available beds in a given hospital ward. `ward` must be
    one of: Emergency, ICU, General, Pediatrics, Maternity. Returns the
    count of free beds and their IDs, or says none are free."""
    beds = hospital.list_beds(ward=ward, status="available")
    total = len(hospital.list_beds(ward=ward))
    if not beds:
        return f"No available beds in {ward} (0/{total} free)."
    ids = ", ".join(b["id"] for b in beds)
    return f"{len(beds)}/{total} beds free in {ward}: {ids}"


@tool("Allocate Bed")
def allocate_bed(bed_id: str, case_id: str) -> str:
    """Reserve a specific bed (by its ID, e.g. 'ICU-03') for a patient
    case (by its case_id, e.g. 'CASE-0001'). Fails if the bed is no
    longer available."""
    result = hospital.occupy_bed(bed_id, case_id)
    if result is None:
        return f"FAILED: bed {bed_id} is not available (may already be occupied)."
    return f"OK: bed {bed_id} ({result['ward']}) reserved for {case_id}."


@tool("Check Staff Availability")
def check_staff_availability(specialty: str, ward: str = "") -> str:
    """Look up available doctors/nurses for a given specialty, e.g.
    'Critical Care', 'Pediatrics', 'Emergency Medicine', 'Internal
    Medicine', 'Obstetrics', 'General Surgery'. Optionally narrow to a
    ward. Returns matching staff IDs and names, or says none are free."""
    staff = hospital.list_staff(specialty=specialty, ward=ward or None, status="available")
    if not staff:
        return f"No available staff for specialty '{specialty}'" + (f" in {ward}." if ward else ".")
    lines = [f"{s['id']}: {s['name']} ({s['role']})" for s in staff]
    return f"{len(staff)} available: " + "; ".join(lines)


@tool("Assign Staff")
def assign_staff(staff_id: str, case_id: str) -> str:
    """Assign a specific staff member (by their ID, e.g. 'STF-03') to a
    patient case (by its case_id). Fails if that staff member is no
    longer available."""
    result = hospital.assign_staff(staff_id, case_id)
    if result is None:
        return f"FAILED: staff {staff_id} is not available."
    return f"OK: {result['name']} ({result['id']}) assigned to {case_id}."


@tool("Check Equipment Availability")
def check_equipment_availability(equipment_type: str) -> str:
    """Check how many units of an equipment type are free, e.g.
    'ventilator', 'defibrillator', 'infusion_pump', 'portable_xray',
    'cardiac_monitor', 'crash_cart'."""
    rows = hospital.list_equipment(etype=equipment_type)
    if not rows:
        return f"Unknown equipment type '{equipment_type}'."
    e = rows[0]
    return f"{e['type']}: {e['available']}/{e['total']} units available."


@tool("Reserve Equipment")
def reserve_equipment(equipment_type: str, quantity: int = 1) -> str:
    """Reserve `quantity` units of an equipment type for the current
    case. Fails if not enough units are free."""
    result = hospital.reserve_equipment(equipment_type, quantity)
    if result is None:
        return f"FAILED: not enough '{equipment_type}' available."
    return f"OK: reserved {quantity}x {equipment_type} ({result['available']}/{result['total']} remain)."


@tool("Get Resource Shortage Report")
def get_shortage_report() -> str:
    """Return every resource pool (ward beds, staff specialties,
    equipment types) whose free fraction has dropped below 20%, so
    shortages can be predicted before a pool hits zero."""
    alerts = hospital.shortage_report()
    if not alerts:
        return "No predicted shortages: all pools are above the 20% free threshold."
    lines = [
        f"[{a['severity'].upper()}] {a['pool']}: {a['available']}/{a['total']} free"
        for a in alerts
    ]
    return "\n".join(lines)


@tool("Get Full Resource Snapshot")
def get_resource_snapshot() -> str:
    """Return a compact summary of every ward's bed occupancy, staff
    availability by specialty, and equipment levels, for cross-checking
    before approving an allocation plan."""
    snap = hospital.snapshot()
    lines = []
    for ward in sorted({b["ward"] for b in snap["beds"]}):
        ward_beds = [b for b in snap["beds"] if b["ward"] == ward]
        free = len([b for b in ward_beds if b["status"] == "available"])
        lines.append(f"Beds/{ward}: {free}/{len(ward_beds)} free")
    for specialty in sorted({s["specialty"] for s in snap["staff"]}):
        pool = [s for s in snap["staff"] if s["specialty"] == specialty]
        free = len([s for s in pool if s["status"] == "available"])
        lines.append(f"Staff/{specialty}: {free}/{len(pool)} free")
    for e in snap["equipment"]:
        lines.append(f"Equipment/{e['type']}: {e['available']}/{e['total']} free")
    return "\n".join(lines)


PRIORITY_TOOLS = [get_shortage_report]
BED_TOOLS = [check_bed_availability, allocate_bed]
STAFF_TOOLS = [check_staff_availability, assign_staff]
RESOURCE_TOOLS = [
    check_equipment_availability,
    reserve_equipment,
    get_shortage_report,
]
SUPERVISOR_TOOLS = [get_resource_snapshot, get_shortage_report]
