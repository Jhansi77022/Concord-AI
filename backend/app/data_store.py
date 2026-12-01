"""
In-memory hospital resource store.

This stands in for the hospital's real bed-management / staffing / EHR
systems. Every function here is what the CrewAI tools in tools.py call
into. Swap this module for real database or HL7/FHIR calls without
touching the agents, tasks, or API layer.
"""

from __future__ import annotations

import itertools
import threading
from datetime import datetime, timezone
from typing import Optional

_lock = threading.RLock()
_id_counter = itertools.count(1)

WARDS = ["Emergency", "ICU", "General", "Pediatrics", "Maternity"]

SPECIALTIES = [
    "Emergency Medicine",
    "Critical Care",
    "Internal Medicine",
    "Pediatrics",
    "Obstetrics",
    "General Surgery",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seed_beds() -> list[dict]:
    layout = {
        "Emergency": 8,
        "ICU": 6,
        "General": 14,
        "Pediatrics": 6,
        "Maternity": 5,
    }
    beds = []
    for ward, count in layout.items():
        for i in range(1, count + 1):
            bed_id = f"{ward[:3].upper()}-{i:02d}"
            # Pre-occupy a realistic chunk of beds so the system has
            # something interesting to allocate around out of the box.
            occupied = (i % 3 == 0) if ward != "ICU" else (i % 2 == 0)
            beds.append(
                {
                    "id": bed_id,
                    "ward": ward,
                    "status": "occupied" if occupied else "available",
                    "has_monitor": ward in ("ICU", "Emergency"),
                    "ventilator_capable": ward == "ICU",
                    "patient_id": f"existing-{bed_id}" if occupied else None,
                    "updated_at": _now(),
                }
            )
    return beds


def _seed_staff() -> list[dict]:
    roster = [
        ("Dr. A. Rao", "doctor", "Emergency Medicine", "Emergency"),
        ("Dr. S. Mehta", "doctor", "Emergency Medicine", "Emergency"),
        ("Dr. L. Chen", "doctor", "Critical Care", "ICU"),
        ("Dr. P. Okafor", "doctor", "Critical Care", "ICU"),
        ("Dr. N. Fischer", "doctor", "Internal Medicine", "General"),
        ("Dr. R. Iyer", "doctor", "Internal Medicine", "General"),
        ("Dr. M. Alvarez", "doctor", "Pediatrics", "Pediatrics"),
        ("Dr. T. Suzuki", "doctor", "Obstetrics", "Maternity"),
        ("Dr. J. Osei", "doctor", "General Surgery", "General"),
        ("Nurse K. Dubois", "nurse", "Emergency Medicine", "Emergency"),
        ("Nurse H. Park", "nurse", "Emergency Medicine", "Emergency"),
        ("Nurse E. Novak", "nurse", "Critical Care", "ICU"),
        ("Nurse D. Silva", "nurse", "Critical Care", "ICU"),
        ("Nurse W. Adeyemi", "nurse", "Internal Medicine", "General"),
        ("Nurse C. Romero", "nurse", "Internal Medicine", "General"),
        ("Nurse F. Haddad", "nurse", "Pediatrics", "Pediatrics"),
        ("Nurse B. Nilsson", "nurse", "Obstetrics", "Maternity"),
    ]
    staff = []
    for i, (name, role, specialty, ward) in enumerate(roster, start=1):
        busy = i % 4 == 0
        staff.append(
            {
                "id": f"STF-{i:02d}",
                "name": name,
                "role": role,
                "specialty": specialty,
                "ward": ward,
                "status": "on_shift_busy" if busy else "available",
                "patient_id": f"existing-{i}" if busy else None,
                "updated_at": _now(),
            }
        )
    return staff


def _seed_equipment() -> list[dict]:
    catalog = [
        ("ventilator", 10, 7),
        ("defibrillator", 6, 5),
        ("infusion_pump", 20, 13),
        ("portable_xray", 3, 2),
        ("cardiac_monitor", 15, 9),
        ("crash_cart", 5, 5),
    ]
    equipment = []
    for i, (etype, total, available) in enumerate(catalog, start=1):
        equipment.append(
            {
                "id": f"EQ-{i:02d}",
                "type": etype,
                "total": total,
                "available": available,
                "updated_at": _now(),
            }
        )
    return equipment


class HospitalState:
    """Thread-safe container for the simulated hospital state."""

    def __init__(self) -> None:
        self.beds = _seed_beds()
        self.staff = _seed_staff()
        self.equipment = _seed_equipment()
        self.cases: dict[str, dict] = {}

    # ---------------------------------------------------------------- beds
    def list_beds(self, ward: Optional[str] = None, status: Optional[str] = None) -> list[dict]:
        with _lock:
            rows = self.beds
            if ward:
                rows = [b for b in rows if b["ward"].lower() == ward.lower()]
            if status:
                rows = [b for b in rows if b["status"] == status]
            return [dict(b) for b in rows]

    def occupy_bed(self, bed_id: str, patient_id: str) -> Optional[dict]:
        with _lock:
            for b in self.beds:
                if b["id"] == bed_id and b["status"] == "available":
                    b["status"] = "occupied"
                    b["patient_id"] = patient_id
                    b["updated_at"] = _now()
                    return dict(b)
            return None

    # --------------------------------------------------------------- staff
    def list_staff(
        self,
        role: Optional[str] = None,
        specialty: Optional[str] = None,
        ward: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[dict]:
        with _lock:
            rows = self.staff
            if role:
                rows = [s for s in rows if s["role"] == role]
            if specialty:
                rows = [s for s in rows if s["specialty"].lower() == specialty.lower()]
            if ward:
                rows = [s for s in rows if s["ward"].lower() == ward.lower()]
            if status:
                rows = [s for s in rows if s["status"] == status]
            return [dict(s) for s in rows]

    def assign_staff(self, staff_id: str, patient_id: str) -> Optional[dict]:
        with _lock:
            for s in self.staff:
                if s["id"] == staff_id and s["status"] == "available":
                    s["status"] = "on_shift_busy"
                    s["patient_id"] = patient_id
                    s["updated_at"] = _now()
                    return dict(s)
            return None

    # ----------------------------------------------------------- equipment
    def list_equipment(self, etype: Optional[str] = None) -> list[dict]:
        with _lock:
            rows = self.equipment
            if etype:
                rows = [e for e in rows if e["type"] == etype]
            return [dict(e) for e in rows]

    def reserve_equipment(self, etype: str, qty: int = 1) -> Optional[dict]:
        with _lock:
            for e in self.equipment:
                if e["type"] == etype:
                    if e["available"] >= qty:
                        e["available"] -= qty
                        e["updated_at"] = _now()
                        return dict(e)
                    return None
            return None

    # ------------------------------------------------------------- shortages
    def shortage_report(self, threshold: float = 0.2) -> list[dict]:
        """Simple predictive heuristic: flag any pool whose free fraction
        has dropped under `threshold`, which is what the Resource
        Optimization Agent calls to anticipate shortages instead of only
        reacting once a pool hits zero."""
        with _lock:
            alerts = []
            for ward in WARDS:
                ward_beds = [b for b in self.beds if b["ward"] == ward]
                total = len(ward_beds)
                free = len([b for b in ward_beds if b["status"] == "available"])
                if total and free / total < threshold:
                    alerts.append(
                        {
                            "pool": f"{ward} beds",
                            "available": free,
                            "total": total,
                            "severity": "critical" if free == 0 else "warning",
                        }
                    )
            for specialty in SPECIALTIES:
                pool = [s for s in self.staff if s["specialty"] == specialty]
                total = len(pool)
                free = len([s for s in pool if s["status"] == "available"])
                if total and free / total < threshold:
                    alerts.append(
                        {
                            "pool": f"{specialty} staff",
                            "available": free,
                            "total": total,
                            "severity": "critical" if free == 0 else "warning",
                        }
                    )
            for e in self.equipment:
                if e["total"] and e["available"] / e["total"] < threshold:
                    alerts.append(
                        {
                            "pool": f"{e['type'].replace('_', ' ')}",
                            "available": e["available"],
                            "total": e["total"],
                            "severity": "critical" if e["available"] == 0 else "warning",
                        }
                    )
            return alerts

    # --------------------------------------------------------------- cases
    def new_case_id(self) -> str:
        return f"CASE-{next(_id_counter):04d}"

    def save_case(self, case_id: str, record: dict) -> None:
        with _lock:
            self.cases[case_id] = record

    def get_case(self, case_id: str) -> Optional[dict]:
        with _lock:
            return self.cases.get(case_id)

    def list_cases(self) -> list[dict]:
        with _lock:
            return list(self.cases.values())

    def snapshot(self) -> dict:
        with _lock:
            return {
                "beds": [dict(b) for b in self.beds],
                "staff": [dict(s) for s in self.staff],
                "equipment": [dict(e) for e in self.equipment],
                "shortages": self.shortage_report(),
                "as_of": _now(),
            }


# Single process-wide instance. For multi-worker deployments, back this
# with a real database instead of module state.
hospital = HospitalState()
