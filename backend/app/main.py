"""
FastAPI layer: this is the only thing the frontend talks to.

Run with:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from .crew import run_case  # noqa: E402  (import after load_dotenv so GEMINI_API_KEY is set first)
from .data_store import hospital  # noqa: E402
from .schemas import CaseResult, PatientCaseIn  # noqa: E402

app = FastAPI(
    title="Hospital Resource Coordination - Multi-Agent System",
    description=(
        "CrewAI-powered backend: Patient Priority, Bed Allocation, Staff "
        "Coordination, Resource Optimization, and Supervisor agents "
        "coordinate hospital resource allocation."
    ),
    version="1.0.0",
)

origins_env = os.getenv("CORS_ORIGINS", "*")
origins = ["*"] if origins_env.strip() == "*" else [o.strip() for o in origins_env.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# crew.kickoff() is a blocking, synchronous call (it makes several LLM
# round-trips). Running it in a worker thread keeps the FastAPI event
# loop free to serve GET /api/resources etc. while a case is in flight.
_executor = ThreadPoolExecutor(max_workers=4)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "gemini_model": os.getenv("GEMINI_MODEL", "gemini/gemini-2.5-flash")}


@app.get("/api/resources")
def get_resources() -> dict:
    """Live snapshot of beds, staff, and equipment, plus predicted shortages."""
    return hospital.snapshot()


@app.get("/api/cases")
def list_cases() -> list[dict]:
    """All cases processed so far, most recent last."""
    return hospital.list_cases()


@app.get("/api/cases/{case_id}")
def get_case(case_id: str) -> dict:
    case = hospital.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Unknown case_id '{case_id}'")
    return case


@app.post("/api/cases", response_model=CaseResult)
async def submit_case(case: PatientCaseIn) -> CaseResult:
    """
    Submit a new patient case. Runs the full 5-agent crew (Patient
    Priority -> Bed Allocation + Staff Coordination -> Resource
    Optimization -> Supervisor) and returns the final decision plus the
    full agent trace. Takes several seconds because of the live Gemini
    calls each agent makes.
    """
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set on the server. Copy .env.example to .env and add your key.",
        )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, run_case, case)
    if result.status == "failed":
        raise HTTPException(status_code=502, detail=f"Crew run failed: {result.error}")
    return result
