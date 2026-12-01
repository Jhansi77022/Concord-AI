# Concord — Hospital Resource Coordination Multi-Agent System

A CrewAI-based multi-agent backend, with a dashboard frontend, that triages
incoming patients, allocates beds/staff/equipment, predicts resource
shortages, and resolves allocation conflicts — built around the five agents
from the brief.

## Architecture

```
frontend/index.html  →  FastAPI (backend/app/main.py)  →  CrewAI Crew  →  Gemini
                                     │
                                     └──  in-memory hospital data store
                                          (beds, staff, equipment)
```

### The 5 agents (`backend/app/agents.py`)

| Agent | Role |
|---|---|
| **Patient Priority Agent** | Triages each case (ESI-style levels 1–5), names the ward, specialty, and equipment needed. |
| **Bed Allocation Agent** | Finds a suitable free bed, falling back to a clinically sound alternate ward. |
| **Staff Coordination Agent** | Finds an available doctor/nurse matching the required specialty. |
| **Resource Optimization Agent** | Reserves equipment and scans every resource pool for predicted shortages (free fraction < 20%). |
| **Supervisor Agent** | Re-verifies the whole plan against a fresh resource snapshot, resolves conflicts, approves (or flags) the final decision with an estimated wait time. |

They run as a `Process.sequential` CrewAI `Crew` (`backend/app/crew.py`): each
agent's structured output (`output_pydantic`, see `backend/app/schemas.py`)
is passed as `context` to the next task, so the Supervisor task — which runs
last — has full visibility into everything the other four agents decided.
This mirrors the brief directly: the Supervisor is one of the five named
agents reviewing the others' work, not a hidden orchestrator.

Agents act on the hospital's state only through narrow **tools**
(`backend/app/tools.py`) such as `Check Bed Availability` / `Allocate Bed` /
`Check Staff Availability` / `Reserve Equipment` / `Get Resource Shortage
Report` — this is what keeps allocations grounded in real data instead of
the LLM inventing a bed ID.

`backend/app/data_store.py` is an in-memory simulation of the hospital's bed
board, staff roster, and equipment pool (5 wards, 17 staff, 6 equipment
types). Swap it for real DB/HL7/FHIR calls without touching the agents.

## Setup

### 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your Gemini API key (free tier available at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey)):

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini/gemini-2.5-flash
```

Run the API:

```bash
uvicorn app.main:app --reload --port 8000
```

Check it's up: `curl http://localhost:8000/api/health`

### 2. Frontend

No build step — it's a single static file. Either:

- Open `frontend/index.html` directly in a browser, or
- Serve it (recommended, avoids any `file://` quirks):
  ```bash
  cd frontend
  python -m http.server 5500
  ```
  then visit `http://localhost:5500`.

The sidebar has a **Backend URL** field (defaults to `http://localhost:8000`)
— change it if your API runs elsewhere. CORS is open (`CORS_ORIGINS=*` in
`.env`) by default for local development; lock it down for production.

## Using it

1. **New case** — fill in the patient's complaint, symptoms, and vitals, and
   submit. The pipeline panel shows the 5 agents working in order; when it
   finishes you get the Supervisor's final decision (bed, staff, equipment,
   estimated wait, any conflicts it resolved) plus an expandable trace of
   every agent's raw output.
2. **Resource board** — live bed/staff/equipment occupancy and any predicted
   shortage alerts, polled every 10 seconds.
3. **Case queue** — every case processed this session, sorted most-urgent
   first.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness + which Gemini model is configured |
| GET | `/api/resources` | Full bed/staff/equipment snapshot + shortage alerts |
| POST | `/api/cases` | Submit a new patient case; runs the full crew synchronously and returns the final decision + trace |
| GET | `/api/cases` | List every case processed so far |
| GET | `/api/cases/{case_id}` | One case's full result |

Example `POST /api/cases` body:

```json
{
  "name": "Maria Gomez",
  "age": 61,
  "chief_complaint": "Sudden chest pain and shortness of breath",
  "symptoms": "Crushing central chest pain for 30 minutes, radiating to left arm, diaphoretic, history of hypertension",
  "vitals": {
    "heart_rate_bpm": 118,
    "systolic_bp": 95,
    "diastolic_bp": 60,
    "spo2_pct": 91,
    "temperature_c": 37.1,
    "respiratory_rate": 24
  },
  "notes": "Arrived by ambulance"
}
```

## Design notes / extension points

- **Why `Process.sequential` and not CrewAI's `hierarchical` process:**
  hierarchical mode hides the manager as an agent not in your task list.
  The brief names the Supervisor as a peer agent that reviews the other
  four, so sequential + explicit `context` chaining matches it exactly and
  keeps every step's output visible in the trace.
- **Structured outputs:** every task uses `output_pydantic` (see
  `backend/app/schemas.py`) so the FastAPI layer and frontend get reliable
  fields instead of parsing free-text LLM output.
- **Predicting shortages, not just reacting to them:** `shortage_report()`
  in `data_store.py` flags any pool whose free fraction drops under 20%,
  and the Resource Optimization Agent calls it on every case — so a ward
  trending toward zero beds gets flagged before it actually hits zero.
- **Swap in a real data source:** replace the bodies of the functions in
  `data_store.py` with calls to your hospital's actual bed-management /
  staffing / EHR systems; the tools, agents, and API layer don't need to
  change.
- **Scaling beyond a demo:** the in-memory `HospitalState` is single-process
  and resets on restart — fine for a demo/pilot, but back it with a real
  database (and make `occupy_bed`/`assign_staff`/`reserve_equipment`
  transactional) before running this for real, concurrent cases.
