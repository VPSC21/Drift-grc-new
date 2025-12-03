# main.py
# FastAPI wrapper around grc_drift_engine.analyze_grc_record

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

from grc_drift_engine import analyze_grc_record

app = FastAPI(title="GRC Baseline Drift API")


class GRCRecord(BaseModel):
    table: str
    number: Optional[str] = None
    name: Optional[str] = None
    state: Optional[str] = None
    description: Optional[str] = None
    owner: Optional[str] = None
    active: Optional[bool] = None
    score_or_priority: float


@app.post("/analyze")
async def analyze(record: GRCRecord):
    """
    Analyze a single GRC record against baseline historical_dummy_data.csv.
    Returns:
      - is_anomaly (based on >25% deviation)
      - root_causes
      - resolutions
      - summary
      - confidence
      - numeric deviation details
    """
    result = analyze_grc_record(record.dict())
    return result


@app.get("/demo")
async def demo():
    """
    Simple demo endpoint using a hard-coded record.
    Good for quick testing.
    """
    demo_record = {
        "table": "sn_compliance_control",
        "number": "CTRLDEMO001",
        "name": "Demo control - change approvals",
        "state": "monitor",
        "description": "Ensure all high-risk changes receive CAB approval.",
        "owner": "user_10",
        "active": True,
        "score_or_priority": 200,  # likely to trigger anomaly
    }
    result = analyze_grc_record(demo_record)
    return result
