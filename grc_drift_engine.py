# grc_drift_engine.py
# Baseline comparison engine for GRC data
# - loads historical_dummy_data.csv
# - computes baseline per table
# - compares a single user record against baseline
# - if deviation > 25%, calls OpenAI to generate root causes + resolutions

import os
import json
from typing import Dict, Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASELINE_CSV = "historical_dummy_data.csv"
DEVIATION_THRESHOLD = 0.25  # 25% relative deviation

# Init OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# -------------------------------------------------------------
# STEP 1 — LOAD BASELINE & PRECOMPUTE STATS
# -------------------------------------------------------------

def _load_baseline_df() -> pd.DataFrame:
    if not os.path.exists(BASELINE_CSV):
        raise FileNotFoundError(
            f"{BASELINE_CSV} not found. Make sure it is in the project root."
        )
    df = pd.read_csv(BASELINE_CSV)
    # basic sanity
    required_cols = {"table", "number", "score_or_priority"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Baseline CSV missing required columns: {missing}")
    return df


def _compute_baseline_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Compute baseline mean & std for each table over score_or_priority.
    Returns:
      {
        "sn_compliance_policy": {"mean": 80.5, "std": 10.2, "count": 100},
        ...
      }
    """
    stats = {}
    grouped = df.groupby("table")["score_or_priority"]
    for table_name, series in grouped:
        stats[table_name] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)) if len(series) > 1 else 0.0,
            "count": int(series.count()),
        }

    # overall fallback baseline for unknown tables
    overall = df["score_or_priority"]
    stats["_overall"] = {
        "mean": float(overall.mean()),
        "std": float(overall.std(ddof=0)) if len(overall) > 1 else 0.0,
        "count": int(overall.count()),
    }
    return stats


# Load baseline once at import-time
_BASELINE_DF = _load_baseline_df()
_BASELINE_STATS = _compute_baseline_stats(_BASELINE_DF)


def get_baseline_for_table(table_name: str) -> Dict[str, float]:
    """
    Return baseline stats dict for a given table.
    Falls back to _overall if table-specific stats missing.
    """
    return _BASELINE_STATS.get(table_name, _BASELINE_STATS["_overall"])


# -------------------------------------------------------------
# STEP 2 — CORE COMPARISON LOGIC
# -------------------------------------------------------------

def compute_deviation(
    baseline_score: float, current_score: float
) -> Dict[str, float]:
    """
    Compute absolute and relative deviation between baseline and current value.
    Returns deviation_pct as a fraction (0.25 = 25%).
    """
    if baseline_score == 0:
        return {
            "delta": current_score,
            "deviation_pct": 0.0,  # avoid div-by-zero; treat as no baseline
        }

    delta = current_score - baseline_score
    deviation_pct = abs(delta) / abs(baseline_score)
    return {
        "delta": delta,
        "deviation_pct": deviation_pct,
    }


# -------------------------------------------------------------
# STEP 3 — CALL OPENAI TO EXPLAIN ANOMALY
# -------------------------------------------------------------

def call_llm_for_explanation(
    record: Dict[str, Any],
    baseline: Dict[str, float],
    delta: float,
    deviation_pct: float,
    threshold: float,
) -> Dict[str, Any]:
    """
    Ask GPT to generate root causes and resolutions for this anomaly.
    """
    table = record.get("table")
    number = record.get("number")
    name = record.get("name")
    state = record.get("state")
    description = record.get("description")
    owner = record.get("owner")
    active = record.get("active")
    current_score = record.get("score_or_priority")

    baseline_mean = baseline["mean"]

    prompt = f"""
You are a GRC (Governance, Risk, and Compliance) anomaly analyst.

You are given:
- A baseline numeric score for a certain GRC record type (e.g., control priority or policy score).
- A current record's score.
- The relative deviation between them.
- A fixed anomaly threshold of {threshold * 100:.0f}% (if deviation is greater than this, we consider it an anomaly).

Your task:
1. Decide plausible ROOT CAUSES for why this current record deviates from the baseline.
2. Propose RESOLUTIONS (concrete remediation steps).
3. Keep everything short, practical, and implementation-focused.
4. Do NOT talk about the model or how you were called. Stay in GRC language.

Context data (current record):
- table: {table}
- number: {number}
- name: {name}
- state: {state}
- owner: {owner}
- active: {active}
- description: {description}

Numeric data:
- baseline_score_mean: {baseline_mean}
- current_score: {current_score}
- absolute_delta: {delta}
- deviation_pct: {deviation_pct * 100:.2f}%

Interpretation hints:
- Higher-than-baseline could indicate unusual risk, priority, or control weight.
- Lower-than-baseline could indicate under-prioritization or weakened control rigor.

Return STRICT JSON ONLY in this structure:
{{
  "root_causes": [
    "<short root cause label 1>",
    "<short root cause label 2>"
  ],
  "resolutions": [
    "<short, concrete resolution step 1>",
    "<short, concrete resolution step 2>",
    "<short, concrete resolution step 3>"
  ],
  "summary": "<1–3 sentence human-readable summary of the anomaly and action>",
  "confidence": <float between 0 and 1>
}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior GRC analyst. "
                    "Always respond with VALID JSON only, no markdown, no commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )

    raw = response.choices[0].message.content.strip()

    # If model added ```json fences, strip them
    if "```" in raw:
        parts = raw.split("```")
        for p in parts:
            if "{" in p and "}" in p:
                raw = p.replace("json", "").strip()
                break

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback minimal structure if parsing fails
        parsed = {
            "root_causes": ["model_parse_error"],
            "resolutions": ["Review data and rerun analysis."],
            "summary": "Could not reliably parse model output.",
            "confidence": 0.0,
        }
    return parsed


# -------------------------------------------------------------
# STEP 4 — PUBLIC ENTRYPOINT
# -------------------------------------------------------------

def analyze_grc_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Full pipeline for a single record:
    - Take record with keys like:
        {
          "table": "sn_compliance_control",
          "number": "...",
          "name": "...",
          "state": "...",
          "description": "...",
          "owner": "...",
          "active": true/false,
          "score_or_priority": 10
        }
    - Look up baseline mean for that table.
    - Compute deviation and check if > 25%.
    - If anomaly:
        - Call LLM for root_causes & resolutions.
    - Return final JSON.
    """
    # Basic validation
    if "table" not in record or "score_or_priority" not in record:
        raise ValueError("Record must include 'table' and 'score_or_priority'.")

    table_name = record["table"]
    current_score = float(record["score_or_priority"])

    baseline = get_baseline_for_table(table_name)
    baseline_mean = baseline["mean"]

    dev = compute_deviation(baseline_mean, current_score)
    delta = dev["delta"]
    deviation_pct = dev["deviation_pct"]

    is_anomaly = deviation_pct > DEVIATION_THRESHOLD

    result: Dict[str, Any] = {
        "table": table_name,
        "number": record.get("number"),
        "name": record.get("name"),
        "state": record.get("state"),
        "owner": record.get("owner"),
        "active": record.get("active"),
        "description": record.get("description"),
        "baseline_mean_score": round(baseline_mean, 4),
        "current_score": round(current_score, 4),
        "absolute_delta": round(delta, 4),
        "deviation_pct": round(deviation_pct * 100.0, 2),  # in %
        "threshold_pct": DEVIATION_THRESHOLD * 100.0,
        "is_anomaly": bool(is_anomaly),
    }

    if not is_anomaly:
        # No significant deviation — no need to call LLM
        result["root_causes"] = []
        result["resolutions"] = []
        result["summary"] = "No significant anomaly detected (deviation within baseline tolerance)."
        result["confidence"] = 0.9
        return result

    # Call LLM to explain anomaly
    llm = call_llm_for_explanation(
        record=record,
        baseline=baseline,
        delta=delta,
        deviation_pct=deviation_pct,
        threshold=DEVIATION_THRESHOLD,
    )

    result.update(
        {
            "root_causes": llm.get("root_causes", []),
            "resolutions": llm.get("resolutions", []),
            "summary": llm.get("summary", ""),
            "confidence": llm.get("confidence", 0.0),
        }
    )

    return result


# -------------------------------------------------------------
# LOCAL DEMO
# -------------------------------------------------------------
if __name__ == "__main__":
    demo_record = {
        "table": "sn_compliance_control",
        "number": "CTRL9999",
        "name": "Demo control - backup procedures",
        "state": "monitor",
        "description": "Ensure all production systems have daily backups configured.",
        "owner": "user_99",
        "active": True,
        # Intentionally set a high score to trigger anomaly (>25% deviation)
        "score_or_priority": 200,
    }

    print("Running demo analyze_grc_record()...\n")
    out = analyze_grc_record(demo_record)
    print(json.dumps(out, indent=2))