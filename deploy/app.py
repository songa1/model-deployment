"""
FastAPI inference service for the Isoko customer-segmentation model.

It loads the packaged Pipeline (preprocessing + K-Means) and metadata that
``train.py`` produced, then assigns new customers to a segment.

Endpoints
---------
    GET  /              service info + link to docs
    GET  /health        liveness/readiness probe
    GET  /model-info    model version, features, metrics, cluster profiles
    POST /predict       segment one customer
    POST /predict/batch segment many customers

Design notes
------------
* The exact same fitted Pipeline is used for every request, so new data is
  transformed identically to training data (no scaler drift).
* Missing fields are allowed: the Pipeline's imputer fills them with the
  training medians / most-frequent category.
* Values outside the training range are still scored but flagged, because the
  model has never seen them and its answer is an extrapolation.
* A distance-to-centroid check gives a simple confidence signal: a new point far
  from every training point is marked low-confidence instead of being trusted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent / "artifacts"))
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError(
        f"Model artifacts not found in {MODEL_DIR}. "
        "Run `python train.py` (or build the Docker image) first."
    )

PIPELINE = joblib.load(MODEL_PATH)
METADATA = json.loads(METADATA_PATH.read_text())

FEATURES: list[str] = METADATA["features"]
NUMERIC_FEATURES: list[str] = METADATA["numeric_features"]
CATEGORICAL_FEATURES: list[str] = METADATA.get("categorical_features", [])
CLUSTERER = PIPELINE.named_steps["cluster"]
PREPROCESS = PIPELINE.named_steps["preprocess"]
CENTERS = CLUSTERER.cluster_centers_
DISTANCE_P95 = float(METADATA["metrics"]["distance_to_centroid_p95"])
NUMERIC_STATS = METADATA["numeric_stats"]
SEGMENT_NAMES = {int(k): v for k, v in METADATA["segment_names"].items()}
MODEL_VERSION = METADATA["model_version"]


class CustomerFeatures(BaseModel):
    """One customer. Every field is optional (missing -> training median)."""

    Age: Optional[float] = Field(default=None, ge=0, le=120, description="Age in years")
    MonthlyIncome_RWF: Optional[float] = Field(default=None, ge=0, description="Monthly income")
    VisitsPerMonth: Optional[float] = Field(default=None, ge=0, description="Visits per month")
    AvgBasket_RWF: Optional[float] = Field(default=None, ge=0, description="Average basket value")
    MoMoPayment_Percent: Optional[float] = Field(default=None, ge=0, le=100, description="Mobile-money share (%)")
    Distance_km: Optional[float] = Field(default=None, ge=0, description="Distance to shop (km)")
    Membership_Months: Optional[float] = Field(default=None, ge=0, description="Months in programme")
    Gender: Optional[str] = Field(default=None, description="Female / Male (only if model uses it)")
    District: Optional[str] = Field(default=None, description="District (only if model uses it)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Age": 29,
                    "MonthlyIncome_RWF": 250000,
                    "VisitsPerMonth": 6,
                    "AvgBasket_RWF": 12000,
                    "MoMoPayment_Percent": 60,
                    "Distance_km": 2.5,
                    "Membership_Months": 10,
                }
            ]
        }
    }


class Prediction(BaseModel):
    segment: int
    segment_name: str
    distance_to_centroid: float
    confidence: str
    within_expected_range: bool
    warnings: list[str]
    model_version: str


app = FastAPI(
    title="Isoko Customer Segmentation API",
    version=MODEL_VERSION,
    description="Unsupervised customer segmentation (K-Means on standardized features).",
)


def _record_to_frame(record: dict) -> pd.DataFrame:
    """Build a one-row DataFrame with exactly the model's features, in order."""
    row = {feature: record.get(feature) for feature in FEATURES}
    frame = pd.DataFrame([row], columns=FEATURES)
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype("object")
    return frame


def _range_warnings(record: dict) -> list[str]:
    """Flag numeric values that fall outside what the model saw in training."""
    warnings: list[str] = []
    for col in NUMERIC_FEATURES:
        value = record.get(col)
        if value is None:
            continue
        stats = NUMERIC_STATS[col]
        if value < stats["min"] or value > stats["max"]:
            warnings.append(
                f"{col}={value} is outside training range "
                f"[{stats['min']:.2f}, {stats['max']:.2f}]; prediction is an extrapolation."
            )
    return warnings


def _predict_one(record: dict) -> Prediction:
    frame = _record_to_frame(record)
    warnings = _range_warnings(record)

    segment = int(PIPELINE.predict(frame)[0])

    transformed = PREPROCESS.transform(frame)
    distance = float(np.linalg.norm(transformed[0] - CENTERS[segment]))
    confidence = "high" if distance <= DISTANCE_P95 else "low"
    if confidence == "low":
        warnings.append(
            f"Customer is far from all known customers (distance {distance:.2f} > "
            f"{DISTANCE_P95:.2f}); treat this segment as uncertain."
        )

    return Prediction(
        segment=segment,
        segment_name=SEGMENT_NAMES.get(segment, f"Segment {segment}"),
        distance_to_centroid=round(distance, 4),
        confidence=confidence,
        within_expected_range=len(warnings) == 0,
        warnings=warnings,
        model_version=MODEL_VERSION,
    )


@app.get("/")
def root() -> HTMLResponse:
    """Simple web page where you can enter a customer and see the segment."""
    defaults = {
        "Age": 29,
        "MonthlyIncome_RWF": 250000,
        "VisitsPerMonth": 6,
        "AvgBasket_RWF": 12000,
        "MoMoPayment_Percent": 60,
        "Distance_km": 2.5,
        "Membership_Months": 10,
    }
    rows = "\n".join(
        f'<label><span>{k}</span><input id="{k}" name="{k}" type="number" step="any" value="{v}"></label>'
        for k, v in defaults.items()
    )

    # Build a plain-language "segments we choose from" table from training metadata.
    profiles = METADATA.get("cluster_profiles", [])
    seg_rows = ""
    for p in sorted(profiles, key=lambda x: x["cluster"]):
        seg_rows += f"""
        <tr id="seg-{p['cluster']}">
          <td><b>{p['cluster']}</b></td>
          <td><b>{p['name']}</b></td>
          <td>{int(p['Size'])}</td>
          <td>{p['Age']}</td>
          <td>{p['MonthlyIncome_RWF']:,.0f}</td>
          <td>{p['VisitsPerMonth']}</td>
          <td>{p['AvgBasket_RWF']:,.0f}</td>
          <td>{p['MoMoPayment_Percent']}%</td>
          <td>{p['Distance_km']} km</td>
          <td>{p['Membership_Months']}</td>
          <td>{p.get('action', '')}</td>
        </tr>"""

    segment_names_js = json.dumps({int(k): v for k, v in METADATA.get("segment_names", {}).items()})
    profiles_js = json.dumps(profiles)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Isoko Segmenter</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 1100px; margin: 32px auto; padding: 0 16px; color: #1f2937; }}
    h1 {{ margin-bottom: 4px; }} .sub {{ color:#6b7280; margin-top:0; }}
    .grid {{ display:grid; grid-template-columns: repeat(auto-fit,minmax(200px,1fr)); gap:12px; }}
    label span {{ display:block; font-size: 13px; color:#374151; margin-bottom:4px; }}
    input {{ width:100%; padding:10px; border:1px solid #d1d5db; border-radius:8px; box-sizing:border-box; }}
    button {{ margin-top:16px; padding:12px 18px; border:0; border-radius:8px; background:#0f766e; color:#fff; font-size:15px; cursor:pointer; }}
    button:hover {{ background:#115e59; }}
    #out {{ margin-top:20px; padding:16px; border-radius:10px; border:1px solid #e5e7eb; background:#f9fafb; }}
    .ok {{ color:#166534; font-weight:bold; }} .warn {{ color:#b45309; font-weight:bold; }}
    .card {{ margin-top:16px; padding:16px; border-radius:10px; background:#fff; border:1px solid #e5e7eb; }}
    code {{ background:#f3f4f6; padding:2px 6px; border-radius:4px; }}
    table {{ width:100%; border-collapse: collapse; margin-top:10px; font-size: 13px; }}
    th, td {{ border:1px solid #e5e7eb; padding:8px; text-align:left; vertical-align:top; }}
    th {{ background:#f3f4f6; }}
    tr.pick {{ background:#ecfdf5; outline: 2px solid #0f766e; }}
    .small {{ color:#6b7280; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>Isoko Customer Segmentation</h1>
  <p class="sub">Enter a customer's details and click <b>Predict segment</b>. The model compares the customer to the 4 segments below and picks the closest one (unsupervised K-Means).</p>

  <div class="grid">
    {rows}
  </div>
  <button id="go">Predict segment</button>
  <div id="out">Result will appear here.</div>

  <div class="card">
    <b>The 4 segments we are choosing from</b>
    <p class="small">These are the groups the model learned from 300 customers. The table shows the <i>average</i> customer in each segment (training profile) and the recommended action.</p>
    <div style="overflow-x:auto;">
    <table>
      <thead>
        <tr>
          <th>#</th><th>Segment name</th><th>Size</th><th>Age</th><th>Income (RWF)</th>
          <th>Visits/mo</th><th>Avg basket (RWF)</th><th>MoMo %</th><th>Distance</th>
          <th>Membership (mo)</th><th>What it means / recommended action</th>
        </tr>
      </thead>
      <tbody>{seg_rows}</tbody>
    </table>
    </div>
  </div>

  <div class="card">
    <b>How to read the result</b>
    <ul>
      <li><b>Segment</b> — the closest group (by distance in standardized feature space).</li>
      <li><b>Confidence</b> — <span class="ok">high</span> = looks like customers we trained on; <span class="warn">low</span> = unusual input, treat carefully.</li>
      <li><b>Warnings</b> — value outside the training range (the model is extrapolating).</li>
    </ul>
    <p class="small">Model version: <code>{MODEL_VERSION}</code> · <a href="/docs">API docs</a> · <a href="/model-info">model info (JSON)</a></p>
  </div>

<script>
const fields = {FEATURES};
const profiles = {profiles_js};
document.getElementById('go').addEventListener('click', async () => {{
  const body = {{}};
  for (const f of fields) {{
    const v = document.getElementById(f).value;
    body[f] = v === '' ? null : Number(v);
  }}
  const out = document.getElementById('out');
  out.textContent = 'Predicting...';
  document.querySelectorAll('tr.pick').forEach(tr => tr.classList.remove('pick'));
  try {{
    const r = await fetch('/predict', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify(body)}});
    const d = await r.json();
    const conf = d.confidence === 'high' ? '<span class="ok">high</span>' : '<span class="warn">low</span>';
    const warn = (d.warnings && d.warnings.length) ? '<br><span class="warn">Warnings:</span><ul>' + d.warnings.map(w => '<li>'+w+'</li>').join('') + '</ul>' : '';
    const p = profiles.find(x => x.cluster === d.segment);
    const action = p ? p.action : '';
    out.innerHTML = '<b>Predicted segment:</b> ' + d.segment + ' — <b>' + d.segment_name + '</b><br>' +
      '<b>Confidence:</b> ' + conf + ' (distance ' + d.distance_to_centroid + ')<br>' +
      '<b>Why this group:</b> ' + (action || 'See the table below.') + warn +
      '<br><br><small>In plain language: this customer is most similar to the "' + d.segment_name + '" group in the table (highlighted). The model chose it because it is the nearest cluster centre in standardized feature space.</small>';
    const row = document.getElementById('seg-' + d.segment);
    if (row) {{ row.classList.add('pick'); row.scrollIntoView({{behavior:'smooth', block:'center'}}); }}
  }} catch (e) {{
    out.textContent = 'Error: ' + e;
  }}
}});
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "k": METADATA["k"],
        "n_features": len(FEATURES),
    }


@app.get("/model-info")
def model_info() -> dict:
    return METADATA


@app.post("/predict", response_model=Prediction)
def predict(customer: CustomerFeatures) -> Prediction:
    return _predict_one(customer.model_dump())


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[CustomerFeatures]) -> list[Prediction]:
    if not customers:
        raise HTTPException(status_code=422, detail="Send at least one customer.")
    if len(customers) > 1000:
        raise HTTPException(status_code=422, detail="Batch limit is 1000 customers per call.")
    return [_predict_one(c.model_dump()) for c in customers]
