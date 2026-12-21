"""
Train and package the Isoko customer-segmentation model.

Why this file exists
--------------------
The notebooks explore the data interactively. For deployment we need ONE
self-contained object that can be loaded later and fed new records. That object
is a scikit-learn ``Pipeline`` that bundles:

    1. preprocessing (median imputation + standard scaling [+ one-hot encoding])
    2. the K-Means clusterer

Because preprocessing and model live in the same Pipeline, new data is always
transformed exactly the way the training data was. This is the single biggest
cause of "model works in the notebook but not in production" bugs.

Usage
-----
    python train.py                         # defaults: notebooks/isoko_customers.csv
    python train.py --data path/to.csv
    python train.py --with-categoricals     # also use Gender + District

Outputs (in ./artifacts by default)
-----------------------------------
    model.joblib   -> the fitted Pipeline (this is what app.py loads)
    metadata.json  -> features, metrics, cluster profiles, ranges, version
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_DATA = PROJECT_ROOT / "notebooks" / "isoko_customers.csv"
DEFAULT_ARTIFACTS = BASE_DIR / "artifacts"

ID_COLUMN = "CustomerID"

# The behavioural features used in Question 1 of the notebook.
NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome_RWF",
    "VisitsPerMonth",
    "AvgBasket_RWF",
    "MoMoPayment_Percent",
    "Distance_km",
    "Membership_Months",
]

# Optional categorical features (off by default to match the notebook exactly).
CATEGORICAL_FEATURES = ["Gender", "District"]

TARGET_K = 4
RANDOM_STATE = 42


def load_and_clean(path: Path, numeric_features: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the CSV and apply the same cleaning steps as the notebook."""
    df = pd.read_csv(path)
    rows_raw = len(df)

    # Coerce expected numeric columns (bad strings become NaN, then get imputed).
    for col in numeric_features:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1) drop exact duplicate rows
    df = df.drop_duplicates().copy()
    # 2) drop duplicate CustomerIDs, keeping the first occurrence
    if ID_COLUMN in df.columns:
        df = df.drop_duplicates(subset=ID_COLUMN, keep="first").copy()

    report = {
        "rows_raw": rows_raw,
        "rows_after_dedup": len(df),
        "duplicates_removed": rows_raw - len(df),
    }
    return df, report


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Create the preprocessing recipe (impute + scale [+ encode])."""
    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", numeric_pipe, numeric_features)
    ]

    if categorical_features:
        categorical_pipe = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                # handle_unknown='ignore' => unseen category -> all-zero row, no crash
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


SEGMENT_ACTIONS = {
    "High-value loyalists": "Loyalty rewards, premium offers, and personal service to keep them.",
    "Mid-income regulars": "Cross-sell and bundle promotions to grow basket size.",
    "Frequent low-spend": "Volume discounts and basket-building deals (buy more, save more).",
    "Young new joiners": "Mobile-money promos, delivery incentives, and onboarding offers.",
}


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Assign human-readable names that mirror the report, derived from profiles.

    We do NOT hardcode "cluster 0 = ..." because cluster ids are arbitrary after
    retraining. Instead we read the profile table and choose names by rules.
    """
    names: dict[int, str] = {}
    income = profile["MonthlyIncome_RWF"]
    visits = profile["VisitsPerMonth"]
    age = profile["Age"]

    for cluster in profile.index:
        if income[cluster] == income.max():
            names[cluster] = "High-value loyalists"
        elif visits[cluster] == visits.max():
            names[cluster] = "Frequent low-spend"
        elif age[cluster] == age.min():
            names[cluster] = "Young new joiners"
        else:
            names[cluster] = "Mid-income regulars"

    # Guarantee unique labels (append a number on ties).
    seen: dict[str, int] = {}
    for cluster, name in names.items():
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[cluster] = f"{name} ({seen[name]})"
    return names


def jsonable(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars to plain Python for JSON."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return jsonable(value.tolist())
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and package the segmentation model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the CSV file.")
    parser.add_argument(
        "--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="Output directory."
    )
    parser.add_argument("--k", type=int, default=TARGET_K, help="Number of clusters.")
    parser.add_argument(
        "--with-categoricals",
        action="store_true",
        help="Also use Gender and District (one-hot encoded).",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"Data file not found: {args.data}\n"
            f"Hint: run from the project root or pass --data <path>."
        )

    categorical_features = CATEGORICAL_FEATURES if args.with_categoricals else []
    features = NUMERIC_FEATURES + categorical_features

    df, clean_report = load_and_clean(args.data, NUMERIC_FEATURES)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    X = df[features].copy()

    preprocessor = build_preprocessor(NUMERIC_FEATURES, categorical_features)
    clusterer = KMeans(n_clusters=args.k, random_state=RANDOM_STATE, n_init=10)
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("cluster", clusterer)])

    pipeline.fit(X)

    # Transformed training matrix + labels (needed for metrics & PCA).
    Xt = pipeline.named_steps["preprocess"].transform(X)
    labels = pipeline.named_steps["cluster"].labels_

    # --- Quality metrics (the "accuracy" proxies for unsupervised learning) ---
    silhouette = float(silhouette_score(Xt, labels))

    # Consensus check: independent Ward hierarchical clustering, compared by ARI.
    hier = AgglomerativeClustering(n_clusters=args.k, linkage="ward")
    hier_labels = hier.fit_predict(Xt)
    ari = float(adjusted_rand_score(labels, hier_labels))

    # PCA explained variance (for interpretation / visualization fidelity).
    pca = PCA()
    pca.fit(Xt)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_for_80 = int(np.argmax(cum_var >= 0.8) + 1)

    # --- Cluster profiles in original units + training ranges for validation ---
    df_labeled = df.assign(_cluster=labels)
    profile = df_labeled.groupby("_cluster")[NUMERIC_FEATURES].mean().round(2)
    sizes = df_labeled["_cluster"].value_counts().sort_index()
    profile["Size"] = sizes
    segment_names = name_segments(profile)

    # Distance of training points to their own centroid -> confidence threshold.
    centers = pipeline.named_steps["cluster"].cluster_centers_
    dists = np.linalg.norm(Xt - centers[labels], axis=1)
    distance_p95 = float(np.percentile(dists, 95))
    distance_mean = float(np.mean(dists))

    numeric_stats = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std(ddof=0)),
        }
        for col in NUMERIC_FEATURES
    }

    cluster_profiles = []
    for cluster in profile.index:
        name = segment_names[int(cluster)]
        entry = {
            "cluster": int(cluster),
            "name": name,
            "action": SEGMENT_ACTIONS.get(name, "Review this segment and define an action."),
        }
        entry.update({col: float(profile.loc[cluster, col]) for col in NUMERIC_FEATURES})
        entry["Size"] = int(profile.loc[cluster, "Size"])
        cluster_profiles.append(entry)

    metadata = {
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_file": str(args.data),
        "cleaning": clean_report,
        "k": args.k,
        "features": features,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": categorical_features,
        "with_categoricals": bool(categorical_features),
        "random_state": RANDOM_STATE,
        "metrics": {
            "silhouette": silhouette,
            "ari_vs_hierarchical": ari,
            "inertia": float(pipeline.named_steps["cluster"].inertia_),
            "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
            "pca_components_for_80pct": n_for_80,
            "distance_to_centroid_p95": distance_p95,
            "distance_to_centroid_mean": distance_mean,
        },
        "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
        "segment_names": {int(k): v for k, v in segment_names.items()},
        "cluster_profiles": cluster_profiles,
        "numeric_stats": numeric_stats,
    }

    args.artifacts.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts / "model.joblib"
    metadata_path = args.artifacts / "metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(jsonable(metadata), indent=2))

    print("Training complete")
    print(f"  rows used          : {len(df)}")
    print(f"  features           : {features}")
    print(f"  clusters (k)       : {args.k} -> sizes { {int(k): int(v) for k, v in sizes.items()} }")
    print(f"  silhouette         : {silhouette:.3f}")
    print(f"  ARI vs hierarchical: {ari:.3f}")
    print(f"  PCA comps for 80%  : {n_for_80}")
    print(f"  model saved to     : {model_path}")
    print(f"  metadata saved to  : {metadata_path}")


if __name__ == "__main__":
    main()
