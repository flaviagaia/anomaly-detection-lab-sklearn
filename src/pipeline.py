from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.data_factory import ensure_raw_dataset


FEATURE_COLUMNS = ["amount", "hour_of_day", "velocity_24h", "distance_km", "risk_flag_count"]


def _evaluate(y_true, anomaly_flags) -> dict[str, float]:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, anomaly_flags)), 4),
        "average_precision": round(float(average_precision_score(y_true, anomaly_flags)), 4),
        "precision": round(float(precision_score(y_true, anomaly_flags, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, anomaly_flags, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, anomaly_flags, zero_division=0)), 4),
    }


def run_pipeline(base_dir: str | Path) -> dict:
    base_path = Path(base_dir)
    csv_path = ensure_raw_dataset(base_path)
    dataframe = pd.read_csv(csv_path)

    y_true = (dataframe["label"] == "anomaly").astype(int).to_numpy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(dataframe[FEATURE_COLUMNS])

    contamination = float(y_true.mean())

    iso = IsolationForest(random_state=42, contamination=contamination)
    iso_flags = (iso.fit_predict(scaled) == -1).astype(int)

    lof = LocalOutlierFactor(n_neighbors=25, contamination=contamination)
    lof_flags = (lof.fit_predict(scaled) == -1).astype(int)

    ocsvm = OneClassSVM(nu=contamination, gamma="scale")
    ocsvm_flags = (ocsvm.fit_predict(scaled) == -1).astype(int)

    evaluations = {
        "isolation_forest": _evaluate(y_true, iso_flags),
        "local_outlier_factor": _evaluate(y_true, lof_flags),
        "one_class_svm": _evaluate(y_true, ocsvm_flags),
    }

    selected_model = max(evaluations, key=lambda key: evaluations[key]["average_precision"])

    artifacts_dir = base_path / "artifacts"
    processed_dir = base_path / "data" / "processed"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = artifacts_dir / "anomaly_bundle.joblib"
    report_path = processed_dir / "anomaly_detection_report.json"

    joblib.dump(
        {
            "scaler": scaler,
            "isolation_forest": iso,
            "feature_columns": FEATURE_COLUMNS,
        },
        bundle_path,
    )

    summary = {
        "dataset_rows": int(len(dataframe)),
        "anomaly_rate": round(float(y_true.mean()), 4),
        "selected_model": selected_model,
        "candidate_results": evaluations,
        "bundle_artifact": str(bundle_path),
        "report_artifact": str(report_path),
    }

    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
