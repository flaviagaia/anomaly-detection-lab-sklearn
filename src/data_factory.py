from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


def build_transaction_dataset(seed: int = 42, normal_rows: int = 850, anomaly_rows: int = 70) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    normal = pd.DataFrame(
        {
            "amount": rng.normal(180, 45, normal_rows),
            "hour_of_day": rng.integers(7, 22, normal_rows),
            "velocity_24h": rng.normal(2.3, 0.9, normal_rows),
            "distance_km": rng.normal(8, 5, normal_rows),
            "risk_flag_count": rng.poisson(0.4, normal_rows),
            "label": "normal",
        }
    )

    anomalies = pd.DataFrame(
        {
            "amount": rng.normal(980, 210, anomaly_rows),
            "hour_of_day": rng.integers(0, 6, anomaly_rows),
            "velocity_24h": rng.normal(8.0, 1.8, anomaly_rows),
            "distance_km": rng.normal(85, 24, anomaly_rows),
            "risk_flag_count": rng.poisson(3.0, anomaly_rows),
            "label": "anomaly",
        }
    )

    dataframe = pd.concat([normal, anomalies], ignore_index=True)
    dataframe["amount"] = dataframe["amount"].clip(lower=5).round(2)
    dataframe["velocity_24h"] = dataframe["velocity_24h"].clip(lower=0.1).round(2)
    dataframe["distance_km"] = dataframe["distance_km"].clip(lower=0.1).round(2)
    return dataframe.sample(frac=1.0, random_state=42).reset_index(drop=True)


def ensure_raw_dataset(base_dir: str | Path) -> Path:
    base_path = Path(base_dir)
    raw_dir = base_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "transactions.csv"
    dataframe = build_transaction_dataset()
    with NamedTemporaryFile("w", suffix=".csv", delete=False, dir=raw_dir, encoding="utf-8") as tmp_file:
        temp_path = Path(tmp_file.name)
    try:
        dataframe.to_csv(temp_path, index=False)
        temp_path.replace(csv_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return csv_path
