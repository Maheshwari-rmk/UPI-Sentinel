# UPI Sentinel: integrated pipeline

    pip install -r requirements.txt
    python pipeline.py              # 80% target recall
    python pipeline.py --recall 0.9

Outputs: `outputs/comparison.csv` (systems A, B, C) and `outputs/scored_alerts.csv`
(test-period alerts with score, priority and reason, for the dashboard).

All data is simulated by `generate_data.py`. Results do not show real-world performance.
Split by time: days 1-36 train, 37-48 validation (thresholds), 49-60 test.
Uses XGBoost if installed, otherwise Random Forest.
Network detection and risk engine are adapted from a teammate's step 5 and step 6 scripts.
