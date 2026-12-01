"""Runs the slow ExtraTrees checks once and saves them to data/model/ for the dashboard.

Run from the repo folder after data/yield_data.csv changes:
    python scripts/build_model_results.py
then commit the data/model/ folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import extratrees_model as T  # noqa: E402

data, raw, feats, _ = T.load()
res = T.evaluate(data, feats)
T.save_results(res)
print(res["scores"].round(3))
print("Saved to", T.RESULTS)
