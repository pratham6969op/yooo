"""Optional Phase 5 step: train a gradient-boosted model on your logs.   python train_model.py [--data-dir data]
Needs:  pip install pandas scikit-learn joblib
"""
import argparse
from pathlib import Path

from vd.trainkit import format_train_report, train_and_report

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--before", type=int, default=10, help="a second counts as 'clipped' if a clip is made this many s before ...")
ap.add_argument("--after", type=int, default=20, help="... to this many s after it")
a = ap.parse_args()
d = Path(a.data_dir)
print(format_train_report(train_and_report(str(d / "metrics.sqlite"), a.before, a.after, model_path=d / "model.joblib")))
