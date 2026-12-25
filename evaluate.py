"""Member 4: final test evaluation. Run once, from Day 19."""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, recall_score, roc_auc_score)
from data import SEED, load_split

X, y = load_split("test")
model = joblib.load("model.joblib")
pred = model.predict(X)
proba = model.predict_proba(X)[:, 1]
Path("plots").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

report = (f"accuracy: {accuracy_score(y, pred):.3f}\nf1: {f1_score(y, pred):.3f}\n"
          f"roc_auc: {roc_auc_score(y, proba):.3f}\n\n{classification_report(y, pred)}")
for sex, label in [(0, "female"), (1, "male")]:
    m = X["sex"] == sex
    report += f"\n{label}: n={m.sum()}, recall={recall_score(y[m], pred[m], zero_division=0):.3f}"
print(report)
Path("results/test_metrics.txt").write_text(report)

ConfusionMatrixDisplay.from_predictions(y, pred)
plt.savefig("plots/confusion_matrix.png"); plt.close()
RocCurveDisplay.from_predictions(y, proba)
plt.savefig("plots/roc_curve.png"); plt.close()

imp = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=20, random_state=SEED)
pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh()
plt.tight_layout(); plt.savefig("plots/feature_importance.png"); plt.close()
