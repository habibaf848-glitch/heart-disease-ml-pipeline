"""Member 3: tune and compare models on the training set only."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from data import SEED, load_split
from preprocessing import build_preprocessor

X, y = load_split("train")
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

models = {
    "baseline": (DummyClassifier(strategy="most_frequent"), {}),
    "logreg": (LogisticRegression(max_iter=5000),
               {"model__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(random_state=SEED),
                      {"model__n_estimators": [200, 500],
                       "model__max_depth": [None, 5, 10],
                       "model__min_samples_leaf": [1, 5]}),
    "grad_boost": (GradientBoostingClassifier(random_state=SEED),
                   {"model__n_estimators": [100, 200],
                    "model__learning_rate": [0.03, 0.1],
                    "model__max_depth": [2, 3]}),
}

Path("results").mkdir(exist_ok=True)
rows, best_score, best = [], -1, None
for name, (clf, grid) in models.items():
    pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
    grid = {**grid, "prep__num__scale": [StandardScaler(), RobustScaler()]}
    search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X, y)
    pd.DataFrame(search.cv_results_).to_csv(f"results/{name}_cv.csv", index=False)
    std = search.cv_results_["std_test_score"][search.best_index_]
    rows.append({"model": name, "cv_roc_auc": search.best_score_, "std": std,
                 "params": str(search.best_params_)})
    if search.best_score_ > best_score:
        best_score, best = search.best_score_, search.best_estimator_

table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
table.to_csv("results/comparison.csv", index=False)
print(table.to_string(index=False))
joblib.dump(best, "model.joblib")
