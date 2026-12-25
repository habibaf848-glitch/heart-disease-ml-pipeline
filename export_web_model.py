import json
import joblib

pipe = joblib.load("model.joblib")
prep = pipe.named_steps["prep"]
clf = pipe.named_steps["model"]

num_pipe = prep.named_transformers_["num"]
cat_pipe = prep.named_transformers_["cat"]

num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

num_imputer = num_pipe.named_steps["impute"]
num_scaler = num_pipe.named_steps["scale"]
cat_imputer = cat_pipe.named_steps["impute"]
cat_encoder = cat_pipe.named_steps["onehot"]

params = {
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "num_medians": num_imputer.statistics_.tolist(),
    "num_centers": num_scaler.center_.tolist(),
    "num_scales": num_scaler.scale_.tolist(),
    "cat_modes": cat_imputer.statistics_.tolist(),
    "cat_categories": [c.tolist() for c in cat_encoder.categories_],
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
}

with open("model_params.json", "w") as f:
    json.dump(params, f, indent=2)

print("Done! Created model_params.json")