# ===== Section 08: save the fitted model and everything the Streamlit app needs =====
# Run this AFTER the XAI cells (and after the calibration cell, if you ran it).
import json
import joblib
import shap
import sklearn
from datetime import date
from importlib import metadata
from pathlib import Path
from sklearn.metrics import brier_score_loss

OUT = Path("hotel_cancellation_app")
(OUT / "model").mkdir(parents=True, exist_ok=True)


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


prep = final_pipe.named_steps["prep"]

# feature names in the order the ColumnTransformer outputs them
saved_feature_names = []
for tname, trans, cols in prep.transformers_:
    if tname == "cat":
        saved_feature_names += list(trans.get_feature_names_out(cols))
    elif tname in ("log", "num"):
        saved_feature_names += list(cols)

# use the calibrated model for display only if it actually improved the Brier score
use_calibrated, brier_raw, brier_cal = False, None, None
brier_raw = float(brier_score_loss(y_test, final_pipe.predict_proba(X_test)[:, 1]))
if "calibrated" in globals():
    brier_cal = float(brier_score_loss(y_test, calibrated.predict_proba(X_test)[:, 1]))
    use_calibrated = brier_cal < brier_raw

schema = {
    "model_name": FINAL_MODEL,
    "tuned": bool(USE_TUNED),
    "use_calibrated": bool(use_calibrated),
    "brier_raw": brier_raw,
    "brier_calibrated": brier_cal,
    "input_columns": list(X_train.columns),
    "dtypes": {c: str(t) for c, t in X_train.dtypes.items()},
    "categories": {c: sorted(X[c].astype(str).unique().tolist()) for c in cat_cols + new_cat},
    "caps": {k: float(v) for k, v in caps.items()},
    "feature_names": saved_feature_names,
    "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
    "sklearn_version": sklearn.__version__,
    "saved_on": str(date.today()),
}
(OUT / "model" / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

joblib.dump(final_pipe, OUT / "model" / "pipeline.joblib", compress=3)
if use_calibrated:
    joblib.dump(calibrated, OUT / "model" / "calibrated.joblib", compress=3)

background = shap.sample(_dense(prep.transform(X_train)), 100, random_state=RANDOM_STATE)
np.save(OUT / "model" / "shap_background.npy", np.asarray(background))

# pinned requirements: saved models only load reliably on the same library versions
pkgs = ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "shap", "joblib", "matplotlib"]
lines = [f"{p}=={metadata.version(p)}" for p in pkgs] + ["streamlit>=1.30"]
(OUT / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# smoke test: the reloaded pipeline must reproduce the in-memory predictions exactly
reloaded = joblib.load(OUT / "model" / "pipeline.joblib")
assert np.allclose(reloaded.predict_proba(X_test.head(200)), final_pipe.predict_proba(X_test.head(200)))
print("Saved to", OUT.resolve())
print("Calibrated scores shown in app:", use_calibrated, "| Brier raw/calibrated:", brier_raw, brier_cal)
print("Now copy app.py and inference.py into", OUT, "and run:  streamlit run app.py")
