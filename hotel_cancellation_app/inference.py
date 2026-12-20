"""Inference logic for the hotel cancellation app (no Streamlit imports, so it is testable).

Loads the artifacts written by the notebook's "Section 08" cell (model/ folder), validates
raw user input, rebuilds the exact feature schema used in training, scores bookings and
produces SHAP explanations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "model"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# ---- what the user provides (friendly fields; the model features are derived from these) ----
REQUIRED = ["hotel", "booking_date", "arrival_date", "nights", "adults", "meal", "country",
            "market_segment", "distribution_channel", "reserved_room_type", "deposit_type",
            "customer_type", "adr"]
DEFAULTS = {"children": 0, "babies": 0, "is_repeated_guest": 0, "previous_cancellations": 0,
            "previous_bookings_not_canceled": 0, "agent": "No_Agent", "has_company": 0,
            "days_in_waiting_list": 0, "required_car_parking_spaces": 0,
            "total_of_special_requests": 0}
RECORD_FIELDS = ["hotel", "booking_date", "arrival_date", "nights", "adults", "children", "babies",
                 "meal", "country", "market_segment", "distribution_channel", "is_repeated_guest",
                 "previous_cancellations", "previous_bookings_not_canceled", "reserved_room_type",
                 "deposit_type", "agent", "has_company", "customer_type", "adr",
                 "days_in_waiting_list", "required_car_parking_spaces", "total_of_special_requests"]
CATEGORICAL = ["hotel", "meal", "country", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "agent", "customer_type"]

# Allowed ranges mirror the cleaning rules used in training (rows outside them were removed).
INT_RULES = {"nights": (1, 30), "adults": (0, 10), "children": (0, 5), "babies": (0, 4),
             "is_repeated_guest": (0, 1), "previous_cancellations": (0, 30),
             "previous_bookings_not_canceled": (0, 80), "days_in_waiting_list": (0, 400),
             "has_company": (0, 1), "required_car_parking_spaces": (0, 8),
             "total_of_special_requests": (0, 5)}
FLOAT_RULES = {"adr": (0.0, 999.99)}


# ------------------------------------------------------------------ loading
@dataclass
class Bundle:
    pipeline: object
    calibrated: object | None
    schema: dict
    background: np.ndarray

    @property
    def feature_names(self):
        return self.schema["feature_names"]


def load_bundle(model_dir: Path = MODEL_DIR) -> Bundle:
    model_dir = Path(model_dir)
    schema = json.loads((model_dir / "schema.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(model_dir / "pipeline.joblib")
    cal_path = model_dir / "calibrated.joblib"
    calibrated = joblib.load(cal_path) if (schema.get("use_calibrated") and cal_path.exists()) else None
    background = np.load(model_dir / "shap_background.npy")
    return Bundle(pipeline, calibrated, schema, background)


def check_schema(bundle: Bundle) -> list[str]:
    """Confirm the app's feature schema is identical to the one the pipeline was trained on."""
    problems = []
    expected = list(bundle.schema["input_columns"])
    prep = bundle.pipeline.named_steps["prep"]
    fitted = list(getattr(prep, "feature_names_in_", []))
    if fitted and fitted != expected:
        problems.append("schema.json columns differ from the fitted pipeline's columns.")
    try:
        clean, errs, _ = validate_record(_example_record(bundle.schema), bundle.schema)
        if errs:
            raise ValueError("; ".join(errs))
        sample = build_row(clean, bundle.schema)
        if list(sample.columns) != (fitted or expected):
            problems.append("The app builds different columns than the pipeline expects.")
        n_out = prep.transform(sample).shape[1]
        if n_out != len(bundle.feature_names):
            problems.append("Number of transformed features does not match the saved feature names.")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"Could not build a test row: {exc}")
    return problems


def _example_record(schema: dict) -> dict:
    cats = schema["categories"]
    first = lambda f: cats[f][0]  # noqa: E731
    return {"hotel": first("hotel"), "booking_date": date(2017, 1, 1), "arrival_date": date(2017, 2, 1),
            "nights": 2, "adults": 2, "meal": first("meal"), "country": first("country"),
            "market_segment": first("market_segment"), "distribution_channel": first("distribution_channel"),
            "reserved_room_type": first("reserved_room_type"), "deposit_type": first("deposit_type"),
            "customer_type": first("customer_type"), "adr": 100.0}


# ------------------------------------------------------------------ validation
def _missing(v) -> bool:
    if v is None or v is pd.NaT:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()


def _to_date(v):
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    ts = pd.to_datetime(str(v), errors="coerce")
    return None if pd.isna(ts) else ts.date()


def _to_number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _cat_str(v) -> str:
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))          # agent 7.0 from a CSV -> "7"
    return str(v).strip()


def validate_record(rec: dict, schema: dict):
    """Return (clean_record | None, errors, warnings). Never raises on bad user input."""
    errors, warnings, clean = [], [], {}

    for f in RECORD_FIELDS:
        v = rec.get(f)
        if _missing(v):
            if f in DEFAULTS:
                clean[f] = DEFAULTS[f]
            else:
                errors.append(f"'{f}' is required.")
        else:
            clean[f] = v

    for f in ("booking_date", "arrival_date"):
        if f in clean:
            d = _to_date(clean[f])
            if d is None:
                errors.append(f"'{f}' is not a valid date (use YYYY-MM-DD).")
                clean.pop(f)
            else:
                clean[f] = d

    for f, (lo, hi) in INT_RULES.items():
        if f in clean:
            n = _to_number(clean[f])
            if n is None or not float(n).is_integer():
                errors.append(f"'{f}' must be a whole number.")
                clean.pop(f)
            elif not lo <= n <= hi:
                errors.append(f"'{f}' must be between {lo} and {hi} (got {int(n)}).")
                clean.pop(f)
            else:
                clean[f] = int(n)

    for f, (lo, hi) in FLOAT_RULES.items():
        if f in clean:
            n = _to_number(clean[f])
            if n is None or np.isnan(n):
                errors.append(f"'{f}' must be a number.")
                clean.pop(f)
            elif not lo <= n <= hi:
                errors.append(f"'{f}' must be between {lo:g} and {hi:g} (got {n:g}).")
                clean.pop(f)
            else:
                clean[f] = float(n)

    for f in CATEGORICAL:
        if f in clean:
            val = _cat_str(clean[f])
            allowed = schema["categories"][f]
            if val not in allowed:
                shown = ", ".join(allowed[:8]) + (" ..." if len(allowed) > 8 else "")
                errors.append(f"'{f}' value '{val}' was not seen in training. Allowed values: {shown}")
                clean.pop(f)
            else:
                clean[f] = val

    if "booking_date" in clean and "arrival_date" in clean and clean["arrival_date"] < clean["booking_date"]:
        errors.append("Arrival date cannot be before the booking date.")
    if all(k in clean for k in ("adults", "children", "babies")):
        if clean["adults"] + clean["children"] + clean["babies"] < 1:
            errors.append("A booking needs at least one guest.")
        elif clean["adults"] == 0:
            warnings.append("No adults with children/babies is rare in the training data; treat the score with care.")

    if errors:
        return None, errors, warnings
    return clean, [], warnings


# ------------------------------------------------------------------ feature building
def build_row(clean: dict, schema: dict) -> pd.DataFrame:
    """Turn a validated record into the exact one-row DataFrame the pipeline was trained on."""
    caps = schema["caps"]
    arrival, booking = clean["arrival_date"], clean["booking_date"]

    weekend = sum((arrival + timedelta(days=i)).weekday() in (5, 6) for i in range(clean["nights"]))
    week = clean["nights"] - weekend
    lead = (arrival - booking).days

    # same 99th-percentile caps that were applied to the training data
    lead_c = min(lead, caps["lead_time"])
    adr_c = min(clean["adr"], caps["adr"])
    week_c = min(week, caps["stays_in_week_nights"])
    weekend_c = min(weekend, caps["stays_in_weekend_nights"])

    guests = clean["adults"] + clean["children"] + clean["babies"]
    row = {
        "hotel": clean["hotel"], "lead_time": lead_c,
        "arrival_date_month": MONTHS[arrival.month - 1],
        "arrival_date_week_number": int(arrival.isocalendar()[1]),
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": weekend_c, "stays_in_week_nights": week_c,
        "adults": clean["adults"], "children": clean["children"], "babies": clean["babies"],
        "meal": clean["meal"], "country": clean["country"], "market_segment": clean["market_segment"],
        "distribution_channel": clean["distribution_channel"],
        "is_repeated_guest": clean["is_repeated_guest"],
        "previous_cancellations": clean["previous_cancellations"],
        "previous_bookings_not_canceled": clean["previous_bookings_not_canceled"],
        "reserved_room_type": clean["reserved_room_type"],
        "days_in_waiting_list": clean["days_in_waiting_list"],
        "deposit_type": clean["deposit_type"], "agent": clean["agent"],
        "customer_type": clean["customer_type"], "adr": adr_c,
        "required_car_parking_spaces": clean["required_car_parking_spaces"],
        "total_of_special_requests": clean["total_of_special_requests"],
        "has_company": clean["has_company"],
        # engineered features (same definitions as the notebook)
        "total_nights": weekend_c + week_c, "total_guests": guests,
        "has_children": int((clean["children"] + clean["babies"]) > 0),
        "adr_per_guest": adr_c / guests,
        "arrival_weekday": arrival.strftime("%A"),
    }
    missing = [c for c in schema["input_columns"] if c not in row]
    if missing:
        raise KeyError(f"App cannot build model columns: {missing}")
    df = pd.DataFrame([row])[schema["input_columns"]]
    for col, dt in schema["dtypes"].items():
        if dt.startswith(("int", "float")):
            df[col] = df[col].astype(dt)
    return df


def capped_notes(clean: dict, schema: dict) -> list[str]:
    caps, notes = schema["caps"], []
    lead = (clean["arrival_date"] - clean["booking_date"]).days
    if lead > caps["lead_time"]:
        notes.append(f"Lead time {lead} days is treated as {caps['lead_time']:.0f} (training cap).")
    if clean["adr"] > caps["adr"]:
        notes.append(f"ADR {clean['adr']:.0f} is treated as {caps['adr']:.1f} (training cap).")
    return notes


# ------------------------------------------------------------------ scoring
BANDS = [(0.30, "Low"), (0.60, "Medium"), (1.01, "High")]  # illustrative bands on the shown score


def score_frame(bundle: Bundle, X: pd.DataFrame) -> pd.DataFrame:
    raw = bundle.pipeline.predict_proba(X)[:, 1]
    shown = bundle.calibrated.predict_proba(X)[:, 1] if bundle.calibrated is not None else raw
    band = [next(name for lim, name in BANDS if s < lim) for s in shown]
    return pd.DataFrame({"raw_score": raw, "shown_score": shown,
                         "model_flag": np.where(raw >= 0.5, "Likely to cancel", "Likely to stay"),
                         "risk_band": band}, index=X.index)


def score_labels(bundle: Bundle) -> tuple[str, str]:
    if bundle.calibrated is not None:
        return ("Estimated cancellation probability",
                "Isotonic-calibrated on held-out folds; it matches observed cancellation rates better "
                "than the raw score. Still an estimate, not a guarantee.")
    return ("Cancellation risk score",
            "This is a model score, NOT a calibrated probability: the model was trained on oversampled "
            "data, so raw scores run higher than real cancellation rates. Use it to rank bookings.")


# ------------------------------------------------------------------ explainability (SHAP)
def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def make_explainer(bundle: Bundle):
    import shap
    from sklearn.ensemble import RandomForestClassifier

    model = bundle.pipeline.named_steps["clf"]
    if isinstance(model, RandomForestClassifier):
        return "tree", shap.TreeExplainer(model)
    fn = lambda d: model.predict_proba(d)[:, 1]  # noqa: E731
    masker = shap.maskers.Independent(bundle.background)
    return "generic", shap.Explainer(fn, masker, feature_names=bundle.feature_names)


def explain_row(bundle: Bundle, explainer, row: pd.DataFrame):
    import shap

    kind, expl = explainer
    x = _dense(bundle.pipeline.named_steps["prep"].transform(row))
    if kind == "tree":
        sv = expl.shap_values(x)
        sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
        base = expl.expected_value
        base = base[1] if np.ndim(base) else base
        return shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=x,
                                feature_names=bundle.feature_names)
    return expl(x, max_evals=4 * x.shape[1] + 1)


def readable_name(feature: str, row: pd.DataFrame, schema: dict) -> str:
    if feature in row.columns:
        v = row[feature].iloc[0]
        return f"{feature} = {v:g}" if isinstance(v, (int, float, np.number)) else f"{feature} = {v}"
    for c in sorted(schema["categories"], key=len, reverse=True):
        if feature.startswith(c + "_"):
            val = feature[len(c) + 1:]
            return f"{c} = rare value" if val.startswith("infrequent") else f"{c} = {val}"
    return feature


def top_factors(expl, row: pd.DataFrame, schema: dict, k: int = 5):
    vals = expl.values[0]
    order = np.argsort(-np.abs(vals))[:k]
    return [(readable_name(expl.feature_names[i], row, schema), float(vals[i])) for i in order]
