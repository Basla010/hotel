# Hotel Booking Cancellation Risk (Streamlit app)

Predicts whether a hotel booking will be cancelled, using only information known at booking time,
and explains each prediction with SHAP.

## Launch locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The `model/` folder (pipeline.joblib, schema.json, shap_background.npy, optional calibrated.joblib)
is created by the **Section 08** cell at the end of the notebook. Keep it next to `app.py`.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (single booking + CSV batch) |
| `inference.py` | Validation, feature building, scoring, SHAP |
| `model/` | Saved fitted pipeline (preprocessing + model), schema, SHAP background |
| `requirements.txt` | Pinned versions used for training |
| `tests/test_inference.py` | `pytest -q` checks schema match and input validation |

## How the app meets the requirements
- **Saved pipeline:** one joblib file holds imputation-free preprocessing (log, scaling, one-hot) + model.
- **Same schema:** at start-up the app compares its feature columns with the pipeline's `feature_names_in_` and stops with a clear message if they differ.
- **Validation:** required fields, types, ranges, dates, guest count and unknown categories give friendly messages, never a crash. Training caps (99th percentile) are re-applied and the user is told when they trigger.
- **Scores:** if the isotonic-calibrated model improved the Brier score it is shown as a probability; otherwise the number is labelled a *risk score* (the model was trained on oversampled data).
- **XAI:** SHAP waterfall plus a plain-language top-5 list for every prediction.

## Data and limits
Dataset: "Hotel booking demand" (Antonio, Almeida & Nunes, 2019, *Data in Brief*; Kaggle copy), CC BY 4.0.
Two Portuguese hotels, about 2015-2017, so results may not transfer to other hotels or countries.
Deposit type is very predictive partly because of how the data was recorded; interpret it with care.

## Deploy online (optional)
Push this folder to GitHub (include `model/`), then create an app on Streamlit Community Cloud with
`app.py` as the entry point.
