"""Streamlit app: hotel booking cancellation risk.  Run with:  streamlit run app.py"""
from datetime import date, timedelta

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import inference as inf

st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return inf.load_bundle()


@st.cache_resource(show_spinner=False)
def get_explainer():
    return inf.make_explainer(get_bundle())


# ---------------------------------------------------------------- load + schema check
try:
    bundle = get_bundle()
except FileNotFoundError:
    st.error("Model files not found. Run the 'Section 08' cell in the notebook first, so the "
             "`model/` folder (pipeline.joblib, schema.json, shap_background.npy) sits next to app.py.")
    st.stop()

schema = bundle.schema
problems = inf.check_schema(bundle)
if problems:
    st.error("The app's feature schema does not match the trained pipeline:\n\n"
             + "\n".join(f"- {p}" for p in problems))
    st.stop()

score_label, score_note = inf.score_labels(bundle)
cats = schema["categories"]


def pick(label, field, default=None, container=st):
    opts = cats[field]
    return container.selectbox(label, opts, index=opts.index(default) if default in opts else 0)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About this model")
    st.write(f"**Model:** {schema['model_name']} ({'tuned' if schema['tuned'] else 'default'})")
    tm = schema.get("test_metrics", {})
    if tm:
        st.write("**Held-out test results**")
        st.dataframe(pd.Series(tm, name="test").to_frame().T.round(3), hide_index=True)
    st.caption("Trained on two Portuguese hotels (about 2015-2017). It may not generalise to other "
               "hotels, countries or periods. Use it to support decisions, not to make them alone.")

st.title("🏨 Hotel booking cancellation risk")
st.write("Estimate how likely a booking is to be cancelled, using only information known at booking time, "
         "and see which factors drive the prediction.")

tab_single, tab_batch = st.tabs(["Single booking", "Batch (CSV)"])

# ---------------------------------------------------------------- single booking
with tab_single:
    with st.form("booking_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Stay")
            hotel = pick("Hotel", "hotel", "City Hotel")
            booking_date = st.date_input("Booking date", value=date.today())
            arrival_date = st.date_input("Arrival date", value=date.today() + timedelta(days=30))
            nights = st.number_input("Nights", 1, 30, 3, step=1)
            adr = st.number_input("Average daily rate (ADR, EUR)", 0.0, 999.99, 100.0, step=5.0)
        with c2:
            st.subheader("Guests")
            adults = st.number_input("Adults", 0, 10, 2, step=1)
            children = st.number_input("Children", 0, 5, 0, step=1)
            babies = st.number_input("Babies", 0, 4, 0, step=1)
            country = pick("Country of origin", "country", "PRT")
            customer_type = pick("Customer type", "customer_type", "Transient")
            is_repeated_guest = st.checkbox("Repeated guest")
            prev_canc = st.number_input("Previous cancellations", 0, 30, 0, step=1)
            prev_ok = st.number_input("Previous bookings not cancelled", 0, 80, 0, step=1)
        with c3:
            st.subheader("Booking details")
            market_segment = pick("Market segment", "market_segment", "Online TA")
            channel = pick("Distribution channel", "distribution_channel", "TA/TO")
            deposit_type = pick("Deposit type", "deposit_type", "No Deposit")
            meal = pick("Meal plan", "meal", "BB")
            room = pick("Reserved room type", "reserved_room_type", "A")
            agent = pick("Agent", "agent", "No_Agent")
            has_company = st.checkbox("Booked through a company")
            parking = st.number_input("Car parking spaces", 0, 8, 0, step=1)
            requests = st.number_input("Special requests", 0, 5, 0, step=1)
            waiting = st.number_input("Days on waiting list", 0, 400, 0, step=1)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        rec = dict(hotel=hotel, booking_date=booking_date, arrival_date=arrival_date, nights=nights,
                   adults=adults, children=children, babies=babies, meal=meal, country=country,
                   market_segment=market_segment, distribution_channel=channel,
                   is_repeated_guest=int(is_repeated_guest), previous_cancellations=prev_canc,
                   previous_bookings_not_canceled=prev_ok, reserved_room_type=room,
                   deposit_type=deposit_type, agent=agent, has_company=int(has_company),
                   customer_type=customer_type, adr=adr, days_in_waiting_list=waiting,
                   required_car_parking_spaces=parking, total_of_special_requests=requests)
        clean, errors, warns = inf.validate_record(rec, schema)

        if errors:
            st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            for w in warns + inf.capped_notes(clean, schema):
                st.warning(w)
            row = inf.build_row(clean, schema)
            res = inf.score_frame(bundle, row).iloc[0]

            m1, m2, m3 = st.columns(3)
            m1.metric(score_label, f"{res.shown_score:.0%}")
            m2.metric("Model flag (score >= 0.5)", res.model_flag)
            m3.metric("Risk band (illustrative)", res.risk_band)
            st.progress(float(min(max(res.shown_score, 0), 1)))
            st.caption(score_note)

            st.subheader("Why this prediction?")
            try:
                with st.spinner("Computing SHAP explanation..."):
                    expl = inf.explain_row(bundle, get_explainer(), row)
                import shap
                fig = plt.figure()
                shap.plots.waterfall(expl[0], max_display=10, show=False)
                fig = plt.gcf()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.markdown("**In plain language** (largest effects first):")
                for name, val in inf.top_factors(expl, row, schema, k=5):
                    arrow = "raises" if val > 0 else "lowers"
                    st.markdown(f"- `{name}` **{arrow}** the cancellation score ({val:+.3f})")
                st.caption("Red bars push the score up, blue bars push it down. Values are SHAP "
                           "contributions to the model's raw score, relative to an average booking.")
            except Exception as exc:  # noqa: BLE001
                st.info(f"The explanation could not be computed for this input ({type(exc).__name__}).")

            with st.expander("Features sent to the model"):
                st.dataframe(row.T.rename(columns={0: "value"}).astype(str))

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with one booking per row. Rows with problems are reported, not scored.")
    template = pd.DataFrame([{**inf._example_record(schema), "booking_date": "2017-01-01",
                              "arrival_date": "2017-02-01", **{k: v for k, v in inf.DEFAULTS.items()}}])
    template = template[inf.RECORD_FIELDS]
    st.download_button("Download CSV template", template.to_csv(index=False), "booking_template.csv", "text/csv")
    st.caption("Optional columns (defaults used if empty): " + ", ".join(inf.DEFAULTS))

    up = st.file_uploader("Bookings CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception:  # noqa: BLE001
            st.error("That file could not be read as a CSV.")
            st.stop()
        absent = [c for c in inf.REQUIRED if c not in raw.columns]
        if absent:
            st.error("Missing required columns: " + ", ".join(absent))
        elif raw.empty:
            st.error("The file has no rows.")
        elif len(raw) > 5000:
            st.error("Please upload at most 5,000 rows at a time.")
        else:
            rows, bad = [], []
            for i, rec in raw.iterrows():
                clean, errors, _ = inf.validate_record(rec.to_dict(), schema)
                if errors:
                    bad.append({"row": i + 2, "problems": " | ".join(errors)})
                else:
                    r = inf.build_row(clean, schema)
                    r.index = [i]
                    rows.append(r)
            if rows:
                X = pd.concat(rows)
                out = raw.loc[X.index].join(inf.score_frame(bundle, X)[["shown_score", "model_flag", "risk_band"]]
                                            .rename(columns={"shown_score": score_label}))
                st.success(f"Scored {len(out)} of {len(raw)} rows.")
                st.dataframe(out, use_container_width=True)
                st.download_button("Download scored CSV", out.to_csv(index=False), "scored_bookings.csv", "text/csv")
                st.caption(score_note)
            if bad:
                st.error(f"{len(bad)} row(s) were skipped:")
                st.dataframe(pd.DataFrame(bad), use_container_width=True, hide_index=True)
