"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
v = res.get("validation", {})
rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")} for k, m in v.items() if isinstance(m, dict) and "auc" in m]
pred_path = rd("holdout_predictions.csv")
if os.path.exists(pred_path):
    pred = pd.read_csv(pred_path)
    if "p_fail" in pred.columns and pred["p_fail"].notna().any():
        r1, r2, r3 = st.columns(3)
        r1.metric("Mean predicted failure risk", f"{pred['p_fail'].mean():.1%}")
        r2.metric("Median predicted failure risk", f"{pred['p_fail'].median():.1%}")
        r3.metric("90th percentile risk", f"{pred['p_fail'].quantile(0.90):.1%}")
    else:
        st.info("holdout_predictions.csv must contain valid p_fail values.")
else:
    st.info("Create holdout_predictions.csv to show the risk summary.")
if rows:
    st.dataframe(pd.DataFrame(rows))
else:
    st.info("Time-based validation model metrics are missing from results.json.")
st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15))

st.header("3. Recommended actions and budget")
st.bar_chart(dec.action.value_counts())

eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
if eb:
    st.dataframe(
        pd.DataFrame([eb]).T.rename(
            columns={0: "estimated benefit (EGP)"}
        )
    )
else:
    st.info("Add the policy baseline comparisons to results.json.")
st.header("4. Customer segments")
segments_path = rd("segments.csv")
if os.path.exists(segments_path):
    segments = pd.read_csv(segments_path)
    if {"customer_id", "cluster"} <= set(segments.columns):
        profile = segments.groupby("cluster").size().rename("customers").reset_index()
        profile["customer_share"] = profile["customers"] / len(segments)
        profile["profile"] = profile["cluster"].astype(str).map(res.get("segment_interpretations", {}))
        st.dataframe(profile)
        segment_analysis = (res.get("decision", {}) or {}).get("segments_analysis", {})
        st.write(
            "Segment-policy validation:",
            segment_analysis.get("claim", "not reported"),
            "| simulated benefit difference:",
            segment_analysis.get("difference", "not reported"),
        )
        if segment_analysis.get("segment_table"):
            st.subheader("Segment-level policy outcomes")
            st.dataframe(pd.DataFrame(segment_analysis["segment_table"]))
    else:
        st.info("segments.csv must contain customer_id and cluster columns.")
else:
    st.info("Create segments.csv and add cluster interpretations to results.json.")

st.header("5. Recommendation")
segment_claim = (res.get("decision", {}) or {}).get("segments_analysis", {}).get("claim")
if segment_claim == "helps":
    st.success("Pilot the segment-informed policy as decision support; track action rates, simulated costs, and real outcomes before expanding.")
elif segment_claim == "hurts":
    st.warning("Use the policy without segment adjustments; the validation result does not support segment-based targeting.")
elif segment_claim == "no_difference":
    st.info("Prefer the simpler policy without segment adjustments and monitor whether segment patterns change over time.")
else:
    st.info("Validate the segment-informed policy before using customer segments to change operational actions.")
