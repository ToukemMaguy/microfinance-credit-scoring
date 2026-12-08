"""Small demo of the micro-loan scorecard.  Run from the repository root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from score import Scorecard  # noqa: E402

LABELS = {
    "share_late7_prev": "Share of previous loans repaid 7+ days late",
    "last_late": "Days late on the last loan with a known outcome",
    "days_since_prev_maturity": "Days since the previous loan's maturity",
    "mean_gap_prev": "Average days between settling a loan and the next request",
    "branch_group": "Branch risk group",
    "amount": "Amount requested",
}
CLASS_HINT = {"A": "standard", "B": "standard", "C": "standard", "D": "monitor", "E": "act: reminder before maturity"}
SHOWN_AS = {"share_late7_prev": "{:.0%}", "mean_gap_prev": "{:,.1f}"}

sc = Scorecard.load()
st.set_page_config(page_title="Micro-loan scorecard", layout="wide")
st.title("Micro-loan scorecard")
st.caption(f"Probability that a loan is repaid {sc.spec['default_days']}+ days late, estimated on the day it is requested. "
           "Synthetic data; grid exported by notebooks/credit_scoring.ipynb.")

left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("The request")
    first_loan = st.checkbox("First loan (no repayment history)")
    if first_loan:
        share, last, days, gap = None, None, None, None
    else:
        n_known = st.number_input("Previous loans with a known outcome", 1, 100, 6)
        n_late = st.number_input("... of which repaid 7+ days late", 0, int(n_known), 0)
        share = n_late / n_known
        last = st.number_input("Days late on the last of them (0 if on time)", 0, 365, 0)
        days = st.number_input("Days since the previous loan's maturity (negative if not yet due)", -60, 720, 2)
        gap = st.number_input("Average days between settling a loan and the next request "
                              "(leave 0 if only one previous loan)", 0.0, 365.0, 3.0, step=0.5)
        gap = None if n_known < 2 and gap == 0 else gap
    groups = sc.spec["variables"]["branch_group"]["groups"]
    branch = st.selectbox("Branch", sorted(groups), format_func=lambda b: f"{b} ({groups[b]} risk)")
    amount = st.number_input("Amount requested", 10_000, 5_000_000, 200_000, step=10_000)

loan = {"share_late7_prev": share, "last_late": last, "days_since_prev_maturity": days, "mean_gap_prev": gap,
        "branch": branch, "amount": amount}
r = sc.score(loan)

with right:
    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", r["score"])
    c2.metric("Risk class", r["risk_class"], CLASS_HINT[r["risk_class"]], delta_color="off", delta_arrow="off")
    c3.metric("Probability 7+ days late", f"{r['pd']:.1%}")
    rates = sc.spec["risk_classes"]["default_rate_train"]
    st.caption(f"Observed rate of 7+ days late in class {r['risk_class']} (training set): {rates[r['risk_class']]:.1%}")

    st.markdown("**How the score is built**")
    rows = [{"variable": "base points", "value": "", "class": "", "points": sc.spec["base_points"]}]
    for f in sc.variables:
        v = loan[sc.spec["variables"][f].get("input", f)]
        shown = "missing" if v is None else v if isinstance(v, str) else SHOWN_AS.get(f, "{:,.0f}").format(v)
        rows.append({"variable": LABELS[f], "value": shown, "class": r["bins"][f], "points": r["points"][f]})
    rows.append({"variable": "total", "value": "", "class": "", "points": r["score"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with st.expander("The full scorecard"):
    for f in sc.variables:
        st.markdown(f"**{LABELS[f]}**")
        t = pd.DataFrame(sc.spec["variables"][f]["classes"])[["bin", "n", "bad_rate", "woe", "points"]]
        st.dataframe(t.style.format({"bad_rate": "{:.1%}", "woe": "{:+.2f}"}), hide_index=True, width="stretch")
        if f == "branch_group":
            g = sc.spec["variables"][f]["groups"]
            st.caption(" · ".join(f"{lvl}: {', '.join(sorted(b for b in g if g[b] == lvl))}" for lvl in ("low", "medium", "high"))
                       + " · a new branch scores 0 points")
    cuts = [int(c) for c in sc.spec["risk_classes"]["cuts"]]   # cuts sit halfway between whole scores
    st.markdown(f"Base points: {sc.spec['base_points']}. Classes: E up to {cuts[0]}, D up to {cuts[1]}, "
                f"C up to {cuts[2]}, B up to {cuts[3]}, A above. 600 points = 10 goods per bad, +20 points double the odds.")
