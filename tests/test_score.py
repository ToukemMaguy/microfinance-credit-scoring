import math

import pytest

from score import Scorecard, bin_label, score

SC = Scorecard.load()
CLEAN = {"share_late7_prev": 0.0, "days_since_prev_maturity": 1, "amount": 200_000}
RISKY = {"share_late7_prev": 0.5, "days_since_prev_maturity": 30, "amount": 50_000}


def test_bin_labels_match_pandas():
    pd = pytest.importorskip("pandas")
    edges = [0.0, 0.3]
    for v in (-1, 0, 0.2, 0.3, 0.31, 5):
        expected = str(pd.cut(pd.Series([float(v)]), [-math.inf, *edges, math.inf]).astype(str)[0])
        assert bin_label(v, edges) == expected
    assert bin_label(None, edges) == "Missing"
    assert bin_label(float("nan"), edges) == "Missing"


def test_score_is_base_plus_points():
    r = score(CLEAN)
    assert r["score"] == SC.spec["base_points"] + sum(r["points"].values())
    assert r["bins"]["share_late7_prev"] == "(-inf, 0.0]"


def test_clean_history_beats_late_history():
    good, bad = score(CLEAN), score(RISKY)
    assert good["score"] > bad["score"] and good["pd"] < bad["pd"]
    assert bad["risk_class"] == "E"


def test_first_loan_uses_missing_class():
    r = score({"share_late7_prev": None, "days_since_prev_maturity": None, "amount": 200_000})
    assert r["bins"]["share_late7_prev"] == r["bins"]["days_since_prev_maturity"] == "Missing"


def test_score_and_pd_agree_up_to_rounding():
    # score = offset + factor * log(goods / bads), with each variable's points rounded to the unit
    f, o = SC.spec["scaling"]["factor"], SC.spec["scaling"]["offset"]
    for loan in (CLEAN, RISKY):
        r = score(loan)
        implied = o + f * math.log((1 - r["pd"]) / r["pd"])
        assert abs(r["score"] - implied) <= 0.5 * (len(SC.variables) + 1)


def test_risk_class_cuts_are_right_closed():
    cuts = SC.spec["risk_classes"]["cuts"]
    assert SC.risk_class(cuts[0]) == "E"
    assert SC.risk_class(cuts[0] + 1) == "D"
    assert SC.risk_class(cuts[-1] + 1) == "A"


def test_missing_variable_raises():
    with pytest.raises(KeyError):
        score({"amount": 100_000})
