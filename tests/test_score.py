import math

import pytest

from score import Scorecard, bin_label, score

SC = Scorecard.load()
CLEAN = {"share_late7_prev": 0.0, "last_late": 0, "days_since_prev_maturity": 1, "mean_gap_prev": 1,
         "amount": 200_000, "branch": "BR04"}
RISKY = {"share_late7_prev": 0.5, "last_late": 20, "days_since_prev_maturity": 30, "mean_gap_prev": 30,
         "amount": 50_000, "branch": "BR01"}
FIRST_LOAN = {"share_late7_prev": None, "last_late": None, "days_since_prev_maturity": None, "mean_gap_prev": None,
              "amount": 200_000, "branch": "BR04"}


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
    r = score(FIRST_LOAN)
    assert r["bins"]["share_late7_prev"] == r["bins"]["days_since_prev_maturity"] == "Missing"


def test_branch_is_read_through_its_group():
    groups = SC.spec["variables"]["branch_group"]["groups"]
    low = next(b for b, g in groups.items() if g == "low")
    high = next(b for b, g in groups.items() if g == "high")
    r_low, r_high = score({**CLEAN, "branch": low}), score({**CLEAN, "branch": high})
    assert r_low["bins"]["branch_group"] == "low" and r_high["bins"]["branch_group"] == "high"
    assert r_low["points"]["branch_group"] > r_high["points"]["branch_group"]


def test_unknown_branch_falls_in_missing_class():
    for branch in ("BR99", None):
        r = score({**CLEAN, "branch": branch})
        assert r["bins"]["branch_group"] == "Missing"
        assert r["points"]["branch_group"] == 0


def test_all_five_risk_classes_are_reachable():
    cuts = SC.spec["risk_classes"]["cuts"]
    assert cuts == sorted(cuts)
    assert [SC.risk_class(c) for c in cuts] == ["E", "D", "C", "B"] and SC.risk_class(cuts[-1] + 1) == "A"
    rates = SC.spec["risk_classes"]["default_rate_train"]
    assert [rates[k] for k in "ABCDE"] == sorted(rates[k] for k in "ABCDE")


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
