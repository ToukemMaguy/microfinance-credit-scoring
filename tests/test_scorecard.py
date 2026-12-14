"""Unit tests for src/scorecard.py."""
import math

import numpy as np
import pandas as pd
import pytest

from scorecard import (
    class_cuts,
    gini,
    gini_ci,
    iv_strength,
    ks,
    make_bins,
    psi,
    scaling,
    to_bins,
    wilson,
    woe_table,
)


# --------------------------------------------------------------------------- binning
def test_make_bins_with_given_edges_is_open_and_sorted():
    assert make_bins(pd.Series([1, 2, 3]), edges=[7, 0]) == [-np.inf, 0, 7, np.inf]


def test_make_bins_quantiles_drop_duplicates():
    x = pd.Series([0] * 80 + list(range(1, 21)))
    bins = make_bins(x, n_bins=5)
    assert bins[0] == -np.inf and bins[-1] == np.inf
    assert bins == sorted(set(bins))  # strictly increasing, no duplicate edges


def test_make_bins_ignores_missing_values():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    assert all(np.isfinite(b) for b in make_bins(x, n_bins=2)[1:-1])


def test_to_bins_is_right_closed_and_flags_missing():
    bins = [-np.inf, 0, 6, np.inf]
    labels = to_bins(pd.Series([0, 1, 6, 7, np.nan]), bins)
    assert list(labels) == ["(-inf, 0.0]", "(0.0, 6.0]", "(0.0, 6.0]", "(6.0, inf]", "Missing"]


# --------------------------------------------------------------------------- WOE and IV
def test_woe_table_counts_and_signs():
    bins = pd.Series(["a"] * 100 + ["b"] * 100)
    y = pd.Series([1] * 5 + [0] * 95 + [1] * 30 + [0] * 70)
    t = woe_table(bins, y)
    assert t.loc["a", "n"] == 100 and t.loc["a", "bad"] == 5 and t.loc["a", "good"] == 95
    assert t.loc["b", "bad_rate"] == pytest.approx(0.30)
    assert t.loc["a", "woe"] > 0 > t.loc["b", "woe"]  # good bin positive, bad bin negative
    assert (t["iv"] >= 0).all()


def test_woe_table_handles_empty_cells():
    t = woe_table(pd.Series(["a", "a", "b", "b"]), pd.Series([0, 0, 1, 1]))
    assert np.isfinite(t["woe"]).all()


def test_woe_table_no_signal_gives_zero_iv():
    bins = pd.Series(["a", "b"] * 50)
    y = pd.Series([0, 0, 1, 1] * 25)
    assert woe_table(bins, y)["iv"].sum() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "iv, label",
    [(0.0, "useless"), (0.02, "weak"), (0.1, "medium"), (0.3, "strong"), (0.5, "suspicious")],
)
def test_iv_strength_thresholds(iv, label):
    assert iv_strength(iv) == label


# --------------------------------------------------------------------------- validation metrics
def test_gini_perfect_random_and_inverted():
    y = [0, 0, 1, 1]
    assert gini(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert gini(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(-1.0)
    assert gini(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)


def test_gini_ci_contains_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = y * 0.3 + rng.random(500)
    lo, hi = gini_ci(y, p, n_boot=200)
    assert lo < gini(y, p) < hi
    assert gini_ci(y, p, n_boot=200) == (lo, hi)


def test_ks_perfect_and_no_separation():
    assert ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert ks([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)


def test_psi_same_distribution_is_near_zero():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    expected = pd.Series(rng.normal(size=5000))
    assert psi(expected, pd.Series(rng.normal(size=5000))) < 0.1
    assert psi(expected, pd.Series(rng.normal(loc=1.0, size=5000))) > 0.25


def test_wilson_interval():
    lo, hi = wilson(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-4) and hi == pytest.approx(0.1744, abs=1e-4)
    lo0, hi0 = wilson(0, 50)
    assert lo0 == pytest.approx(0.0, abs=1e-12) and 0 < hi0 < 0.1
    assert all(math.isnan(v) for v in wilson(0, 0))


# --------------------------------------------------------------------------- scaling
def test_scaling_base_score_and_pdo():
    factor, offset = scaling(600, 10, 20)
    assert offset + factor * np.log(10) == pytest.approx(600)
    assert offset + factor * np.log(20) == pytest.approx(620)  # doubling the odds adds 20 points


# --------------------------------------------------------------------------- risk classes
def _synthetic_scores(seed=0, n=5000):
    rng = np.random.default_rng(seed)
    score = rng.integers(550, 700, n)
    pd_ = 1 / (1 + np.exp((score - 560) / 20))          # higher score, lower risk
    return score, (rng.random(n) < pd_).astype(int)


def test_class_cuts_rising_default_rates_and_minimum_size():
    score, y = _synthetic_scores()
    cuts = class_cuts(score, y, n_classes=5, min_share=0.08)
    assert len(cuts) == 4 and cuts == sorted(cuts)
    assert all(c % 1 == 0.5 for c in cuts)                 # halfway between whole scores: no tie on a cut
    cls = pd.cut(score, [-np.inf, *cuts, np.inf], labels=["E", "D", "C", "B", "A"])
    t = pd.Series(y).groupby(cls, observed=False).agg(["size", "mean"])
    assert (t["size"] >= 0.08 * len(score)).all()
    rates = t.loc[["A", "B", "C", "D", "E"], "mean"].values
    assert np.all(np.diff(rates) > 0)


def test_class_cuts_fails_without_a_valid_split():
    score = np.arange(100)
    with pytest.raises(ValueError):
        class_cuts(score, np.zeros(100), n_classes=5)
