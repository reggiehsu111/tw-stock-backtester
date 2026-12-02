"""Tests for the matrix operators.

The parametrised look-ahead test is the important one: it runs over every
operator in the registry, so adding an operator without thinking about the
future-blindness rule fails the suite automatically rather than silently
widening the hole.
"""

import numpy as np
import pandas as pd
import pytest

from twbt import ops, panel as pm

IDX = pd.bdate_range("2023-01-02", periods=400)
COLS = [f"{i:04d}" for i in range(1101, 1161)]


def _mx(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 1, (len(IDX), len(COLS))),
                        index=IDX, columns=COLS)


def _px(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(IDX), len(COLS))), axis=0)),
        index=IDX, columns=COLS)


# --------------------------------------------------------------------------- #
# the rule: no operator may see the future
# --------------------------------------------------------------------------- #

# Split by how many matrices an operator consumes: apply_op passes one, so the
# two-matrix operators need their own test rather than an exemption.
SIGNAL_OPS = [n for n, o in ops.ALL_OPS.items()
              if not o.lookahead and o.matrix_args == 1]
PAIR_OPS = [n for n, o in ops.ALL_OPS.items()
            if not o.lookahead and o.matrix_args == 2]


@pytest.mark.parametrize("name", sorted(SIGNAL_OPS))
def test_no_operator_sees_the_future(name):
    """Corrupt the back half of the matrix; the front half must not move.

    Parametrised over the whole registry on purpose. A new operator is covered
    the moment it is registered, which is the only way this stays true.
    """
    mx = _mx()
    cut = len(mx) // 2

    clean = ops.apply_op(name, mx)

    poisoned = mx.copy()
    rng = np.random.default_rng(99)
    poisoned.iloc[cut:] = rng.normal(5e6, 1e6, (len(mx) - cut, len(mx.columns)))
    dirty = ops.apply_op(name, poisoned)

    a, b = clean.iloc[:cut], dirty.iloc[:cut]
    assert a.isna().equals(b.isna()), f"{name}: NaN pattern changed in the past"
    np.testing.assert_allclose(
        a.fillna(0).to_numpy(), b.fillna(0).to_numpy(), rtol=0, atol=0,
        err_msg=f"{name} leaked the future into the past")


@pytest.mark.parametrize("name", sorted(PAIR_OPS))
def test_two_matrix_operators_do_not_see_the_future_either(name):
    """Same adversarial test, with the second matrix held constant."""
    op = ops.ALL_OPS[name]
    a, b = _mx(seed=1), _mx(seed=2).abs() + 1.0
    args = [p[1](p[2]) for p in op.params]

    def call(x):
        return op.fn(*args, x, b) if op.params else op.fn(x, b)

    cut = len(a) // 2
    clean = call(a)
    poisoned = a.copy()
    poisoned.iloc[cut:] = np.random.default_rng(9).normal(5e6, 1e6,
                                                          (len(a) - cut, a.shape[1]))
    dirty = call(poisoned)
    np.testing.assert_allclose(
        clean.iloc[:cut].fillna(0).to_numpy(),
        dirty.iloc[:cut].fillna(0).to_numpy(), rtol=0, atol=0,
        err_msg=f"{name} leaked the future into the past")


def test_the_canvas_only_offers_single_matrix_operators():
    """A linear chain has one input, so a two-matrix operator cannot be a block."""
    canvas = {c["name"] for c in ops.catalogue(max_matrix_args=1)}
    assert canvas.isdisjoint(set(PAIR_OPS))
    assert len(ops.catalogue()) > len(canvas)
    assert "Div" in {c["name"] for c in ops.catalogue()}


def test_lead_is_the_only_lookahead_operator_and_is_refused():
    assert ops.ALL_OPS["Lead"].lookahead
    assert sum(o.lookahead for o in ops.ALL_OPS.values()) == 1
    with pytest.raises(ValueError, match="future"):
        ops.apply_op("Lead", _mx(), {"n": 1})


def test_lead_still_works_when_called_directly_for_building_targets():
    """It is legitimate for a forward return, just not inside a signal."""
    px = _px()
    fwd = ops.Lead(5, ops.Returns(px))
    assert fwd.iloc[0].notna().any()
    assert fwd.iloc[-1].isna().all()


# --------------------------------------------------------------------------- #
# time series
# --------------------------------------------------------------------------- #

def test_window_comes_first_not_the_matrix():
    """Lag(n, mx), matching the research vocabulary rather than pandas."""
    mx = _mx()
    pd.testing.assert_frame_equal(ops.Lag(3, mx), mx.shift(3))


def test_instrank_excludes_the_current_observation():
    mx = _mx()
    mx.iloc[200, 0] = 1e9
    r = ops.InstRank(60, mx)
    assert r.iloc[200, 0] == 1.0
    assert r.dropna(how="all").stack().between(0, 1).all()


def test_instzscore_does_not_let_a_value_set_its_own_scale():
    """A self-inclusive z-score is pulled toward zero exactly when it matters."""
    mx = pd.DataFrame(np.zeros((300, 2)), index=IDX[:300], columns=["a", "b"])
    rng = np.random.default_rng(1)
    mx[:] = rng.normal(0, 1, mx.shape)
    mx.iloc[250, 0] = 50.0
    z = ops.InstZscore(60, mx)
    assert z.iloc[250, 0] > 10, "an extreme value should produce an extreme z"


def test_forwardfill_is_bounded():
    mx = _mx()
    mx.iloc[10:200, 0] = np.nan
    out = ops.ForwardFill(5, mx)
    # limit=5 fills rows 10..14 and stops; row 15 is beyond the limit
    assert out.iloc[14, 0] == pytest.approx(mx.iloc[9, 0])
    assert np.isnan(out.iloc[15, 0]), "fill must stop at the limit"
    assert np.isnan(out.iloc[100, 0]), "fill must not run forever"


# --------------------------------------------------------------------------- #
# cross section
# --------------------------------------------------------------------------- #

def test_demean_makes_each_date_sum_to_zero():
    out = ops.Demean(_mx())
    assert out.sum(axis=1).abs().max() < 1e-9


def test_rank_is_within_date_not_within_name():
    """The classic confusion: Rank is cross-sectional, InstRank is time series."""
    mx = _mx()
    r = ops.Rank(mx)
    # every date's ranks span [0, 1] regardless of that date's level
    assert r.min(axis=1).max() < 0.1
    assert r.max(axis=1).min() == pytest.approx(1.0)
    # shifting one whole date up must not change that date's ranks
    bumped = mx.copy()
    bumped.iloc[5] += 1000
    pd.testing.assert_series_equal(ops.Rank(bumped).iloc[5], r.iloc[5])


def test_winsorize_clips_per_date_and_rejects_bad_quantiles():
    mx = _mx()
    mx.iloc[10, 0] = 1e6
    out = ops.Winsorize(0.05, 0.95, mx)
    assert out.iloc[10, 0] < 1e6
    with pytest.raises(ValueError):
        ops.Winsorize(0.9, 0.1, mx)


def test_neutralize_removes_the_factor():
    rng = np.random.default_rng(3)
    factor = _mx(seed=5)
    sig = 2.0 * factor + pd.DataFrame(
        rng.normal(0, 0.1, factor.shape), index=factor.index, columns=factor.columns)
    resid = ops.Neutralize(sig, factor)
    # residual must be essentially uncorrelated with the factor, per date
    c = [resid.loc[d].corr(factor.loc[d]) for d in resid.index[-50:]]
    assert np.nanmax(np.abs(c)) < 1e-6


# --------------------------------------------------------------------------- #
# portfolio construction
# --------------------------------------------------------------------------- #

def test_longshortbalance_is_dollar_neutral():
    out = ops.LongShortBalance(_mx())
    assert out.sum(axis=1).abs().max() < 1e-9


def test_grossscale_hits_the_target_exposure():
    out = ops.GrossScale(ops.LongShortBalance(_mx()), gmv=2.0)
    g = out.abs().sum(axis=1)
    assert g[g > 0].sub(2.0).abs().max() < 1e-9


def test_grossscale_survives_an_all_zero_date():
    mx = ops.LongShortBalance(_mx())
    mx.iloc[7] = 0.0
    out = ops.GrossScale(mx)
    assert np.isfinite(out.to_numpy()).all()
    assert out.iloc[7].abs().sum() == 0.0


def test_topn_keeps_both_tails():
    mx = _mx()
    out = ops.TopN(5, mx)
    held = out.notna().sum(axis=1)
    assert held.max() <= 10
    assert held.iloc[-1] == 10
    with pytest.raises(ValueError):
        ops.TopN(0, mx)


# --------------------------------------------------------------------------- #
# registry and composition
# --------------------------------------------------------------------------- #

def test_catalogue_is_grouped_and_complete():
    cat = ops.catalogue()
    assert len(cat) == len(ops.ALL_OPS)
    assert {c["group"] for c in cat} == {"time series", "cross section",
                                         "elementwise", "portfolio"}
    for c in cat:
        assert c["doc"], f"{c['name']} has no description for the palette"


def test_apply_op_validates_parameters():
    with pytest.raises(KeyError):
        ops.apply_op("NotAnOp", _mx())
    with pytest.raises(ValueError, match="must be int"):
        ops.apply_op("Lag", _mx(), {"n": "banana"})


def test_apply_op_handles_both_argument_orders():
    """Some operators take the matrix first; the registry must know which."""
    mx = ops.LongShortBalance(_mx())
    assert ops.apply_op("Lag", mx, {"n": 2}).equals(ops.Lag(2, mx))
    assert ops.apply_op("GrossScale", mx).equals(ops.GrossScale(mx))
    assert ops.apply_op("TopN", mx, {"n": 3}).equals(ops.TopN(3, mx))


def test_a_full_pipeline_composes_to_a_neutral_scaled_book():
    px = _px()
    # Demean before LongShortBalance: the latter does not centre, and Rank is
    # never negative, so without it the book is long-only with net +0.5.
    sig = ops.GrossScale(ops.LongShortBalance(
        ops.Demean(ops.Rank(ops.InstRank(20, ops.Returns(px))))))
    g = sig.abs().sum(axis=1)
    assert g[g > 0].sub(1.0).abs().max() < 1e-9
    assert sig.sum(axis=1).abs().max() < 1e-9


# --------------------------------------------------------------------------- #
# normalisation is a choice, and the choices genuinely differ
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("method", sorted(pm.NORMALISATIONS))
def test_every_normalisation_is_trailing_only(method):
    """The same adversarial test the panel functions get, via normalize()."""
    idx = pd.bdate_range("2023-01-02", periods=500)
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(0, 100, 500), index=idx)
    cut = 250

    clean = pm.normalize(s, method, window=120, min_periods=60)
    poisoned = s.copy()
    poisoned.iloc[cut:] = rng.normal(5e6, 1e6, 500 - cut)
    dirty = pm.normalize(poisoned, method, window=120, min_periods=60)

    np.testing.assert_array_equal(
        clean.iloc[:cut].fillna(0).to_numpy(),
        dirty.iloc[:cut].fillna(0).to_numpy(),
        err_msg=f"normalize({method!r}) leaked the future")


def test_rank_and_zscore_disagree_on_skewed_data():
    """If they agreed, offering the choice would be decoration.

    On a lognormal series with one large outlier they correlate at about 0.13,
    which is the whole argument for making the method a parameter.
    """
    idx = pd.bdate_range("2023-01-02", periods=600)
    s = pd.Series(np.random.default_rng(0).lognormal(0, 1, 600), index=idx)
    s.iloc[300] = 500
    z = pm.normalize(s, "zscore", window=250, min_periods=120)
    r = pm.normalize(s, "rank", window=250, min_periods=120)
    assert abs(z.corr(r)) < 0.5


def test_unknown_normalisation_is_refused():
    with pytest.raises(ValueError, match="unknown normalisation"):
        pm.normalize(pd.Series([1.0, 2.0]), "banana")


def test_logreturns_blanks_non_positive_ratios_rather_than_warning():
    """-inf from a bad tick propagates silently through every later operator."""
    idx = pd.bdate_range("2024-01-02", periods=5)
    px = pd.DataFrame({"a": [100.0, 50.0, 0.0, 25.0, 30.0]}, index=idx)
    out = ops.LogReturns(px)
    assert not np.isinf(out.to_numpy()).any()
    assert np.isnan(out.iloc[2, 0])          # ratio 0  -> blank
    assert np.isnan(out.iloc[3, 0])          # divide by 0 -> blank
    assert out.iloc[1, 0] == pytest.approx(np.log(0.5))


# --------------------------------------------------------------------------- #
# the properties that were verified against the reference implementation
#
# The operator vocabulary here mirrors a research framework I use elsewhere.
# Comparing the two on identical input found three differences, two cosmetic and
# one real; these tests pin the agreed behaviour so it cannot drift back.
# --------------------------------------------------------------------------- #

def test_longshortbalance_sets_the_level_not_just_the_centre():
    """The real difference found by comparison.

    This was once byte-identical to Demean — two registry entries doing the same
    thing, and the name promising something neither delivered. Subtracting the
    mean equalises the two sides but leaves gross varying row to row with the
    dispersion of the signal, so the P&L mixes the view with how big the bet was.
    """
    idx = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(0)
    mx = pd.DataFrame(rng.normal(0, 1, (20, 10)), index=idx,
                      columns=list("abcdefghij"))

    out = ops.LongShortBalance(mx)
    assert out.clip(lower=0).sum(axis=1).sub(0.5).abs().max() < 1e-12
    assert (-out.clip(upper=0)).sum(axis=1).sub(0.5).abs().max() < 1e-12
    assert out.sum(axis=1).abs().max() < 1e-12          # dollar-neutral
    assert out.abs().sum(axis=1).sub(1.0).abs().max() < 1e-12   # unit gross

    # and it is no longer the same function as Demean
    assert not out.equals(ops.Demean(mx))


def test_longshortbalance_on_a_non_negative_input_is_long_only():
    """The footgun this behaviour creates, asserted so the warning stays earned.

    Rank is never negative, so there is nothing to short and the result is a
    long-only book with net +0.5. That is correct for the operator and wrong for
    the pipeline, which is why `pipeline.warnings()` flags the combination.
    """
    idx = pd.bdate_range("2024-01-02", periods=10)
    ranks = pd.DataFrame(np.linspace(0, 1, 50).reshape(10, 5), index=idx,
                         columns=list("abcde"))
    out = ops.LongShortBalance(ranks)
    assert out.sum(axis=1).sub(0.5).abs().max() < 1e-9
    assert (out >= 0).all().all()


def test_trailing_statistics_share_one_min_periods_rule():
    """"Window 20" must mean the same warm-up across the whole operator set."""
    idx = pd.bdate_range("2024-01-02", periods=60)
    s = pd.DataFrame({"a": np.arange(60, dtype=float)}, index=idx)
    first = {name: int(fn(20, s)["a"].first_valid_index() is not None and
                       s.index.get_loc(fn(20, s)["a"].first_valid_index()))
             for name, fn in (("InstMean", ops.InstMean),
                              ("InstStdev", ops.InstStdev),
                              ("InstSum", ops.InstSum))}
    assert len(set(first.values())) == 1, f"warm-up differs: {first}"
    assert first["InstMean"] == 20 // ops.MIN_FRACTION - 1


def test_returns_takes_a_horizon_with_the_trailing_sign_convention():
    """Negative i is trailing, matching the vocabulary this borrows from.

    Returns(px, -21) is the trailing month. The sign matters: positive would be
    a forward return, which is the thing a signal is tested against and never
    an input to one.
    """
    idx = pd.bdate_range("2024-01-02", periods=120)
    px = pd.DataFrame({"a": np.linspace(100, 220, 120)}, index=idx)

    pd.testing.assert_frame_equal(ops.Returns(px), px.pct_change())
    pd.testing.assert_frame_equal(ops.Returns(px, -21), px / px.shift(21) - 1.0)

    with pytest.raises(ValueError, match="FORWARD"):
        ops.Returns(px, 21)
    with pytest.raises(ValueError, match="cannot be 0"):
        ops.Returns(px, 0)
