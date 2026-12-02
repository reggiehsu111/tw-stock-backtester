"""Tests for the pipeline the web builder posts.

Two groups. The first is validation: a pipeline arriving from a browser is
untrusted input, and the only functions it may reach are the ones in the
operator registry, with arguments coerced to declared types. The second is that
the thing it builds is the thing the expression string claims it built.
"""

import numpy as np
import pandas as pd
import pytest

from twbt import ops, pipeline as pl, xcosts

IDX = pd.bdate_range("2023-01-02", periods=400)
COLS = [f"{i:04d}" for i in range(1101, 1181)]


def _px(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, (len(IDX), len(COLS))), axis=0)),
        index=IDX, columns=COLS)


@pytest.fixture
def env():
    px = _px()
    amount = pd.DataFrame(1e7, index=IDX, columns=COLS)
    sources = pl.build_sources(px=px, amount=amount,
                               high=px * 1.01, low=px * 0.99)
    return px, sources


# --------------------------------------------------------------------------- #
# untrusted input
# --------------------------------------------------------------------------- #

def test_only_registered_operators_can_be_reached():
    """The point of the registry: a posted name is looked up, never evaluated."""
    for payload in (
        {"steps": [{"op": "__import__"}]},
        {"steps": [{"op": "eval"}]},
        {"steps": [{"op": "os.system"}]},
        {"steps": [{"op": "Rank.__class__"}]},
    ):
        with pytest.raises(pl.PipelineError, match="unknown operator"):
            pl.Pipeline.from_json(payload)


def test_lookahead_operators_are_rejected_at_parse_time():
    with pytest.raises(pl.PipelineError, match="future"):
        pl.Pipeline.from_json({"steps": [{"op": "Lead", "params": {"n": 1}}]})


def test_unknown_source_is_rejected():
    with pytest.raises(pl.PipelineError, match="unknown source"):
        pl.Pipeline.from_json({"source": "/etc/passwd", "steps": []})


def test_malformed_payloads_are_rejected_with_a_usable_message():
    for payload, match in (
        ({"steps": "Rank"}, "must be a list"),
        ({"steps": ["Rank"]}, "must be an object"),
        ({"steps": [{"params": {}}]}, "must be an object"),
        ({"steps": [{"op": "Lag", "params": 5}]}, "params must be an object"),
    ):
        with pytest.raises(pl.PipelineError, match=match):
            pl.Pipeline.from_json(payload)


def test_pipeline_length_is_bounded():
    long = {"steps": [{"op": "Abs"}] * (pl.MAX_STEPS + 1)}
    with pytest.raises(pl.PipelineError, match="too many steps"):
        pl.Pipeline.from_json(long)


def test_bad_parameter_types_fail_cleanly_not_with_a_traceback(env):
    px, sources = env
    pipe = pl.Pipeline.from_json(
        {"source": "returns", "steps": [{"op": "Lag", "params": {"n": "banana"}}]})
    with pytest.raises(pl.PipelineError, match="step 1"):
        pl.run_pipeline(pipe, sources, px)


# --------------------------------------------------------------------------- #
# what it builds
# --------------------------------------------------------------------------- #

def test_expression_matches_what_is_actually_computed(env):
    px, sources = env
    pipe = pl.Pipeline.from_json({
        "source": "returns",
        "steps": [{"op": "InstRank", "params": {"n": 20}},
                  {"op": "Demean"}, {"op": "LongShortBalance"}]})
    assert pipe.expression() == \
        "LongShortBalance(Demean(InstRank(20, Returns(c))))"

    sig, _ = pl.run_pipeline(pipe, sources, px)
    manual = ops.LongShortBalance(ops.Demean(ops.InstRank(20, sources["returns"])))
    pd.testing.assert_frame_equal(sig, manual.replace([np.inf, -np.inf], np.nan),
                                  check_dtype=False)


def test_steps_apply_in_order(env):
    px, sources = env
    a = pl.Pipeline.from_json({"source": "returns",
                               "steps": [{"op": "Rank"}, {"op": "Neg"}]})
    b = pl.Pipeline.from_json({"source": "returns",
                               "steps": [{"op": "Neg"}, {"op": "Rank"}]})
    sa, _ = pl.run_pipeline(a, sources, px)
    sb, _ = pl.run_pipeline(b, sources, px)
    assert not sa.equals(sb)


def test_universe_mask_is_applied_before_normalisation(env):
    """A name outside the universe must contribute nothing, not be dropped late."""
    px, sources = env
    univ = pd.DataFrame(True, index=IDX, columns=COLS)
    univ.iloc[:, :40] = False
    pipe = pl.Pipeline.from_json({
        "source": "returns",
        "steps": [{"op": "Rank"}, {"op": "LongShortBalance"}, {"op": "GrossScale"}]})
    sig, res = pl.run_pipeline(pipe, sources, px, universe=univ)
    assert sig.iloc[:, :40].notna().sum().sum() == 0
    assert res.weights.iloc[:, :40].abs().sum().sum() == 0
    # and the remaining book is still fully scaled
    g = res.weights.abs().sum(axis=1)
    assert g.max() <= 1.0 + 1e-9


def test_an_all_nan_result_is_an_error_with_an_explanation(env):
    px, sources = env
    pipe = pl.Pipeline.from_json({
        "source": "returns",
        "steps": [{"op": "InstMean", "params": {"n": 100000}}]})
    with pytest.raises(pl.PipelineError, match="no usable values"):
        pl.run_pipeline(pipe, sources, px)


def _keys(notes):
    return [n[0] if isinstance(n, tuple) else n for n in notes]


def test_empty_pipeline_runs_but_warns(env):
    px, sources = env
    pipe = pl.Pipeline.from_json({"source": "returns", "steps": []})
    _, res = pl.run_pipeline(pipe, sources, px)
    assert "empty" in _keys(res.notes)


def test_missing_portfolio_step_warns(env):
    px, sources = env
    pipe = pl.Pipeline.from_json({"source": "returns", "steps": [{"op": "Rank"}]})
    assert "no_portfolio" in _keys(pipe.warnings())


def test_warnings_reach_the_result(env):
    px, sources = env
    pipe = pl.Pipeline.from_json({
        "source": "returns",
        "steps": [{"op": "GrossScale"}, {"op": "GrossScale"}]})
    _, res = pl.run_pipeline(pipe, sources, px)
    assert "double_gross" in _keys(res.notes)


def test_warnings_render_in_both_languages(env):
    """A warning stored as a key must come out as a sentence in either language."""
    px, sources = env
    pipe = pl.Pipeline.from_json({
        "source": "returns",
        "steps": [{"op": "GrossScale"}, {"op": "GrossScale"}]})
    _, res = pl.run_pipeline(pipe, sources, px)
    en, zh = res.verdict("en"), res.verdict("zh")
    assert any("GrossScale more than once" in v for v in en)
    assert any("重複使用 GrossScale" in v for v in zh)
    assert len(en) == len(zh)
    # no key should leak through unrendered
    assert not any(v in ("double_gross", "no_portfolio", "empty") for v in en + zh)


# --------------------------------------------------------------------------- #
# sources and presets
# --------------------------------------------------------------------------- #

def test_build_sources_derives_amihud(env):
    px, sources = env
    assert "amihud" in sources
    a = sources["amihud"].dropna(how="all")
    assert len(a) > 100 and (a.stack() >= 0).all()


def test_requesting_a_source_the_panel_lacks_fails_clearly(env):
    px, _ = env
    bare = {"close": px, "returns": px.pct_change()}
    pipe = pl.Pipeline.from_json({"source": "amihud", "steps": [{"op": "Rank"}]})
    with pytest.raises(pl.PipelineError, match="not available"):
        pl.run_pipeline(pipe, bare, px)


@pytest.mark.parametrize("name", sorted(pl.PRESETS))
def test_every_preset_parses_and_runs(env, name):
    px, sources = env
    preset = pl.PRESETS[name]
    pipe = pl.Pipeline.from_json(preset)
    sig, res = pl.run_pipeline(pipe, sources, px, cost=xcosts.TWEquityCost())
    assert sig.notna().sum().sum() > 0
    assert np.isfinite(res.net.sum())
    assert preset["note"], f"{name} should explain itself in the UI"


@pytest.mark.parametrize("name", sorted(pl.PRESETS))
def test_every_preset_ends_with_a_portfolio_step(env, name):
    pipe = pl.Pipeline.from_json(pl.PRESETS[name])
    portfolio = {n for n, o in ops.ALL_OPS.items() if o.group == "portfolio"}
    assert pipe.steps[-1].op in portfolio, f"{name} does not produce weights"


def test_grossscale_only_where_it_does_something():
    """Four presets dropped GrossScale; the fifth keeps it, and must.

    GrossScale after LongShortBalance is a no-op -- LongShortBalance already
    leaves |weights| summing to 1.0. It survives in `concentrated reversal`
    because TopN sits in between: TopN keeps 25 names and discards the rest
    without rescaling what it keeps, leaving the book at roughly a quarter of
    intended size. Removing it there would quietly compare a 23% book against
    four 100% ones.
    """
    for name, preset in pl.PRESETS.items():
        ops_ = [s["op"] for s in preset["steps"]]
        if "GrossScale" not in ops_:
            continue
        i = ops_.index("GrossScale")
        assert ops_[i - 1] != "LongShortBalance", (
            f"{name}: GrossScale directly after LongShortBalance is a no-op")


def test_a_redundant_grossscale_is_reported():
    pipe = pl.Pipeline.from_json({"source": "returns", "steps": [
        {"op": "Rank"}, {"op": "Demean"},
        {"op": "LongShortBalance"}, {"op": "GrossScale"}]})
    assert ("gross_after_lsb", {}) in pipe.warnings()


def test_grossscale_after_topn_is_not_reported():
    """The same two operators, one step apart, and now it is load-bearing."""
    pipe = pl.Pipeline.from_json({"source": "returns", "steps": [
        {"op": "Rank"}, {"op": "Demean"}, {"op": "LongShortBalance"},
        {"op": "TopN", "params": {"n": 25}}, {"op": "GrossScale"}]})
    assert not any(k == "gross_after_lsb" for k, _ in pipe.warnings())


def test_matrix_first_operators_print_in_the_order_they_run():
    """`expression()` used to print every operator args-first.

    A dropped Returns block therefore rendered as `Returns(-1, c)` while the
    same pipeline ran `Returns(c, -1)`. The shown expression is advertised as
    something you can paste into a script, so a reversed one is worse than no
    expression at all.
    """
    for op in ("Returns", "RawReturns"):
        e = pl.Pipeline.from_json(
            {"source": "c", "steps": [{"op": op, "params": {"i": -21}}]}).expression()
        assert e == f"{op}(c, -21)", e
