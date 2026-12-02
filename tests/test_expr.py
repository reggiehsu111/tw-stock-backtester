"""Tests for the expression language.

The first group is the one that matters. The code editor accepts a string from a
browser, so the only defence against it being remote code execution is that the
string is *parsed* rather than evaluated, and that the parser can express
nothing but numbers, whitelisted names, and five arithmetic symbols.
"""

import numpy as np
import pandas as pd
import pytest

from twbt import expr, ops, pipeline as pl

IDX = pd.bdate_range("2023-01-02", periods=400)
COLS = [f"{i:04d}" for i in range(1101, 1161)]


@pytest.fixture
def sources():
    rng = np.random.default_rng(0)
    px = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(IDX), len(COLS))), axis=0)),
        index=IDX, columns=COLS)
    # built through the real source builder, so these tests see exactly the
    # names the page offers -- including the legacy aliases it still accepts
    return pl.build_sources(
        px=px, vol=px * 1000, amount=pd.DataFrame(1e7, index=IDX, columns=COLS),
        high=px * 1.01, low=px * 0.99, open_=px.shift(1))


# --------------------------------------------------------------------------- #
# nothing to escape to
# --------------------------------------------------------------------------- #

HOSTILE = [
    "__import__('os').system('id')",
    "().__class__.__bases__[0].__subclasses__()",
    "eval('1+1')",
    "open('/etc/passwd').read()",
    "px.__class__",
    "px.values",
    "px[0]",
    "lambda: 1",
    "exec('x=1')",
    "globals()",
    "Rank.__globals__",
    "px;import os",
]


@pytest.mark.parametrize("src", HOSTILE)
def test_hostile_input_cannot_parse_or_evaluate(sources, src):
    """There is no attribute access, no indexing and no name outside the registry.

    These are rejected by the grammar itself rather than by a denylist, which is
    the point -- a denylist of dangerous names is defeated by the next name
    nobody thought of.
    """
    with pytest.raises(expr.ExprError):
        expr.run(src, sources)


def test_the_tokenizer_has_no_token_for_attribute_access(sources):
    for ch in ".[]{}:;=!<>&|^%@'\"\\`~?#$":
        with pytest.raises(expr.ExprError):
            expr.tokenize(f"Rank(px{ch})")


def test_only_registry_operators_are_callable(sources):
    with pytest.raises(expr.ExprError, match="unknown operator"):
        expr.run("print(px)", sources)
    with pytest.raises(expr.ExprError, match="unknown operator"):
        expr.run("Op(px)", sources)


def test_lookahead_is_refused(sources):
    with pytest.raises(expr.ExprError, match="future"):
        expr.run("Lead(1, returns)", sources)


@pytest.mark.parametrize("src,limit", [
    ("Rank(" * 60 + "returns" + ")" * 60, "deeply"),
    # 191 atoms + 190 operators = 381 nodes, but only 1,907 characters, so this
    # trips the node limit rather than the length limit
    ("returns" + " + returns" * 190, "too many"),
    ("Rank(" + "x" * 3000 + ")", "too long"),
])
def test_resource_limits(sources, src, limit):
    with pytest.raises(expr.ExprError, match=limit):
        expr.run(src, sources)


# --------------------------------------------------------------------------- #
# errors a person can act on
# --------------------------------------------------------------------------- #

def test_a_misspelled_operator_suggests_the_right_one(sources):
    with pytest.raises(expr.ExprError, match="did you mean 'Rank'"):
        expr.run("Rnk(returns)", sources)


def test_an_unknown_source_lists_what_is_available(sources):
    with pytest.raises(expr.ExprError, match="Available:"):
        expr.run("Rank(bananas)", sources)


def test_wrong_arity_reports_the_signature(sources):
    with pytest.raises(expr.ExprError, match=r"Signature: Lag\(n, mx\)"):
        expr.run("Lag(returns)", sources)


def test_errors_carry_a_column(sources):
    try:
        expr.run("Rank(Rnk(returns))", sources)
    except expr.ExprError as e:
        assert e.pos is not None and e.pos > 0
        assert "column" in str(e)
    else:
        pytest.fail("should have raised")


def test_unbalanced_parentheses_say_so(sources):
    with pytest.raises(expr.ExprError, match="expected"):
        expr.run("Rank(returns", sources)


def test_validate_catches_names_without_touching_data():
    """Parsing alone calls Rnk(returns) well-formed; validation is separate."""
    node = expr.parse("Rnk(returns)")          # parses fine
    with pytest.raises(expr.ExprError, match="unknown operator"):
        expr.validate(node, {"returns"})


# --------------------------------------------------------------------------- #
# what it computes
# --------------------------------------------------------------------------- #

def test_integer_literals_stay_integers(sources):
    """5.0 reaches pandas rolling() as a float and is rejected; 5 must stay 5."""
    assert isinstance(expr.parse("Lag(5, returns)").args[0].value, int)
    assert isinstance(expr.parse("Pow(returns, 2.5)").args[1].value, float)
    expr.run("InstSum(5, returns)", sources)   # must not raise


def test_a_chain_matches_calling_the_operators_directly(sources):
    got = expr.run("GrossScale(LongShortBalance(Rank(Neg(InstSum(5, Returns(px))))))",
                   sources)
    want = ops.GrossScale(ops.LongShortBalance(
        ops.Rank(ops.Neg(ops.InstSum(5, ops.Returns(sources["px"]))))))
    pd.testing.assert_frame_equal(got, want)


def test_arithmetic_on_matrices(sources):
    got = expr.run("Returns(px) / InstStdev(20, Returns(px))", sources)
    r = sources["px"].pct_change()
    want = r / ops.InstStdev(20, r).replace(0, np.nan)
    pd.testing.assert_frame_equal(got, want)


def test_division_by_zero_becomes_nan_not_inf(sources):
    zeros = pd.DataFrame(0.0, index=IDX, columns=COLS)
    out = expr.evaluate(expr.parse("returns / z"), {**sources, "z": zeros})
    assert not np.isinf(out.to_numpy()).any()


def test_two_plain_numbers_are_refused(sources):
    with pytest.raises(expr.ExprError, match="plain numbers"):
        expr.run("1 + 2", sources)


def test_an_expression_must_produce_a_matrix(sources):
    with pytest.raises(expr.ExprError):
        expr.run("5", sources)


def test_precedence_and_parentheses(sources):
    a = expr.to_source(expr.parse("1 + 2 * 3"))
    b = expr.to_source(expr.parse("(1 + 2) * 3"))
    assert a == "(1 + (2 * 3))"
    assert b == "((1 + 2) * 3)"


def test_two_matrix_operators_work_in_the_editor(sources):
    """Div, Neutralize and friends have no block form but must be typable."""
    for src in ("Div(returns, turnover)",
                "Neutralize(Rank(returns), Rank(turnover))",
                "Mask(Rank(returns), InstMean(20, turnover))"):
        out = expr.run(src, sources)
        assert isinstance(out, pd.DataFrame)


# --------------------------------------------------------------------------- #
# round-tripping with the block canvas
# --------------------------------------------------------------------------- #

def test_a_chain_round_trips_through_blocks():
    src = "GrossScale(LongShortBalance(Rank(Neg(InstSum(5, Returns(px))))))"
    chain = expr.to_chain(expr.parse(src))
    assert chain is not None
    assert chain.source == "px"
    assert [s["op"] for s in chain.steps] == [
        "Returns", "InstSum", "Neg", "Rank", "LongShortBalance", "GrossScale"]
    assert chain.steps[1]["params"] == {"n": 5}
    assert expr.from_chain(chain) == src


def test_a_tree_has_no_block_form():
    """Returning None beats approximating: a canvas that dropped one side of a
    ratio would be lying about what runs."""
    for src in ("Rank(Div(Returns(px), InstStdev(20, Returns(px))))",
                "Rank(Returns(px) / InstStdev(20, Returns(px)))",
                "Rank(-returns * 2)"):
        assert expr.to_chain(expr.parse(src)) is None


def test_matrix_first_operators_round_trip_in_the_right_order():
    """GrossScale(mx, gmv) vs Lag(n, mx): the renderer must know the difference."""
    chain = expr.to_chain(expr.parse("GrossScale(Rank(returns))"))
    assert expr.from_chain(chain) == "GrossScale(Rank(returns))"
    chain2 = expr.to_chain(expr.parse("TopN(25, Rank(returns))"))
    assert expr.from_chain(chain2) == "TopN(25, Rank(returns))"


def test_an_operator_given_only_numbers_says_what_to_write(sources):
    """The muscle-memory case: a framework where data is implicit.

    `Returns(-21)` is valid in a vocabulary with an active dataset. Here data is
    explicit, and the raw failure was "'int' object has no attribute
    'pct_change'", which tells a reader nothing.
    """
    with pytest.raises(expr.ExprError, match="needs a matrix"):
        expr.run("Returns(-21)", sources)
    with pytest.raises(expr.ExprError, match=r"Returns\(c"):
        expr.run("Returns(-21)", sources)


def test_returns_horizon_works_through_the_expression_editor(sources):
    got = expr.run("Returns(px, -21)", sources)
    want = sources["px"] / sources["px"].shift(21) - 1.0
    pd.testing.assert_frame_equal(got, want)


def test_field_codes_resolve(sources):
    """`c` is the close, and the other OHLCV codes resolve to their own field.

    The user-facing vocabulary is the field name, not an alias. `Returns(c)`
    says which price it is a return of; the `px` it replaced said nothing, and
    left a reader unsure whether it was even a matrix.
    """
    for code in ("c", "o", "h", "l", "v"):
        if code in sources:
            out = expr.evaluate(expr.parse(f"Rank({code})"), sources)
            assert out.shape == sources[code].shape


def test_c_is_the_close(sources):
    assert sources["c"] is sources["close"]


def test_legacy_names_still_resolve(sources):
    """px/close/volume keep working, so nothing already written breaks."""
    a = expr.evaluate(expr.parse("Returns(px, -5)"), sources)
    b = expr.evaluate(expr.parse("Returns(c, -5)"), sources)
    pd.testing.assert_frame_equal(a, b)


def test_aliases_are_not_advertised(sources):
    """An unknown name lists field codes, and does not re-offer `px`.

    Accepting a legacy spelling and teaching it are different things.
    """
    with pytest.raises(expr.ExprError) as e:
        expr.evaluate(expr.parse("Rank(bananas)"), sources)
    msg = str(e.value)
    assert "c," in msg and "px" not in msg and "close" not in msg


def test_adj_c_explains_why_it_is_absent(sources):
    """Asking for an adjusted close gets the reason, not 'did you mean c?'.

    The data genuinely has no dividend series. A typo suggestion would imply
    the field exists under another name, and aliasing it to the unadjusted
    close would be a quiet lie about what the numbers are.
    """
    for name in ("adj_c", "adj_close"):
        with pytest.raises(expr.ExprError) as e:
            expr.evaluate(expr.parse(f"Returns({name}, -21)"), sources)
        msg = str(e.value)
        assert "not available" in msg
        assert "dividend" in msg
        assert "did you mean" not in msg


def test_a_negative_window_still_linearises_to_blocks():
    """`-21` must be a literal, not Neg(Num(21)).

    to_chain counts every non-Num argument as a matrix input, so a wrapped
    minus made `RawReturns(c, -21)` look like two matrices. The chain came
    back None, the block canvas rendered empty, and the page ran the bare
    source while the code tab held a perfectly valid expression.
    """
    ch = expr.to_chain(expr.parse("RawReturns(c, -21)"))
    assert ch is not None
    assert ch.source == "c"
    assert ch.steps == [{"op": "RawReturns", "params": {"i": -21}}]


def test_folding_the_minus_does_not_touch_anything_else():
    assert isinstance(expr.parse("-c"), expr.Neg)          # matrix negation
    assert isinstance(expr.parse("5 - 3"), expr.BinOp)     # subtraction
    assert expr.parse("-21").value == -21


def test_the_default_example_is_drawable_on_the_canvas():
    """The landing example must round-trip to blocks, or the page opens empty."""
    from twbt.web.builder import EXAMPLE
    ch = expr.to_chain(expr.parse(EXAMPLE["expression"]))
    assert ch is not None, f"{EXAMPLE['name']} does not linearise"
