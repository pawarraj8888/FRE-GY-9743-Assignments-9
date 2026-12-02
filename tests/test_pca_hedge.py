"""Tests for the HW9 PCA hedge: the PCA of daily quote changes, the retained loadings, the quote risks of the
portfolio and of the hedge swaps from the calibrated curve, the PC exposures, the risk reconstruction and the
two least-squares hedges, checked against an independent eigen-decomposition, finite differences and
bump-and-recalibrate moves of the whole book.

    python tests/test_pca_hedge.py          # plain runner
    python -m pytest tests -q               # with pytest installed
"""
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fixedincomelib import (  # noqa: E402
    qfCreateBuildMethod, qfCreateData1D, qfCreateDataCollection, qfCreateDataGeneric, qfCreateModel,
    qfCreateModelBuildMethodCollection, qfCreateProductFromDataConvention, qfCreateValuationParameters,
    qfCreateValuationParametersCollection, qfCreateValueReport,
)

VALUE_DATE = "2026-02-26"
CONVENTION = "USD-SOFR-OIS"
PORTFOLIO = ["1Yx5Y", "1Yx10Y", "5Yx5Y", "5Yx1Y", "5Yx10Y", "10Yx5Y", "10Yx10Y"]
HEDGES = ["1Y", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y", "12Y", "15Y", "20Y"]
NOTIONAL = 1e6
VARIANCE_TARGET = 0.99
BP = 1e-4


# ----------------------------------------------------------------------------------------------- data and PCA
@lru_cache(maxsize=None)
def rates():
    quotes = pd.read_excel(os.path.join(ROOT, "swap_data.xlsx"))
    quotes["Dates"] = pd.to_datetime(quotes["Dates"])
    return quotes.set_index("Dates").sort_index().astype(float) / 100.0


def tenors():
    return rates().columns.tolist()


def tenor_years():
    return np.array([float(t[:-1]) / 12.0 if t.endswith("M") else float(t[:-1]) for t in tenors()])


def changes_bp():
    """One-day changes of the quotes in basis points, every supplied date up to the value date."""
    return rates().loc[:pd.Timestamp(VALUE_DATE)].diff().dropna() * 1e4


@lru_cache(maxsize=None)
def numpy_pca():
    """Eigen-decomposition of the sample covariance (ddof 1) of the daily changes, largest eigenvalue first."""
    x = changes_bp().to_numpy()
    xc = x - x.mean(axis=0)
    cov = xc.T @ xc / (len(x) - 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


@lru_cache(maxsize=None)
def sklearn_pca():
    from sklearn.decomposition import PCA
    return PCA().fit(changes_bp())


def select_k(ratios, target=VARIANCE_TARGET):
    cumulative = np.cumsum(ratios)
    return int(np.argmax(cumulative >= target)) + 1


def loadings():
    """U_k (one retained loading vector per column) and the retained eigenvalues, as the notebook takes them."""
    pca = sklearn_pca()
    k = select_k(pca.explained_variance_ratio_)
    return pca.components_[:k].T.copy(), pca.explained_variance_[:k].copy()


# ------------------------------------------------------------------------------------ curve, pricing and risk
def build(bump=None):
    """The notebook's calibration (cell 6); bump is an optional vector of quote shifts in decimal, one per tenor."""
    quotes = rates().loc[pd.Timestamp(VALUE_DATE)].to_numpy(dtype=float).copy()
    if bump is not None:
        quotes = quotes + np.asarray(bump, dtype=float)
    funding_index, funding_convention, funding_label = "SOFR-1B-FLAT", "SOFR-1B-FLAT-OVER-SOFR-1B-ZERO-SPREAD", "USD-SOFR-FUNDING"
    funding_table = pd.DataFrame([["Overnight Index Swap", CONVENTION, funding_index],
                                  ["Spread Zero Rate", funding_convention, funding_index]],
                                 columns=["DATA TYPE", "DATA CONVENTION", "FUNDING IDENTIFIER"])
    data = qfCreateDataCollection([
        qfCreateData1D("Overnight Index Swap", CONVENTION, pd.DataFrame({"values": quotes}, index=tenors())),
        qfCreateData1D("Spread Zero Rate", funding_convention, pd.DataFrame({"values": [0.0]}, index=["30Y"])),
        qfCreateDataGeneric("Data Generic", funding_label, funding_table),
    ])
    methods = qfCreateModelBuildMethodCollection([
        qfCreateBuildMethod("YIELD_CURVE_COMMON", {"TARGET": "USD", "FUNDING PARAMETERS": funding_label, "SOLVER": "BRENTQ"}),
        qfCreateBuildMethod("YIELD_CURVE_FUNDING", {"TARGET": funding_index, "SPREAD ZERO RATE": funding_convention}),
        qfCreateBuildMethod("YIELD_CURVE_INDEX", {"TARGET": "SOFR-1B", "OVERNIGHT INDEX SWAP": CONVENTION}),
    ])
    curve = qfCreateModel(VALUE_DATE, "YIELD_CURVE", data, methods)
    params = qfCreateValuationParametersCollection([
        qfCreateValuationParameters("FUNDING INDEX PARAMETER", {"FUNDING INDEX": funding_index}),
    ])
    return curve, params


def par_swap(curve, params, axis, notional=NOTIONAL):
    """USD 1m receive-fixed swap struck at its par rate on the given curve, as the notebook builds them."""
    trial = qfCreateProductFromDataConvention(VALUE_DATE, CONVENTION, axis, 0.04, notional=notional, pay_or_rec="receive")
    par = float(qfCreateValueReport(curve, trial, params, "parrateorspread"))
    return qfCreateProductFromDataConvention(VALUE_DATE, CONVENTION, axis, par, notional=notional, pay_or_rec="receive")


def pv(curve, params, product):
    return float(dict(qfCreateValueReport(curve, product, params, "pv"))["USD"])


def risk_report(curve, params, product):
    return qfCreateValueReport(curve, product, params, "firstorderrisk").display()


def quote_risk(curve, params, product):
    """Quote DV01 vector (USD per bp) over the 15 OIS tenors, in tenor order."""
    report = risk_report(curve, params, product)
    ois = report.loc[(report["DATA_TYPE"].str.upper() == "OVERNIGHT INDEX SWAP") & (report["DATA_CONVENTION"] == CONVENTION)]
    return ois.set_index("AXIS1")["VALUES"].astype(float).reindex(tenors()).to_numpy()


@lru_cache(maxsize=None)
def base():
    """Base curve, the par-struck portfolio and hedge swaps, the per-swap risk rows P, the aggregate d and H."""
    curve, params = build()
    portfolio = {axis: par_swap(curve, params, axis) for axis in PORTFOLIO}
    hedges = {axis: par_swap(curve, params, axis) for axis in HEDGES}
    rows = np.array([quote_risk(curve, params, portfolio[axis]) for axis in PORTFOLIO])
    h = np.array([quote_risk(curve, params, hedges[axis]) for axis in HEDGES]).T
    return curve, params, portfolio, hedges, rows, rows.sum(axis=0), h


@lru_cache(maxsize=None)
def hedge():
    """U_k, retained eigenvalues, g, A and the unweighted and weighted minimum-norm hedge weights."""
    u_k, lam = loadings()
    _, _, _, _, _, d, h = base()
    g, a = u_k.T @ d, u_k.T @ h
    w_u = np.linalg.lstsq(a, -g, rcond=None)[0]
    s = np.sqrt(lam)
    w_w = np.linalg.lstsq(s[:, None] * a, -s * g, rcond=None)[0]
    return u_k, lam, g, a, w_u, w_w


def book_pnl(bump, weights):
    """(naked, hedged) P&L of the portfolio plus weights x hedge swaps when the quotes move by bump and the curve is rebuilt."""
    curve, params, portfolio, hedges, *_ = base()
    moved, moved_params = build(bump)
    naked = sum(pv(moved, moved_params, p) - pv(curve, params, p) for p in portfolio.values())
    hedge_pnl = sum(w * (pv(moved, moved_params, hedges[axis]) - pv(curve, params, hedges[axis])) for axis, w in zip(HEDGES, weights))
    return naked, naked + hedge_pnl


def close(a, b, rel=1e-9, abs_tol=0.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.all(np.abs(a - b) <= abs_tol + rel * np.abs(b)), (a, b)


def sign_changes(v):
    s = np.sign(v[np.abs(v) > 1e-12])
    return int(np.sum(s[1:] != s[:-1]))


# --------------------------------------------------------------------------------------------------- the tests
def test_quote_table_and_pca_input():
    r = rates()
    assert r.shape == (130, 15) and r.index.is_monotonic_increasing and r.index.is_unique
    assert not r.isna().any().any() and r.index[-1] == pd.Timestamp(VALUE_DATE)
    assert tenors()[0] == "1Y" and tenors()[-1] == "30Y" and tenor_years()[-1] == 30.0
    x = changes_bp()
    assert x.shape == (129, 15) and x.index[0] == r.index[1]
    close(x.iloc[0].to_numpy(), (r.iloc[1] - r.iloc[0]).to_numpy() * 1e4, rel=1e-12, abs_tol=1e-9)
    assert 1.0 < np.abs(x.to_numpy()).mean() < 20.0, "daily changes should be a few basis points"


def test_sklearn_pca_equals_eigen_decomposition():
    pca, (values, vectors) = sklearn_pca(), numpy_pca()
    close(pca.explained_variance_, values, rel=1e-9, abs_tol=1e-12)
    close(pca.explained_variance_ratio_, values / values.sum(), rel=1e-9)
    assert abs(pca.explained_variance_ratio_.sum() - 1.0) < 1e-12
    for j in range(15):                                  # same axes, the sign is a convention
        assert abs(abs(pca.components_[j] @ vectors[:, j]) - 1.0) < 1e-9, j
    close(pca.transform(changes_bp())[:, 0], np.sign(pca.components_[0] @ vectors[:, 0]) * ((changes_bp() - changes_bp().mean()) @ vectors[:, 0]), rel=1e-9, abs_tol=1e-9)


def test_number_of_retained_components():
    ratios = sklearn_pca().explained_variance_ratio_
    k = select_k(ratios)
    cumulative = np.cumsum(ratios)
    assert k == 3, k
    assert cumulative[k - 1] >= VARIANCE_TARGET > cumulative[k - 2]
    assert select_k([0.5, 0.3, 0.2]) == 3 and select_k([0.995, 0.005]) == 1 and select_k([0.9, 0.08, 0.019, 0.001]) == 3


def test_retained_loadings_are_orthonormal_level_slope_curvature():
    u_k, lam = loadings()
    assert u_k.shape == (15, 3) and lam.shape == (3,) and np.all(np.diff(lam) < 0)
    close(u_k.T @ u_k, np.eye(3), rel=0.0, abs_tol=1e-12)
    assert sign_changes(u_k[:, 0]) == 0, "PC1 should move every tenor the same way"
    assert sign_changes(u_k[:, 1]) == 1, "PC2 should tilt the curve"
    assert sign_changes(u_k[:, 2]) == 2, "PC3 should bend the curve"
    assert np.abs(u_k[:, 0]).min() > 0.15, "a level factor loads on every tenor"


def test_calibration_reprices_every_quote():
    curve, params, *_ = base()
    for tenor, quote in zip(tenors(), rates().loc[pd.Timestamp(VALUE_DATE)]):
        swap = par_swap(curve, params, tenor)
        assert abs(swap.fixed_rate - quote) < 1e-10, (tenor, swap.fixed_rate, quote)
        assert abs(pv(curve, params, swap)) < 1e-6


def test_par_swaps_have_zero_pv():
    curve, params, portfolio, hedges, *_ = base()
    for product in list(portfolio.values()) + list(hedges.values()):
        assert abs(pv(curve, params, product)) < 1e-6
        assert product.notional == NOTIONAL


def test_hedge_risk_matrix_is_diagonal_with_pv01_entries():
    *_, h = base()
    assert h.shape == (15, 13)
    diag = np.diag(h[:13])
    assert np.all(diag < 0) and np.all(np.diff(diag) < 0), "receive-fixed par swaps lose when their own quote rises, more so the longer the swap"
    off = h[:13] - np.diag(diag)
    assert np.abs(off).max() < 1e-6 * np.abs(diag).min(), "a par spot OIS has risk only to its own quote"
    assert np.abs(h[13:]).max() < 1e-9, "no hedge reaches the 25Y or 30Y quote"


def test_hedge_pv01_against_bump_and_recalibrate():
    _, _, _, hedges, _, _, h = base()
    for axis in ("1Y", "5Y", "10Y", "20Y"):
        i = tenors().index(axis)
        bump = np.zeros(15); bump[i] = 0.5 * BP
        up, up_params = build(bump); dn, dn_params = build(-bump)
        fd = pv(up, up_params, hedges[axis]) - pv(dn, dn_params, hedges[axis])
        assert abs(fd - h[i, HEDGES.index(axis)]) < 1e-3 + 1e-5 * abs(h[i, HEDGES.index(axis)]), (axis, fd, h[i, HEDGES.index(axis)])


def test_portfolio_risk_sits_at_the_start_and_end_of_each_forward_swap():
    *_, rows, d, _ = base()
    assert rows.shape == (7, 15)
    close(d, rows.sum(axis=0), rel=1e-12, abs_tol=1e-9)
    for axis, row in zip(PORTFOLIO, rows):
        start, length = (float(s[:-1]) for s in axis.split("x"))
        years = tenor_years()
        last = years[years >= start + length].min()                  # first quote node at or after the swap's end
        assert np.abs(row[years > last]).max() < 1e-9, (axis, "quotes beyond the end cannot move the swap")
        assert np.abs(row[years < start]).max(initial=0.0) < 0.01 * np.abs(row).max(), (axis, "only discounting crumbs before the start")
        assert row[years == start][0] > 0, (axis, "a forward start gains when the quote at its start rises")
        assert row[years == last][0] < 0, (axis, "and loses when the quote at its end rises")
    assert np.abs(d[13:]).max() < 1e-9 and d[tenors().index("15Y")] < -2000 and d[tenors().index("5Y")] > 1000


def test_portfolio_risk_against_bump_and_recalibrate():
    curve, params, portfolio, _, _, d, _ = base()
    for axis in ("1Y", "5Y", "6Y", "10Y", "12Y", "15Y", "20Y"):
        i = tenors().index(axis)
        bump = np.zeros(15); bump[i] = 0.5 * BP
        up, up_params = build(bump); dn, dn_params = build(-bump)
        fd = sum(pv(up, up_params, p) - pv(dn, dn_params, p) for p in portfolio.values())
        assert abs(fd - d[i]) < 2e-3 + 1e-5 * abs(d[i]), (axis, fd, d[i])


def test_risk_report_rows_and_units():
    curve, params, portfolio, *_ = base()
    report = risk_report(curve, params, portfolio["5Yx5Y"])
    ois = report[report["DATA_TYPE"].str.upper() == "OVERNIGHT INDEX SWAP"]
    assert ois["AXIS1"].tolist() == tenors() and (ois["DATA_CONVENTION"] == CONVENTION).all()
    assert np.allclose(ois["UNIT"].astype(float), BP) and np.allclose(ois["MARKET_QUOTE"].astype(float), rates().loc[pd.Timestamp(VALUE_DATE)])
    assert (report["DATA_TYPE"].str.upper() == "SPREAD ZERO RATE").sum() == 1 and len(report) == 16


def test_pc_exposures_of_portfolio_and_hedges():
    u_k, _, g, a, *_ = hedge()
    *_, d, h = base()
    assert g.shape == (3,) and a.shape == (3, 13)
    close(g, [sum(u_k[i, j] * d[i] for i in range(15)) for j in range(3)], rel=1e-12, abs_tol=1e-9)
    close(a, u_k[:13].T * np.diag(h[:13]), rel=1e-9, abs_tol=1e-9)     # H is diagonal on the hedge tenors
    assert abs(g[0]) > 500, "the book has a large level exposure"


def test_risk_reconstruction():
    u_k, _, g, *_ = hedge()
    *_, d, _ = base()
    d_hat = u_k @ g
    d_perp = d - d_hat
    close(d_hat + d_perp, d, rel=1e-12, abs_tol=1e-9)
    close(u_k.T @ d_perp, np.zeros(3), rel=0.0, abs_tol=1e-9)
    assert abs(d_hat @ d_hat + d_perp @ d_perp - d @ d) < 1e-6 * (d @ d)
    assert 0.0 < np.linalg.norm(d_perp) < np.linalg.norm(d)
    assert np.linalg.norm(d_perp) > 0.3 * np.linalg.norm(d), "three smooth factors cannot reproduce a risk profile that flips sign between neighbouring tenors"


def test_unweighted_hedge_is_exact_and_minimum_norm():
    _, _, g, a, w_u, _ = hedge()
    assert w_u.shape == (13,)
    close(a @ w_u + g, np.zeros(3), rel=0.0, abs_tol=1e-9 * np.linalg.norm(g))
    close(w_u, -np.linalg.pinv(a) @ g, rel=1e-9, abs_tol=1e-12)
    y = np.linalg.lstsq(a.T, w_u, rcond=None)[0]                      # w lies in the row space of A
    close(a.T @ y, w_u, rel=1e-9, abs_tol=1e-12)
    rng = np.random.default_rng(9)
    null = rng.standard_normal(13); null -= a.T @ np.linalg.solve(a @ a.T, a @ null)
    close(a @ null, np.zeros(3), rel=0.0, abs_tol=1e-9)
    assert np.linalg.norm(w_u + null) > np.linalg.norm(w_u)


def test_weighted_hedge_equals_unweighted_when_the_system_is_consistent():
    _, lam, g, a, w_u, w_w = hedge()
    s = np.sqrt(lam)
    close(s * (a @ w_w + g), np.zeros(3), rel=0.0, abs_tol=1e-9 * np.linalg.norm(s * g))
    close(w_w, w_u, rel=1e-9, abs_tol=1e-12)
    close(w_w, -np.linalg.pinv(s[:, None] * a) @ (s * g), rel=1e-9, abs_tol=1e-12)


def test_weighting_matters_when_hedges_cannot_zero_every_component():
    u_k, lam, g, a, *_ = hedge()
    sub = a[:, [HEDGES.index("5Y"), HEDGES.index("10Y")]]              # two hedges for three components
    s = np.sqrt(lam)
    w_u = np.linalg.lstsq(sub, -g, rcond=None)[0]
    w_w = np.linalg.lstsq(s[:, None] * sub, -s * g, rcond=None)[0]
    assert np.linalg.norm(w_u - w_w) > 1e-3 * np.linalg.norm(w_u)
    r_u, r_w = sub @ w_u + g, sub @ w_w + g
    assert r_u @ r_u < r_w @ r_w and (s * r_w) @ (s * r_w) < (s * r_u) @ (s * r_u)
    assert abs(r_w[0]) < abs(r_u[0]), "the weighted fit spends its residual on the components with small eigenvalues"


def test_hedged_book_has_no_exposure_to_the_retained_components():
    u_k, _, g, _, w_u, w_w = hedge()
    *_, d, h = base()
    for w in (w_u, w_w):
        close(u_k.T @ (d + h @ w), np.zeros(3), rel=0.0, abs_tol=1e-9 * np.linalg.norm(g))


def test_real_move_along_each_retained_component():
    u_k, _, g, _, w_u, _ = hedge()
    for j in range(3):
        naked, hedged = book_pnl(u_k[:, j] * BP, w_u)
        assert abs(naked - g[j]) < 0.5 + 0.01 * abs(g[j]), (j, naked, g[j])
        assert abs(hedged) < 0.5 + 1e-3 * abs(naked), (j, naked, hedged)


def test_real_move_along_a_mixture_of_components():
    u_k, _, g, _, w_u, _ = hedge()
    c = np.array([1.0, -2.0, 1.5])
    naked, hedged = book_pnl(u_k @ c * BP, w_u)
    assert abs(naked - c @ g) < 0.5 + 0.01 * abs(c @ g)
    assert abs(hedged) < 0.5 + 1e-3 * abs(naked)


def test_real_move_outside_the_retained_space_is_not_hedged():
    u_k, _, g, _, w_u, _ = hedge()
    *_, d, h = base()
    d_perp = d - u_k @ g
    direction = d_perp / np.linalg.norm(d_perp)
    naked, hedged = book_pnl(direction * BP, w_u)
    assert abs(naked - np.linalg.norm(d_perp)) < 0.5 + 0.01 * np.linalg.norm(d_perp)
    predicted = (d + h @ w_u) @ direction
    assert abs(hedged - predicted) < 0.5 + 0.01 * abs(predicted)
    assert abs(hedged) > 0.1 * abs(naked), "the PCA hedge leaves the residual direction open by construction"


def test_signed_notionals_and_directions():
    *_, w_u, w_w = hedge()
    for w in (w_u, w_w):
        notional = NOTIONAL * w
        direction = np.where(w >= 0.0, "Receive fixed", "Pay fixed")
        assert np.all((direction == "Pay fixed") == (notional < 0))
        assert (direction == "Pay fixed").sum() >= 1 and (direction == "Receive fixed").sum() >= 1
        assert np.abs(notional).max() < 5 * NOTIONAL, "no hedge leg should dwarf the USD 7m book"


def test_saved_notebook_outputs_match_this_computation():
    """The graded file is the notebook: its committed outputs must show k = 3 and the same hedge weights."""
    import json
    import re
    with open(os.path.join(ROOT, "Assignment9.ipynb")) as handle:
        codes = [c for c in json.load(handle)["cells"] if c["cell_type"] == "code"]
    assert "NotImplementedError" not in "\n".join("".join(c["source"]) for c in codes), "a TODO stub is still in the notebook"
    assert [c.get("execution_count") for c in codes] == list(range(1, len(codes) + 1)), "run the notebook top to bottom"

    def text(cell):
        parts = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                parts.append("".join(out["text"]))
            else:
                html_ = re.sub(r"<style.*?</style>", " ", "".join(out.get("data", {}).get("text/html", "")), flags=re.S)
                parts.append(re.sub(r"<[^>]+>", " ", html_))
        return "\n".join(parts)

    numbers = lambda s: [float(v) for v in re.findall(r"-?\d+\.\d+", s.replace(",", ""))]
    assert "Selected PCs: 3;" in text(codes[2])
    *_, w_u, w_w = hedge()
    for cell, w in ((codes[9], w_u), (codes[10], w_w)):            # the two hedge tables: weight, notional per row
        close(np.array(numbers(text(cell))[0::2][:13]), w, rel=0.0, abs_tol=2e-9)
        assert text(cell).count("Pay fixed") == int((w < 0).sum())


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print("ok  ", name)
        except Exception as exc:                                       # noqa: BLE001 - report and keep going
            failed += 1; print("FAIL", name, repr(exc)[:400])
    if failed:
        print(f"{failed} of {len(tests)} tests failed"); sys.exit(1)
    print(f"{len(tests)} tests passed")
