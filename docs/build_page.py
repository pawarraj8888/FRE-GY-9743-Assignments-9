"""Generate docs/index.html: the Assignment 9 project page (PCA of the quote changes, risk, exposures, hedges).

Run from the repository root with the QuantLib interpreter:  python docs/build_page.py
"""
import html, io, os, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); os.chdir(ROOT)
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from test_pca_hedge import BP, HEDGES, NOTIONAL, base, book_pnl, changes_bp, hedge, numpy_pca, select_k, sklearn_pca, tenor_years, tenors  # noqa: E402

pca = sklearn_pca(); ev = pca.explained_variance_; ratio = pca.explained_variance_ratio_; cum = np.cumsum(ratio); k = select_k(ratio)
u_k, lam, g, a, w_u, w_w = hedge()
curve, params, portfolio, hedges, rows, d, h = base()
d_hat = u_k @ g; d_perp = d - d_hat
T = tenors(); yrs = tenor_years()
moves = [book_pnl(u_k[:, j] * BP, w_u) for j in range(k)]
u_perp = d_perp / np.linalg.norm(d_perp); move_perp = book_pnl(u_perp * BP, w_u)
x = changes_bp().to_numpy(); xc = x - x.mean(0); cov = xc.T @ xc / (len(x) - 1)
r = d + h @ w_u; sd_naked, sd_hedged = np.sqrt(d @ cov @ d), np.sqrt(r @ cov @ r)
values, vectors = numpy_pca(); contrib = values * (vectors.T @ r) ** 2; top = int(np.argmax(contrib))
n_tests = int([ln for ln in subprocess.run([sys.executable, "tests/test_pca_hedge.py"], capture_output=True, text=True, check=True)
               .stdout.splitlines() if ln.endswith("tests passed")][0].split()[0])

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for j in range(k):
    axes[0].plot(yrs, u_k[:, j], "o-", ms=3, label=f"PC{j + 1} ({100 * ratio[j]:.1f}%)")
axes[0].axhline(0, color="#777", lw=0.8); axes[0].set(xlabel="Tenor (years)", ylabel="Loading", title="Retained loadings"); axes[0].legend(fontsize=7)
axes[1].plot(yrs, d, "o-", ms=3, label="d"); axes[1].plot(yrs, d_hat, "s--", ms=3, label="d_hat"); axes[1].plot(yrs, d_perp, "^:", ms=3, label="d_perp")
axes[1].axhline(0, color="#777", lw=0.8); axes[1].set(xlabel="Tenor (years)", ylabel="USD per bp", title="Quote DV01 and its projection"); axes[1].legend(fontsize=7)
pos = np.arange(len(HEDGES)); axes[2].bar(pos, w_u, color=["#b85b37" if v < 0 else "#27658b" for v in w_u]); axes[2].set_xticks(pos); axes[2].set_xticklabels(HEDGES, rotation=60, fontsize=7)
axes[2].axhline(0, color="#777", lw=0.8); axes[2].set(ylabel="Weight (USD millions, receive > 0)", title="Minimum-norm hedge")
for ax in axes:
    ax.tick_params(labelsize=7); ax.title.set_fontsize(9); ax.xaxis.label.set_fontsize(8); ax.yaxis.label.set_fontsize(8)
fig.tight_layout()
buf = io.StringIO(); fig.savefig(buf, format="svg", metadata={"Date": None}); plt.close(fig)
svg = buf.getvalue()[buf.getvalue().index("<svg"):]
svg = re.sub(r'\s(width|height)="[^"]*pt"', "", svg, count=2).replace("<svg ", '<svg style="width:100%;height:auto" role="img" aria-label="Loadings, risk projection and hedge weights" ', 1)

def table(headers, rows_):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows_)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
eig_rows = [(f"PC{i + 1}", f"{ev[i]:.6f}", f"{100 * ratio[i]:.4f}%", f"{100 * cum[i]:.4f}%", "yes" if i < k else "no") for i in range(15)]
load_rows = [(t, *(f"{u_k[i, j]:.6f}" for j in range(k))) for i, t in enumerate(T)]
fz = lambda v, nd: f"{(0.0 if abs(v) < 0.5 * 10 ** -nd else v):,.{nd}f}"
risk_rows = [(t, fz(d[i], 4), fz(d_hat[i], 4), fz(d_perp[i], 4),
              f"{h[i, HEDGES.index(t)]:,.4f}" if t in HEDGES else "", f"{w_u[HEDGES.index(t)]:.9f}" if t in HEDGES else "",
              f"{NOTIONAL * w_u[HEDGES.index(t)]:,.2f}" if t in HEDGES else "", ("Receive fixed" if w_u[HEDGES.index(t)] >= 0 else "Pay fixed") if t in HEDGES else "")
             for i, t in enumerate(T)]
expo_rows = [(f"PC{j + 1}", f"{g[j]:,.6f}", *(f"{a[j, i]:,.4f}" for i in range(len(HEDGES)))) for j in range(k)]
move_rows = [(f"PC{j + 1} (one bp of unit score)", f"{g[j]:,.2f}", f"{moves[j][0]:,.2f}", f"{moves[j][1]:,.4f}") for j in range(k)]
move_rows.append(("d_perp direction (one bp)", f"{np.linalg.norm(d_perp):,.2f}", f"{move_perp[0]:,.2f}", f"{move_perp[1]:,.2f}"))

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Assignment 9: PCA hedge of a forward-swap book (Raj Pawar)</title>
<style>
body{{font-family:Georgia,'Times New Roman',serif;max-width:960px;margin:32px auto;padding:0 16px;color:#222;line-height:1.45;background:#fff}}
h1{{font-size:1.6em;margin-bottom:0}} h2{{font-size:1.2em;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:3px}}
.meta{{color:#555;margin-top:4px}} code{{font-family:Menlo,Consolas,monospace;font-size:0.92em;background:#f4f4f4;padding:1px 4px;border-radius:3px}}
table{{border-collapse:collapse;font-size:0.85em;margin:10px 0;width:100%;overflow-x:auto;display:block}} th,td{{border:1px solid #ddd;padding:4px 6px;text-align:right;white-space:nowrap}}
th{{background:#f7f7f7}} td:first-child,th:first-child{{text-align:left}} .formula{{background:#f8f8ff;border-left:3px solid #1f4e79;padding:8px 12px;margin:8px 0;font-size:0.95em}}
.note{{color:#444;font-size:0.95em}} sup,sub{{line-height:0}} figure{{margin:12px 0}} figcaption{{color:#555;font-size:0.9em}}
</style></head><body>
<h1>Assignment 9: A PCA Hedge of a Forward-Swap Book</h1>
<p class="meta">Raj Pawar, FRE-GY 9743 (Spec Topics in Risk Management), NYU Tandon, December 2026.
Branch <a href="https://github.com/pawarraj8888/FRE-GY-9743-Assignments-9/tree/Raj_Pawar_Branch"><code>Raj_Pawar_Branch</code></a>,
write-up <a href="https://github.com/pawarraj8888/FRE-GY-9743-Assignments-9/blob/Raj_Pawar_Branch/writeup/Assignment9_Writeup_RajPawar.pdf">PDF</a>.
The eight TODOs are in <code>Assignment9.ipynb</code>: the PCA input and fit, the number of components, the hedge risk matrix H, the retained loadings U<sub>k</sub>,
the exposures g and A, the reconstruction, and the unweighted and weighted minimum-norm hedges.</p>

<h2>PCA of the daily quote changes</h2>
<p class="note">Input: the {len(changes_bp())} one-day changes (basis points) of the 15 USD SOFR OIS par rates from 2025-08-30 to the valuation date 2026-02-26. sklearn's
<code>explained_variance_</code> equals the eigenvalues of the sample covariance of the changes; k is the first count of components whose cumulative ratio reaches 99%.</p>
{table(["Component", "Eigenvalue (bp squared)", "Explained variance", "Cumulative", "Retained"], eig_rows)}
<p>k = {k}: level, slope and curvature. The loadings below are the columns of U<sub>k</sub> (sklearn's sign convention makes PC1 negative here; a positive PC1 score is a fall in rates,
and the sign cancels in the hedge).</p>
{table(["Tenor", *(f"PC{j + 1}" for j in range(k))], load_rows)}

<h2>The book, the hedges and the risk</h2>
<div class="formula">g = U<sub>k</sub><sup>T</sup> d, &nbsp; A = U<sub>k</sub><sup>T</sup> H, &nbsp; d&#770; = U<sub>k</sub> g, &nbsp; d<sub>&perp;</sub> = d &minus; d&#770;; &nbsp;
unweighted: min<sub>w</sub> ||A w + g||<sup>2</sup> (minimum norm, <code>np.linalg.lstsq</code>); &nbsp;
weighted: min<sub>w</sub> ||&Lambda;<sub>k</sub><sup>1/2</sup>(A w + g)||<sup>2</sup>; &nbsp; signed notional 10<sup>6</sup> w, receive fixed for w &ge; 0.</div>
<p class="note">The book is seven USD 1m receive-fixed forward swaps (1Yx5Y, 1Yx10Y, 5Yx5Y, 5Yx1Y, 5Yx10Y, 10Yx5Y, 10Yx10Y) struck at par on the professor's 2026-02-26 bootstrap;
d is the sum of their quote DV01s (USD per bp, Jacobian risk). The 13 hedges are spot par swaps 1Y to 20Y, USD 1m receive fixed; each has risk only to its own quote, minus its PV01,
so H is diagonal on the hedge tenors and zero at 25Y and 30Y.</p>
<figure>{svg}<figcaption>Retained loadings (left), the book's quote DV01 with its projection and residual (middle), and the minimum-norm hedge weights (right).</figcaption></figure>
{table(["Tenor", "d (USD/bp)", "d_hat", "d_perp", "Hedge own-quote risk", "Weight w", "Signed notional (USD)", "Fixed leg"], risk_rows)}
<p>||d||<sup>2</sup> = {np.linalg.norm(d):,.0f}<sup>2</sup> splits into {np.linalg.norm(d_hat):,.0f}<sup>2</sup> + {np.linalg.norm(d_perp):,.0f}<sup>2</sup>:
{100 * (d_perp @ d_perp) / (d @ d):.0f}% of the squared DV01 lies outside the three-factor space, because three smooth factors cannot reproduce the +{d[T.index('5Y')]:,.0f} / {d[T.index('6Y')]:,.0f} pair
at 5Y/6Y or the {d[T.index('15Y')]:,.0f} at 15Y. The hedge zeroes the three retained exposures exactly (A has three independent rows and 13 columns), and lstsq returns the shortest of
the exact hedges; that w lies in the row space of A, so each weight is the hedge's PV01 times one combination of its three loadings, which is why the weights run smoothly from
receive fixed at the front to pay fixed at the back. The weighted hedge equals the unweighted one to {np.abs(w_u - w_w).max():.1e}: scaling a consistent system by an invertible
diagonal matrix leaves its solution set unchanged and the minimum-norm element is unique; the weighting only bites when the hedges cannot zero every component
(<code>test_weighting_matters_when_hedges_cannot_zero_every_component</code> keeps only 5Y and 10Y).</p>

<h2>Exposures in PC space</h2>
{table(["Component", "Portfolio g", *HEDGES], expo_rows)}

<h2>Real moves of the book (curve rebuilt, all 20 swaps repriced)</h2>
{table(["Move of the 15 quotes", "First order", "Naked P&L (USD)", "Hedged P&L (USD)"], move_rows)}
<p class="note">Along each retained component the hedge is flat to convexity. The residual r = d + H w keeps {100 * (r @ r) / (d @ d):.0f}% of the squared DV01 of d in the twelve directions the hedge
ignores by construction (along d<sub>&perp;</sub>, for instance, it does nothing). With the sample covariance of the daily changes, the first-order daily P&amp;L standard deviation falls from
{sd_naked:,.0f} USD naked to {sd_hedged:,.0f} USD hedged ({100 * (1 - sd_hedged / sd_naked):.1f}% less), and {100 * contrib[top] / contrib.sum():.0f}% of what remains is PC{top + 1};
the d<sub>&perp;</sub> direction itself has a daily variance of {u_perp @ cov @ u_perp:.3f} bp<sup>2</sup> against {ev[0]:.1f} bp<sup>2</sup> for PC1.</p>

<h2>Checks</h2>
<p class="note">{n_tests} tests in <code>tests/test_pca_hedge.py</code>: the data and the one-day changes; sklearn against an eigen-decomposition; the selection of k; orthonormal
level, slope and curvature loadings; repricing and zero PV of every par swap; the diagonal PV01 structure of H and the portfolio risk against bump-and-recalibrate; report labels; g and A by explicit
sums; the reconstruction identities; the exact minimum-norm hedge and the pseudo-inverse; weighted equals unweighted, and differs with two hedges; zero PC exposure of the hedged book; and real
moves along each component, a mixture, and d<sub>&perp;</sub>. The notebook is the professor's with only the eight <code>raise</code> lines replaced, executed top to bottom.
Source for this page: <code>docs/build_page.py</code>.</p>
</body></html>
"""
(ROOT / "docs" / "index.html").write_text(page)
print("wrote docs/index.html", len(page), "bytes")
