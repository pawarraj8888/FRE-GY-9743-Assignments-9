# FRE-GY-9743-Assignments-2026fall
Assignments for NYU, FRE-GY 9743, Fall 2026.

## Assignment 9 submission: Raj Pawar (`Raj_Pawar_Branch`)

| Deliverable | Location |
|---|---|
| TODO 1, 2: PCA input (the one-day changes of the 15 quotes in basis points, every supplied date up to 2026-02-26), `PCA().fit(X)` and its scores; cumulative explained variance and the smallest k reaching 99% (k = 3) | `Assignment9.ipynb` |
| TODO 3: H from the `hedging` table, 15 quote rows by 13 hedge columns | `Assignment9.ipynb` |
| TODO 4, 5, 6: `U_k` as the first k rows of `components_` transposed; `g = U_k^T d`, `A = U_k^T H`; `d_hat = U_k g`, `d_perp = d - d_hat` | `Assignment9.ipynb` |
| TODO 7, 8: minimum-norm `np.linalg.lstsq(A, -g)` and the eigenvalue-weighted `lstsq(sqrt(Lambda) A, -sqrt(Lambda) g)` | `Assignment9.ipynb` |
| Professor's notebook executed top to bottom; only the eight `raise NotImplementedError` lines were replaced | `Assignment9.ipynb` |
| Tests: sklearn against an eigen-decomposition, k selection, level/slope/curvature loadings, repricing, the PV01 structure of H and the portfolio risk against bump-and-recalibrate, the exposures and reconstruction identities, the exact minimum-norm hedge, weighted equals unweighted (and when it does not), and real moves of the whole book along each component and along d_perp | `tests/test_pca_hedge.py` |
| Write-up: the PCA input, the components, the risk of a forward-swap book, the exposures, the two hedges and why they coincide, and what the hedge leaves open | `writeup/Assignment9_Writeup_RajPawar.pdf` (source `.tex` and figure alongside) |
| Project page, numbers and figure generated from the library | `docs/index.html` (built by `docs/build_page.py`) |

### How to run

```bash
pip install -r requirements.txt            # Python 3.11, QuantLib 1.41, scikit-learn 1.2.2, matplotlib
jupyter notebook Assignment9.ipynb         # Run All from the repository root
python tests/test_pca_hedge.py             # or, with pytest installed: python -m pytest tests -q
```

scikit-learn is pinned to 1.2.2 as in `requirements.txt`; releases from 1.5 use the other sign convention in `svd_flip`, which flips the printed signs of some loadings, of `g` and of rows of `A` but changes none of the hedges.
