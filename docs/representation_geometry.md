# Representation Geometry, Codebook Capacity, and Survival (`EN-ALG-49`..`EN-ALG-56`, `EN-ALG-74`..`EN-ALG-76`)

Implemented in `enter_neuro.extended.geometry`, `capacity`, and `survival_atlas`:

- **Rank & Subspaces (`EN-ALG-49`, `EN-ALG-50`, `EN-ALG-55`)**: Separates algebraic, numerical,
  stable, singular-value entropy, and participation-ratio ranks (`Math04-A`), measures projector
  distance $\|UU^\top - VV^\top\|_2$ with eigengaps (`Math01-A`), and computes empirical spectral tail
  budgets $k_{\min}(\varepsilon)$ (`Math03-C`).
- **Gluing, Cycles, Transport & Commutators (`EN-ALG-51`..`EN-ALG-54`)**: Overlapping-window
  disagreement $D_{\mathrm{overlap}}$ (reporting missing overlap explicitly), 1D Vietoris-Rips graph
  cycle persistence bottleneck stability (`Chrono-NoClock-A`), held-out orthogonal Procrustes
  cross-checkpoint alignment (`Math06-B`), and coarse-graining vs encoding noncommutativity (`Dual-Ledger-Smoothing-Residue-A`).
- **Codebook Capacity & Exhaustive $2^8=256$ Shapley Ablation (`EN-ALG-56`, `EN-ALG-75`)**:
  Single-codebook and 8-codebook entropy, effective occupancy $2^H$, total correlation, and exact
  256-coalition Shapley values separating `FIXED_DECODER_ABLATION` from `REFITTED_DECODER_SUBSET`.
- **Survival Atlas & Pareto Frontier (`EN-ALG-74`, `EN-ALG-76`)**: Tracks held-out predictive gain
  across `raw -> normalized -> continuous -> pq_tokens -> pooled` stages (`TISA`) and identifies
  5-axis non-dominated configurations (`CSOF`).
