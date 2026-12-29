# Causal Controls, Uncertainty, and Evidence Compilation (`EN-ALG-57`..`EN-ALG-72`, `EN-ALG-77`..`EN-ALG-80`)

Implemented in `enter_neuro.extended.multimodal`, `drift`, `uncertainty`, `selective_decoder`,
`counterexamples`, and `evidence`:

- **Pipeline & Multimodal Audits (`EN-ALG-57`..`EN-ALG-64`, `EN-ALG-77`)**: Computational DAG
  ancestor leakage checks (`Psy04-B`), observation-contract boundary matching (`En03-A`), exact LP
  Fréchet-Kantorovich multimodal coupling bounds (`Big-Obs-Fibre-A`), held-out predictive synergy/redundancy,
  5-control temporal directionality checks, density-ratio effective sample size, mechanism non-uniqueness
  diameters, matched computational interventions, and cross-cohort transport matrices (`NETM`).
- **Statistical Reliability & Drift (`EN-ALG-65`..`EN-ALG-72`)**: 6-level hierarchical split
  exchangeability audits, Kish/ICC cluster effective sample size, Manski bounded missingness envelopes,
  groupwise ECE shift, irregular-time GLS polynomial drift annihilation (`Mind-Obs-A/B`), convex e-process
  portfolios (`Math07-A`), nested variance-component resampling, and Cochran-$Q$/$I^2$ replication checks.
- **Decision & Compilation (`EN-ALG-78`..`EN-ALG-80`, `ENTER-NFRE-X`)**: Ambiguity-aware selective
  abstention (`AASD`), counterexample-guided invariance falsification (`CGNA`, keeping
  `NO_COUNTEREXAMPLE_FOUND` distinct from `CERTIFIED_BOUND`), and the 6-gate `ENTER Neural Evidence Compiler`
  (`ENEC`) exporting scoped `enter-genomics` and `enter-conjectures` artifacts.
