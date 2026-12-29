# Changelog

All notable changes to `enter-neuro` are documented in this file.

## [0.2.0] - 2026-12-29

### Added
- **Exhaustive `enter.grok.me` Algorithmic Suite (`enter_neuro.grok_algorithms`, `EN-ALG-01`..`EN-ALG-24`)**:
  24 executable algorithms across 6 thematic modules translating mathematical structures from
  `enter.grok.me` (`EntPhil-v2`, `Math00-A..Math08-A`, `Red06-K..N`, `En-Thermal-A..F`,
  `En01..En10-QFI`, `Em01..Em13-Unified-Synthesis`, `Big-Obs-Fibre-A`, `Fibre-Res-A`,
  `Clock-Bandwidth-A/B`, `Chrono-NoClock-A`, `P1-TwoClock-A`, `P2-Holonomy-ST-v2`,
  `Dual-Ledger-DM-Mind-A/B/C/Obs-A/Obs-B`, `Dual-Ledger-Host-Transfer-A`,
  `Dual-Ledger-Smoothing-Residue-A`, `Psy01-A..Psy03-A`, `X-Enter`, `Series-I-IB` &
  `Series-VII` Conjecture Workbenches, all 11 Emergence Bridges `EM-C01..EM-C11`, and the
  `Cortical register` conditional mathematics suite) under `ANALOGY_DECLARED` (`is_premise = False`,
  `BAR_INCREMENT = 0`, `host_c_created = False`, `cortical_register_bar = "0/3"`).
- **Multi-Window & Multi-Block Tiling Engine (`enter_neuro.sliding_window`)**:
  `chunk_and_encode_recording()` and `stitch_decoded_chunks()` supporting arbitrary-duration
  recordings and high-density sensor arrays (>256 EEG/iEEG channels or >1,024 Neuropixels sites)
  via `row_offset`, `total_rows`, and strided overlap-averaging over observed masks.
- **Mondrian Split-Conformal & Selective-Risk Calibration (`enter_neuro.calibration`)**:
  `mondrian_split_conformal_calibrate()`, `selective_risk_abstention_curve()`, and zero-leakage
  `grouped_oof_cv_metrics()` (`LOWO-CV` / `LOTO-CV` / `LODO-CV` Brier, AUROC, ECE).
- **Pinned `enter.grok.me` Crosswalk & Conjecture Registries**:
  `registries/grok_manuscript_crosswalk.toml` and `registries/conjectures_neuro.toml`.
- **CLI Extensions**:
  Added `enter-neuro algorithms` and `enter-neuro grok-workbench`.

## [0.1.0] - 2026-12-29

### Added
- Initial `enter-neuro` BrainToken adapter, mask-aware $R^2$ gates, Bell-McCaffrey `CR2` OLS,
  cross-species codebook firewall + CKA/RSA, circular time-shift nulls, washout `TOST`,
  3D fMRI Moran spectral randomization coupling, `ENTER-KIS 2.0` export, and AST guard.
