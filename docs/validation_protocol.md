# Validation Protocol (`SYN-01`..`SYN-20` & Dual-Mode CI)

`enter-neuro v0.3.0` enforces:

1. **All 20 Synthetic Benchmarks (`SYN-01`..`SYN-20`)**: Verified in `tests/extended/` covering
   zero vs positive nullspace defects, duplicate vs complementary observables, Bayes ceilings,
   uniform (12-bit) vs collapsed (0-bit) codebooks, constant/linear/quadratic drift annihilation,
   persistent decoder state, participant overlap violations, two-bit delayed-query bounds,
   subspace/Procrustes invariance, Manski missingness envelopes, density-ratio overlap, mechanism
   non-uniqueness, and exhaustive finite-domain counterexample checks.
2. **Dual-Mode Execution**: Every test suite uses explicit `if not cond: raise AssertionError(...)`
   guards and passes under both `python3 -m pytest` and `python3 -O -m pytest`.
3. **Quad-Linter Static AST Verification**: Zero silent missingness coercions (`fillna(0)`,
   `nan_to_num`, `.get(k, 0)`, `x or 0`), zero unmasked `decode()` summaries, zero broad backend
   `except Exception` blocks, and locked `BAR_INCREMENT = 0`.
