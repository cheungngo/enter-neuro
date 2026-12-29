# Temporal Memory, Access Accounting, and Resilience (`EN-ALG-33`..`EN-ALG-48`)

Implemented in `enter_neuro.extended.memory`, `recurrent`, and `resilience`:

- **Access & Delayed-Query Audits (`EN-ALG-33`..`EN-ALG-36`)**: Inventories actual decoder state
  $M_t = (Z_t, H_t, C_t, S_t, A_t)$ (`Psy04-B`), runs the two-bit delayed-query bottleneck benchmark
  with $3/4$ two-state classical ceiling (`Psy04-A`), audits pre-query predictability $I(Q; Z_{\mathrm{pre}})$,
  and contrasts reset vs persistent vs shuffled-history models (`Psy03-C`, `En03-A`).
- **Population & Multirate Recovery (`EN-ALG-37`..`EN-ALG-40`)**: Channel-subset scaling $A(k)$ (`Math02-B`),
  generating-polynomial coefficient inversion under randomized masking (`Math02-A`), nonmonotonic-aware
  temporal half-life $t_{1/2}$, and multirate linear observability Gramians $W_o$ (`Em10-A`).
- **Computational Network Resilience (`EN-ALG-41`..`EN-ALG-48`)**: Lipschitz logit margin certificates,
  fixed-weight phased vs one-shot pruning equivalence (`Psy01-A`), recurrent Lipschitz perturbation
  bounds (`Psy03-C`), structural removal persistence (`Psy03-B`), held-out repair budget optimization,
  latent rule-switch observability (`Psy03-D`), probe attribution difference-in-differences, and
  equal-clean-performance stress-gap integration.
