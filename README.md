# Universality Discovery

[![Tests](https://github.com/adamfbentley/universality-discovery/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/adamfbentley/universality-discovery/actions/workflows/tests.yml)

Research notebook exploring whether unsupervised methods can recover
universality-class structure from simulated physics data, and what the
information-theoretic limits of that recovery are.

This is self-directed, AI-assisted research. See [PROVENANCE.md](PROVENANCE.md)
for the division of labour, validation procedures, and the status of
independent checks. The "audit" files under `archive/ai_execution/` and
`ml_paper/HUMAN_AUDIT_SIM_*` were simulated by an AI model; no independent
human audit has taken place, and no paper from this repository has been
submitted.

## Status (December 2026): line stopped

This research line is closed. A review on 6 Dec 2026 found:

- **Both questions are already answered in the literature.** That corrections
  to scaling dominate exponent error at small system sizes is standard
  finite-size-scaling practice, and the "minimax floor" below is an
  application of existing optimal-recovery machinery (Donoho 1994;
  Armstrong & Kolesár 2018). Unsupervised PCA detection of the Ising
  transition is a 2016 result (Wang, PRB 94, 195105).
- **The floor restates its assumption.** Its value is set mainly by the
  declared correction bound `U` (floor 0.44 → 0.077 as `U` goes 4 → 0.1), and
  `U` cannot be certified from data.
- **The only positive control does not reproduce.** exp52d reported Ising
  ν ≈ 1.07; regenerating it (exp85c/86) gives 1/ν = 0.55–0.70 (ν ≈ 1.4–1.8)
  against the exact 1/ν = 1. The floor numbers therefore have no validated
  external anchor.
- **The BD recovery claim was retracted on 28 Aug 2026.** After the estimator
  weight bug was fixed, the BD interval at `U = 0.5` is [−0.63, 1.44], wider
  than the physical range of α.

What remains is a documented clustering negative (exp62–75) and a
model-conditional bound that is arithmetically correct for its declared class.
Sections below are kept as a record and have been corrected where they
contradicted these findings.

## Main Result: Model-Conditional Minimax Risk Bound

The main result of the second phase (exp76–80) is a computable lower bound
for finite-size-scaling (FSS) exponent estimation:

> Under the specified bounded correction class, Gaussian observation model,
> `W_sat` summary ladder, and finite-size design, a Le Cam two-point
> construction gives a computable lower bound on worst-case
> exponent-estimation risk.

For two admissible parameter configurations separated by `Δα`, the condition
`D²(Δα) ≤ σ²/m` implies worst-case expected absolute error of at least
`Δα/4` over that pair. The reported `0.27–0.44` values are therefore
model-, observable-, and design-conditional thresholds; they are not an
absolute inability to distinguish every exponent difference below the
threshold. The calculation is implemented in
`experiments/77_minimax_floor.py` and documented in
`ml_paper/THEORY_minimax_floor.md`.

The bound does not prove that the earlier clustering failures were inevitable:
those experiments used richer feature sets than the `W_sat` ladder covered by
the construction. The floor's value is driven mainly by the declared
correction bound `U`, which cannot be certified from data, and the
construction is standard modulus-of-continuity machinery (Donoho 1994;
Armstrong & Kolesár 2018) applied to FSS rather than a new bound.

**Known issue (not fixed).** The bisection in `floor()` in
`experiments/77_minimax_floor.py` returns the bracket midpoint
`0.5*(lo+hi)` rather than the last verified feasible point `lo`. The returned
value can therefore sit slightly on the infeasible side, so the floors are not
certified lower bounds as stated. The effect is small (about 0.15% on the
floor, below the 2.5e-3 bisection tolerance); the fix is to return `lo`.

**Retracted (28 Aug 2026).** An earlier version of this README described an
amortized estimator that "recovers BD's roughness exponent" (α̂ = 0.522). That
claim is retracted. After the estimator's affine-weight bug was fixed (exp86),
the BD interval at `U = 0.5` is [−0.63, 1.44]. It covers α = 0.5 but is wider
than the physical range of α, so it carries no information about BD. See
`ml_paper/CLAIMS_REGISTER.md`.

## Last Phase: The Observable-Information Hierarchy (exp81-86, stopped)

The floor is estimator-agnostic but **observable-conditional**: it bounds
inference from the declared summary (the W_sat ladder), not from richer data.
Exp81-86 turned that scope condition into the research object: floors
across the observable hierarchy (single summary → multi-channel summaries →
spectra → raw configurations) on an exactly solvable fractional-EW testbed
where every level has closed-form information, to determine when richer
observables buy exponent resolution. This phase was stopped in December 2026
(see Status). Plan: `ml_paper/EXP81_PLAN.md`; theory:
`ml_paper/THEORY_minimax_floor.md` Appendix F. AI execution records are kept in
the clearly labelled `archive/ai_execution/` directory and are not scientific
evidence; see `PROVENANCE.md`.

## Earlier Result: Clustering Negative (exp62–75)

The clustering phase showed that finite-size feature geometry can be locally
discriminative but globally incompatible with universality labels.

Local feature representations are often strongly discriminative, but the main
density-clustering hypothesis does not cleanly hold for the surface-growth
systems tested. In the best surface-growth experiments, k-nearest-neighbor
classification can be high (3-NN accuracy ~98% in exp63), while HDBSCAN and
KMeans still hit an ARI ceiling around 0.5. Later diagnostics showed this is
structural: the KPZ class is geometrically multimodal in the tested feature
space, especially because ballistic deposition (BD) carries a discrete-model
signature even at finite L. A protocol-dependent false positive (exp69: ARI
0.902) was traced to a single-seed protocol and collapsed to near-zero advantage
under a matched sweep (exp71).

That negative result prompted the current theory phase: why is FSS-based
exponent recovery hard under a declared observation model? The risk bound above
quantifies one such limitation for the `W_sat` ladder, but it does not explain
the full richer-feature clustering result.

## What This Project Shows

- Raw-field autoencoders learned simulator artifacts rather than universality
  structure; hand-designed spatial gradient features are more useful but still
  conflate physical classes with implementation details.
- Temporal features improve local discrimination between EW and KPZ-style
  dynamics but do not create clean density clusters.
- The KPZ quotient across continuum KPZ, BD, and Eden is the hard case; EW/KPZ
  binary separation is easy in most representations.
- Classical correction-to-scaling extrapolation cannot recover known exponents
  (EW/KPZ α=0.5) from L ≤ 256: systematic uncertainty from correction-form
  misspecification dominates statistics by ~10×.
- Under the declared Gaussian model and correction class, the two-point
  construction gives D²(0.1) ≈ 1.3×10⁻⁷; the corresponding calculation
  requires ~160,000 seeds to make that selected pair separable at the stated
  threshold.
  This figure is a property of the declared class (|u| ≤ 4, ω ∈ [0.3, 2.5]),
  not of BD or KPZ.
- ~~An amortized estimator bridges the Bayes–minimax gap for BD.~~ Retracted
  28 Aug 2026: the fixed BD interval is [−0.63, 1.44] (see above).
- ~~exp52d is the cleanest positive result (Ising ν ≈ 1.07).~~ Does not
  reproduce: regenerated in exp85c/86, the same collapse gives
  1/ν = 0.55–0.70 against the exact value 1.
- ~~The floor framework explains Ising precision.~~ Withdrawn, since the
  exp52d anchor it relied on did not reproduce.

## Representative Results

- **Exp 62: feature-space clustering.** Six spatial gradient features produce
  partial structure. HDBSCAN reaches ARI ~0.495 and 3-NN accuracy ~82%.
- **Exp 63: temporal features.** 3-NN accuracy rises to ~98%, but HDBSCAN ARI
  stays near the same ceiling.
- **Exp 69/71: effective exponent geometry.** Single-protocol ARI 0.902 collapses
  to near parity with raw multi-L features under a matched five-seed sweep.
- **Exp 75: classical extrapolation fails.** ω=1 fit gives EW→0.70, KPZ→0.59
  (known 0.5). Systematic uncertainty dominates statistics by ~10×.
- **Exp 76: amortized estimator on BD (retracted).** Originally reported
  α̂ = 0.522 [0.482, 0.529]. After the weight fix in exp86, the U=0.5 interval
  is [−0.63, 1.44]: uninformative. Classical scatter: 0.36–0.70.
- **Exp 77: minimax floor.** D²(0.1) ≈ 1.3×10⁻⁷. Floor m=24: BD 0.27,
  others 0.44. Nearly flat in seeds; falls 0.44→0.14 from L_max 256→16384.
  Value of correction knowledge: u_max 4→0.1 shrinks floor 0.44→0.077.
- **Exp 78: referee checks.** KPZ gate failure attributed to Lam–Shin integrator
  stationary-measure distortion. Expert W²=aL+b ansatz rejected on BD
  (χ²/dof=6.2). Discriminability: Δα=0.05 separated at ~3σ; response slope 1.2
  (no shrinkage). Slice-conditional bias +0.05 documented.
- **Exp 79: N-scaling law.** E_N = c_N·√T·U·(ΔαT/U)^{N+1} numerically verified;
  c₁=0.0375 (exact), c₂=0.0216 (certified). Key identity: Richardson residual is
  Δα·(1-e^{-ωx})^N; substitution t=e^{-ωx} reduces to polynomial approximation
  of log.
- **Exp 80: floor transfers.** β floor ≈0.07–0.08 (EW/KPZ β-gap at floor);
  Ising ν: agnostic floor 0.31–0.39, strict floor 0.05–0.13. (The comparison
  to exp52d's 7.3% deviation is withdrawn: exp52d does not reproduce.)
- **Exp 52d: Ising PCA-FSS (does not reproduce).** Originally reported
  ν ≈ 1.07 from a stored summary only. Regenerated in exp85c/86, the same
  collapse gives 1/ν = 0.55–0.70 (exact 1). Not a valid positive control.

## Repository Structure

```text
experiments/              Numbered experiment scripts, each mostly self-contained
  52d_ising_finite_size_scaling.py   Ising PCA-FSS (did not reproduce)
  62_feature_space_clustering.py     Spatial gradient feature clustering
  63_temporal_features.py            Temporal feature benchmark
  64_multiscale_peel.py              Coarse-graining and hierarchical peeling
  75_correction_to_scaling.py        Classical ansatz fits (exp75)
  76_amortized_extrapolation.py      Amortized estimator (exp76, BD claim retracted)
  76b_regenerate_ladders.py          Per-seed W_sat generation (exp76b)
  77_minimax_floor.py                Le Cam floor computation (exp77)
  78_referee_checks.py               Referee-proofing checks (exp78)
  79_lemma_scaling_test.py           N-scaling law verification (exp79)
  79b_constant_certificates.py       c_1, c_2, c_3 certificates (exp79b)
  80_second_observable_floors.py     beta and nu floor transfers (exp80)

src/simulation/           Shared simulation utilities
src/models/               Autoencoder architectures (early experiments)
src/analysis/             Clustering and analysis helpers

ml_paper/
  THEORY_minimax_floor.md   Full theory note (~620 lines): derivation, scaling
                             law, Appendices A–D (construction, RG, prior art,
                             algebraic details)
  CLAIMS_REGISTER.md        All claims mapped to evidence (two-part: clustering
                             exp62–75, conditional risk bounds exp76–80)
  MANUSCRIPT_OUTLINE.md     Draft paper outlines (never submitted; line
                             stopped Dec 2026)

archive/ai_execution/       Historical AI prompts, handoffs, and simulated audits

docs/EXPERIMENT_LOG.md    Chronological research notes (exp1–80)
docs/literature_review.md Literature notes

results_exp76_amortized_extrapolation/
  wsat_perseed.csv          673 rows, 4 systems × 7 L × 24 seeds
  summary_full24seed.json   Full evaluation results
  lofo_control.json         Leave-one-family-out control
  referee_checks.json       Exp78 check results

results_exp77_minimax_floor/
  floor.json                All floor numbers

results_exp80_second_observable_floors/
  floors.json               Beta and nu floor transfers

archive/                  Obsolete manuscript drafts and earlier writeups
tests/                    Lightweight smoke tests
```

## Running

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run smoke tests:

```bash
python -m pytest -q
```

### Risk-bound experiments (exp75–80)

```bash
# Classical fits (exp75 — shows failure)
python experiments/75_correction_to_scaling.py

# Amortized estimator (exp76 — full pipeline)
python experiments/76_amortized_extrapolation.py --stage gen
python experiments/76_amortized_extrapolation.py --stage train --prior mix
python experiments/76_amortized_extrapolation.py --stage eval

# Minimax floor computation (exp77)
python experiments/77_minimax_floor.py --part all

# Referee checks (exp78)
python experiments/78_referee_checks.py

# N-scaling law verification (exp79)
python experiments/79_lemma_scaling_test.py
python experiments/79b_constant_certificates.py

# Second-observable transfers (exp80)
python experiments/80_second_observable_floors.py
```

### Earlier clustering experiments

```bash
python experiments/62_feature_space_clustering.py --pilot
python experiments/63_temporal_features.py --pilot
python experiments/64_multiscale_peel.py --pilot
python experiments/52d_ising_finite_size_scaling.py
```

The experiment scripts compile Numba kernels on first run.

## Theory Note

`ml_paper/THEORY_minimax_floor.md` contains the full derivation of the
minimax resolution floor, including:

- Le Cam two-point bound → confusion gap D² → resolution floor Δα*.
- Computed floors for the surface-growth benchmark.
- Mechanism: why D² is ~10⁻⁷ (log L shadowed by correction ω→0 tail).
- Appendix A: Richardson construction, Legendre projection, amplitude binding.
- Appendix B: RG-equivariance corollary and Fisher/sloppy-models connection.
- Appendix C: positioning map (Lepage, Jay–Neil, Manski, Tikhonov, Sethna).
- Appendix D: binomial identity, log-polynomial reduction, optimal nodes.

## Relationship To Earlier Work

This repository builds on
[ml-universality-classification](https://github.com/adamfbentley/ml-universality-classification),
which tested supervised and anomaly-detection approaches for surface-growth
simulations. This project is broader and more exploratory: it investigates when
feature geometry aligns with physical universality, documents the cases where it
does not, and quantifies a model-conditional identifiability limit for one
summary observable.
