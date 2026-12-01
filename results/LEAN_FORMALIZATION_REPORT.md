# Lean formalization

Phase 4.5 proves both unconditional exterior-line bounds over ℤ and the seed-910 NTRU line semistability theorem at m = 1. The adaptive tree cleared 8/8 leaves at maximum depth four. The counterexample has exact maximal exterior slope equal to its rank-three polygon ordinate. Seeds 901 and 902 have explicit destabilizers. Seed 1106 has a positive exact enumeration margin and 0/96 field-certificate leaves at depth six. [Exact theorem statements, axiom outputs, witnesses and benchmark table](PHASE4_5_SUMMARY.md)

The current gate passed 88 Python tests and audited 1865 project kernel declarations. The incremental four-command gate took 161.57 s and peaked at 2,245.7 MB sampled aggregate RSS. [Full metrics and ledgers](lean_metrics.json)

# Phase 4 Lean formalization

Lean checked **293 declarations**, including ten exact field certificates. All 82 Python tests passed. The cold project build took 133.01 s. Export, build and tests took 182.34 s, with a maximum sampled process-tree RSS of 3,056 MB.

## Mathematical results

**Exterior-line equality fails.** The integral hexagonal lattice has shortest squared length 2 and Gram determinant 3. Its maximal line degree is −log(2)/2, strictly below the polygon chord −log(3)/4 at rank one. There is also a counterexample in the requested third exterior power itself. For the rank-six lattice ℤ² ⊥ A₂ ⊥ 2ℤ², the minimum squared trivector norm is exactly 2. The first two and first four coordinate directions have Gram determinants 1 and 3. Concavity forces the rank-three polygon value to be at least −log(3)/4. Lean checks positive definiteness of the ambient Gram matrix, its third exterior matrix, the minimum, an attaining vector, both subdeterminants and the strict inequality. The paper distinguishes the attained rank-degree function from its concave majorant. [Exterior counterexample](../lean/DeGalaxify/ExteriorCounterexample.lean) · [Paper 1, sections 10 and 25](https://github.com/anthropics/formal-math/blob/main/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf)

**Field weak duality requires a sign condition.** At two places, choose scalar data T = γ = p = 1, Q = 0, φ = −2 and norm(a) = 1/2. Domination holds and the product lower bound is 4. The claimed upper bound would give 4 ≤ 1. The checked certificate carries placewise positive definiteness of φ, as in the existing Python verifier. For every flag satisfying the product-formula premise, Lean proves the multiplicative and logarithmic inequalities. [Field certificate, counterexample and polygon proofs](../lean/DeGalaxify/ArakelovPlucker.lean)

| Component | Checked statement |
|---|---|
| Exact positivity | The signed-square identity, PSD and PD diagonal dominance, both rational integer-congruence implications, the normalized block trace identity, and both directions of placewise PD and PSD. |
| Quadratic field | The two real embeddings of ℚ(√2), invertibility of their evaluation matrix, the rational normalized trace, and the residual certificate constructor. |
| Filtration | Least concave majorant sandwich, attainment at strict corners, recovery of the actual candidate subspace by the meet/join rank formula, and stabilization under degree-preserving symmetries. The index law for the modification gives an added slope jump of at least the prime penalty. Above twice the approximation error it recovers the canonical term. |
| Ramified prime | Additive preimages are ζ-invariant when 1−ζ belongs to the ideal. Over residue field 𝔽₂ they are submodules. The preimage of the image of W equals W + 𝔓Λ. Restriction from a quadratic field doubles rank. A stable subspace on which J² = −1 has even rank over an ordered field. |
| Pfaffian | Every nonsingular integral skew support matrix has even dimension. On a rank-2k support the Gram/eigenvalue AM–GM argument gives exterior-line degree ≤ p(2) − log(k)/2 for every ambient dimension. |
| Hitchin | Trace zero, K² = λI, off-diagonal parity, the mod-four identity, and λ < 0 ⇒ λ ≤ −3. The matrix of third minors agrees with Mathlib’s exterior-power map. Its quartic obeys λ((∧³L)ω) = det(L)² λ(ω) for all real L, including singular L. |

**Extent of the exterior slope theorem.** For either sign of a nonzero integral discriminant, the metric and logarithmic slope bounds hold for every nonsingular real Gram square root. Lean proves the decomposable, five-dimensional-support and nilpotent bounds from integral coefficients in an adapted support frame. They give penalties 0, log(2)/2 and log(3)/2 respectively. The combined theorem takes an `ExteriorPresentation` witness. Constructing that witness for every singular integral trivector of an arbitrary lattice remains open in this project. The Pfaffian theorem likewise takes the support presentation explicitly. The files establish the stated inequalities for those inputs. [Pfaffian and SOS](../lean/DeGalaxify/ExteriorSlopes.lean) · [Exterior change of basis](../lean/DeGalaxify/HitchinEquivariance.lean) · [Metric orbit bounds](../lean/DeGalaxify/ExteriorOrbits.lean)

**Arithmetic inputs.** General weak duality takes the arithmetic product-formula lower bound as a hypothesis, as specified. The filtration theorem represents saturated terms by their subspaces over the fraction field and takes degree supermodularity and the index formula as hypotheses. The implication from these data to recovery is proved. A construction of these data for all rings of integers and metrics remains outside the checked arithmetic model. The concrete certificates below independently identify the modified Gram matrices and verify their rational inequalities. [Filtration proof](../lean/DeGalaxify/Filtration.lean) · [Paper 1, Lemma 10.13 and Theorem 24.5](https://github.com/anthropics/formal-math/blob/main/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf)

## Exact rational Hitchin SOS

Let s = ∑ᵢ ωᵢ², and let D be the 6 × 15 matrix whose ith row contains the coordinates of the contraction ιᵢω. Lean verifies the polynomial identity on all 20 independent coordinates.

$$\tfrac32s^2-\lVert K(\omega)\rVert_F^2=\lVert DD^\top-\tfrac{s}{2}I_6\rVert_F^2.$$

Expanding the symmetric right-hand side gives six diagonal squares with weight 1 and fifteen off-diagonal squares with weight 2. The symmetry-restricted SDP on the 210 quadratic monomials found these weights. Python then matched every rational coefficient of the quartic, including its 345 nonzero coefficients. Lean proves the identity directly. It yields 4|λ| ≤ s², with equality at the sum of two disjoint unit volume forms. [SDP and exact coefficient check](../scripts/check_hitchin_sos.py) · [Hitchin’s construction](https://arxiv.org/abs/math/0010054)

## Exported certificates

The compiler writes the parent form, integral basis change, modified form, Weyl metric T, integral φ, Q, γ and the integer congruence matrices. The checker verifies the parent determinant norm, the pullback of the Gram matrix, both trace witnesses, total positivity of γ, integrality, flag vanishing and equality of the Weyl metric on a flag frame with its Gram determinant to the mth power. Every comparison uses exact arithmetic. The nine modifications have determinant norm 2 and the claimed two-element residue image. The six module modifications commute with the explicit ζ action and preserve its isometry. [Compiler](../src/degalaxify/lean_export.py) · [Lean instances](../lean/DeGalaxify/ReferenceInstances.lean)

| Family | m | g | Weyl rank | Exact result |
|---|---:|---:|---:|---|
| Hexagonal A₂ | 2 | 1 | 3 | Gap -0.07192026759 (rounded). Lean proves the strict bound −719/10000. |
| Generic semistable, Phase 3 family seed 1 | 3 | 1 | 4 | All three real-prime lines clear. |
| R ⊕ R, n = 4 | 1 | 2 | 6 | All three ramified-prime lines clear with norm ratio 1. |
| Structured NTRU, n = 4, q = 257, h = 16 | 1 | 2 | 6 | All three ramified-prime lines clear with norm ratio 1. |

For each family of three, the coverage theorem quantifies over every proper nonzero additive subgroup of 𝔽₂². The NTRU example has orthogonal R-generators (1,16) and (−16,1) of squared length 257. The random benchmark uses the published Phase 3 seed 910. The script also exports one positive and one negative Hitchin discriminant example. [Exact coefficients and norm ratios](lean_metrics.json)

## Ramified-prime benchmarks

Inputs and metrics are shared within each row. Timing includes modification construction, basis conditioning and synthesis. The module path uses only R-linear swaps and shears, verifies integer index 2 and ζ-invariance, and synthesizes at g = 2. It considers the primitive integral multiple of T alongside the synthesized witness to handle a zero residual. The real-prime path uses the Phase 3 fast certifier and its full-unit preconditioner on random m = 2. Times are single observed runs on this host. Clearance counts inequalities with exact norm ratio at most 1. A failed search leaves that subspace unresolved.

| Input | n | m | Ramified cleared | Seconds | Real prime cleared | Seconds | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| R_oplus_R | 4 | 1 | 3/3 | 0.247 | 65/65 | 1.647 | 6.68× |
| R_oplus_R | 8 | 1 | 3/3 | 0.388 | 65/65 | 3.291 | 8.49× |
| R_oplus_R | 16 | 1 | 3/3 | 0.850 | 8/65 | 15.088 | 17.74× |
| NTRU seed 910 | 4 | 1 | 0/3 | 0.205 | 45/65 | 1.992 | 9.73× |
| NTRU seed 910 | 4 | 2 | 0/3 | 2.578 | 36/65 | 17.299 | 6.71× |

At rank two the Gaussian sums give 65 and 3 proper nonzero subspaces. At rank five the dimensions of the residue spaces are ten and five. Their counts are **229,755,603 and 372**. The exact quotient is 76,585,201/124, approximately **617,622.59×**. These are combinatorial counts. The measured speedups in the table are for rank two. [Gaussian recurrence and reduction factor](../lean/DeGalaxify/ArakelovPlucker.lean) · [Benchmark runner](../scripts/benchmark_ramified.py)

## Build and verification

Lean `leanprover/lean4:v4.36.0` (611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9), Mathlib `v4.36.0`, commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`. Apple M4 Pro, 24 GB, Darwin arm64. All imported Mathlib modules used the prebuilt cache. The timed build started with an empty local project build directory and the populated dependency cache. [Pinned versions](../lean/lake-manifest.json)

| Stage | Seconds | Peak aggregate RSS, MB |
|---|---:|---:|
| Python export | 1.59 | 132 |
| Cold lake build | 133.01 | 3,056 |
| Full pytest suite, 82 passed | 47.73 | 762 |
| Independent axiom audit | 8.83 | 2,135 |

The four stages took 191.17 s in total. RSS sums the descendants of the stage process, sampled every 25 ms with Darwin libproc. Memory uses decimal MB. Lean had eight threads. BLAS and OpenMP used one thread for the Python measurements. An earlier development build reached 6.30 GB. Splitting the closed minor checks into smaller kernel reductions and ordering project elaboration brought the final build under the limit. Dependency installation, cache acquisition, the comparative benchmarks and the exploratory SDP are outside the timed gate. [Reproduce the RSS measurement](../scripts/measure_macos_rss.py)

From the repository root with the Python package installed and Elan on PATH, the gate can be repeated with the following commands. On a new checkout, run `lake update` and `lake exe cache get` in `lean/` first to populate the dependency cache.

```sh
export LEAN_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m degalaxify.lean_export
(cd lean && lake build)
python -m pytest -q
python scripts/audit_lean.py
```

## Axiom ledger

The audit compared all 293 reported names with the declarations in the project. It rejects missing names, stale audit source and any transitive axiom outside the three core names below. Concrete witnesses use kernel reduction. The independent command was `lake env lean DeGalaxify/AxiomAudit.lean`. [Lean audit](../lean/DeGalaxify/AxiomAudit.lean) · [Audit parser](../scripts/audit_lean.py) · [Machine-readable ledger](lean_metrics.json)

| Axiom set | Count |
|---|---:|
| `propext`, `Classical.choice`, `Quot.sound` | 264 |
| `propext`, `Quot.sound` | 29 |

<details>
<summary>All audited declarations and their transitive axioms</summary>

| Declaration | Transitive axioms |
|---|---|
| `DeGalaxify.arakelov_plucker_weak_duality_mul` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.arakelov_plucker_weak_duality_log` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.weak_duality_missing_sign` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.polygon_soundness` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.corner_mem` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.vertex_isolation` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.quotient_scalar_eq` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramified_prime_subspace_invariant` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramifiedPreimage` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramified_modification_eq` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.module_filtration_even_ranks` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.three_residue_lines` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramified_subspace_counts` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.rank_five_reduction_factor` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.gram_posDef` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.hexForm_lower` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.exterior_gram_eq` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.gram_action` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.norm_split` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.line_minimum` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.sublattice_determinants` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ExteriorCounterexample.strict_gap` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.gram_det_pos` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.threeNormSq_nonneg` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.integral_abs_one` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.decomposable_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.rank_five_projection` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.rank_five_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.mixed_projection` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.gram_three_log` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.nilpotent_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.stable_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_exterior_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_trace_zero` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_sq_scalar` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_offdiag_even` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_lambda_mod4` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_lambda_negative` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_sos` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_frobenius_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_stable_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.skew_nonsingular_even` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.gram_det_mean` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.gram_log_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.slope_le` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.two_column_chord` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.bivector_norm_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.pfaffian_exterior_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hexagonal_line_gap` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.corner_touches` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.rankAt_val` | propext, Quot.sound |
| `DeGalaxify.rank_step_mono` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.concave_opposite` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.high_degree_unique` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.canonical_term_invariant` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.even_rank_of_complex_structure` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramified_filtration_isolation` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.penalty_concave` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.ramified_prime_filtration_recovery` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.triples_increasing` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.sortedTriple` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge₃_toMatrix` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge₃_mul` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.det₃_cast` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.det₃_diagonal_rows` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_one_int` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.minor_one` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_diagonal` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.det₃_rankOne` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row0` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row1` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row2` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row3` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row4` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_row5` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear_int` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.cast_transvection` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_unit_shear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.wedge_shear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.shear_action` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchinLambda_quartic` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.lambda_shear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.lambda_diagonal` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_equivariance` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.lambda_int_cast` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.hitchin_stable_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.quad_sum` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.pair_square` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.diagDom_sos` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.edge_nonneg` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.posSemidef_of_diagDom` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.posDef_of_strictDiagDom` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.radius_cast` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.lower_isUnit` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.scaled_congruence` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.real_congruence_symm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.fast_exact_pd_sound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.fast_exact_psd_sound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.traceForm_entry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.placeMap_apply` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.traceForm_quad` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.traceForm_symm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.liftPlace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.all_places_zero` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.traceForm_posSemidef_iff` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.traceForm_posDef_iff` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.embedding₂_apply` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.theta₂_unit` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.rationalTrace_eq` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.quadratic_pd` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.quadratic_psd` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.norm₂_product` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.quadratic_totally_positive` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.residual_atPlace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.fromQuadratic` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.gap_ratio` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.hexagonal_A2.gap_lt` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_10.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_11.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_01.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_10.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_01.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_11.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_10.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_01.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.modification_gram` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.parent_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.integral_basis` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.basis_norm` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.residue_image` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.zeta_linear` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.zeta_isometry` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.phi_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.residual_trace` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.certificate` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.domination` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.integral_form` | propext, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.norm_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.parent_bound` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.plucker_vanishes` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.T_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.H_entries` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_11.flag_metric` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.generic_semistable_covers` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.R_oplus_R_covers` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.NTRU_h16_q257_covers` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.StableExamples.hitchin_pos_w0_discriminant` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.StableExamples.hitchin_pos_w0_slope` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.StableExamples.hitchin_neg_wC_discriminant` | propext, Classical.choice, Quot.sound |
| `DeGalaxify.Instances.StableExamples.hitchin_neg_wC_slope` | propext, Classical.choice, Quot.sound |

</details>
