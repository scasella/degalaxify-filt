# Phase 4.5 verification

Lean proves the exterior-line upper bound for bivectors in every dimension and for trivectors in dimension six. Both results quantify over all nonzero integral inputs. The seed-910 NTRU module has a kernel-checked certificate at `m = 1` with eight leaves. Seed 1106 has a positive exact rank-one margin. Its depth-six field-certificate search cleared 0 of 96 leaves.

## Exterior slopes over the integers

For a real lattice embedding `L` the polygon hypothesis `FrameMajorant L p` bounds the degree of every integral frame of positive Gram determinant. Both unconditional theorems use this hypothesis, concavity, and `p 0 = 0`. Every nonzero skew matrix has a saturated even-dimensional support. The PID splitting builds integral section and retraction matrices, completes them to a unimodular basis, and proves rational independence of the leading image columns. It factors the bivector through the inverse-transpose support with a nonsingular skew block. [Integral support and Pfaffian](../lean/DeGalaxify/ExteriorPresentation.lean) · [Full unimodular basis](../lean/DeGalaxify/ExteriorFrames.lean)

For the Hitchin theorem, `K = 0` gives the cubic Plücker relations on all 20 charts. Integral saturation recovers a rank-three frame and its integer content. For `λ ≠ 0` the discriminant estimate applies. For `λ = 0` and `K ≠ 0`, the integral operator `Kᵀ/2` has positive rank. Matrix equivariance, the squared-norm bound, and the Gram determinants of its image and primitive kernel give the slope inequality by concavity. Lean also checks the five-dimensional skew-wedge lemma and the polarized contraction identity. The symbolic computations use a proved polynomial evaluator and closed kernel decisions. [Hitchin theorem](../lean/DeGalaxify/ExteriorTheorems.lean) · [Integral charts](../lean/DeGalaxify/ExteriorCharts.lean) · [Covolume argument](../lean/DeGalaxify/ExteriorVolumes.lean) · [Contractions](../lean/DeGalaxify/ExteriorContractions.lean)

The Phase 4 tag `ExteriorPresentation p w` is tied to an adapted orthonormal coordinate frame. Lean proves that `e₃₄₅` with `p = 0` has no such tag in its given coordinates. The unconditional slope theorem applies directly to the original `wedge₃ L` action. [Fixed-frame obstruction](../lean/DeGalaxify/ExteriorTheorems.lean)

For `ℤ² ⊥ A₂ ⊥ 2ℤ²` the coordinate plane spanned by `e₀₁₂, e₀₁₃` has Gram determinant 3. Lean bounds every full-rank integral frame of the exterior lattice, proves the exact polygon ordinate using the infimum over all concave majorants, and proves attainment of the maximal exterior slope. The best exterior line has squared norm 2. Thus `d_∧³U(1) = −log(2)/2 < μ_max(∧³U) = p_U(3) = −log(3)/4`. [Counterexample and sharp upper bounds](../lean/DeGalaxify/ExteriorCounterexample.lean)

## Ramified tree and seed 910

Lean identifies the square of the ramified ideal with the extended real prime. The quotient is the dual-number ring 𝔽₂[ε]/(ε²). Its units are 1 and 1+ε, and a kernel decision classifies every primitive pair into exactly one of six unit orbits. At the root, collinearity modulo `1−ζ` gives three choices. At each interior node it gives two forward choices. Division raises the degree of an imprimitive maximizing line, contradicting maximality. In the concrete NTRU module, integer norm descent covers every imprimitive frame. The seed-910 theorem quantifies over positive-volume integral two-column frames on a cyclotomic line. In the integral model the metric is twice the trace-normalized metric. Both sides of the final determinant comparison have the same scaling. Every passing leaf checks its pullback of the parent metric, its unimodular basis change and inverse over ℤ[√2], both real places, integral positive form, Loewner residual and exact multiplier budget. The Python frontier records the fourth power of the norm ratio. With r_parent equal to the norm of the parent Gram determinant, its clearance test is `Nm(γ)⁴ r_parent² ≤ 1`. [Tree coverage](../lean/DeGalaxify/PAdic.lean) · [Concrete norm descent](../lean/DeGalaxify/CyclotomicTree.lean) · [Seed-910 certificate](../lean/DeGalaxify/VerifiedInstances.lean)

The NTRU basis is `(1,h),(0,257)`, with `h = −37 + 70ζ + 105ζ² − 76ζ³`. The kernel checks the eight terminal paths 00, 01, 10, 11, 2000, 2001, 201, 21. The parent determinant norm is `17449881604²` for the doubled metric. A leaf gives a lower bound on every integral frame in its local coordinates. The top-level statement assumes only collinearity and positive volume.

## Exact stability margins

For a saturated cyclotomic line let `D` be its integral Euclidean Gram determinant. The exact margin relative to the parent chord at rank two is `log(D²/q^(2n))/(2n)`. A negative margin supplies a destabilizer. Enumeration starts with an attained determinant, uses `γ₄⁴ = 4` or `γ₈⁸ = 256` to bound the length of a shortest vector of every competing line, and enumerates the complete rational Fincke–Pohst ball up to sign. Each orbit is saturated in the parent coordinates. The JSON records the integral saturated bases, exact ratios, radii and enumeration counts. [Enumeration implementation](../src/degalaxify/padic_tree.py) · [Hermite constants, Table 2](https://eprint.iacr.org/2016/004.pdf)

| Seed | n | q | Minimum D | Squared search radius | Vectors up to sign | Margin |
|---:|---:|---:|---:|---:|---:|---:|
| 910 | 4 | 257 | 7873367824 | 421 | 16 | +0.1476118500 |
| 901 | 4 | 257 | 4355868001 | 363 | 4 | -0.0003786502 |
| 902 | 4 | 769 | 11435308096 | 462 | 4 | -0.8550980677 |
| 1106 | 8 | 257 | 137932761214055277409 | 658 | 216 | +0.2475861654 |

In parent R-coordinates the two destabilizers are saturated cyclic spans. Seed 901 has generator `(−9 − 2ζ² + 6ζ³, −4 − 5ζ − 5ζ² + ζ³)`. Seed 902 has generator `(8ζ − 3ζ² − 4ζ³, −1 + 3ζ − 2ζ² + ζ³)`. Intersecting each rational cyclotomic line with its parent gives the reported saturated lattice.

## Measured comparison

Each cell gives cleared leaves / terminal leaves and elapsed seconds. The adaptive column also gives maximum depth and nodes tested. The GL₂ column uses the Phase 4 generator. GL₄ uses the additional block-form candidates and tracked unimodular changes. The two fixed GL₄ columns evaluate their entire level. The 65-subspace column uses the original real-prime verifier. All comparison rows use `m = 1`. [Benchmark entry point](../scripts/benchmark_ramified.py)

| Instance | t=1 GL₂(R) | t=1 GL₄(O_N) | t=2 GL₄(O_N) | Adaptive GL₄(O_N) | 65 real-prime subspaces | 65 / passing adaptive tree size |
|---|---:|---:|---:|---:|---:|---:|
| R ⊕ R, n=4 | 3/3 · 0.22 s | 3/3 · 0.23 s | 6/6 · 0.44 s | 3/3 · 0.21 s · depth 1 · 3 nodes | 65/65 · 1.67 s | 21.667× |
| R ⊕ R, n=8 | 3/3 · 0.39 s | 3/3 · 0.43 s | 6/6 · 0.87 s | 3/3 · 0.42 s · depth 1 · 3 nodes | 65/65 · 3.30 s | 21.667× |
| R ⊕ R, n=16 | 3/3 · 1.09 s | 3/3 · 1.19 s | 6/6 · 2.36 s | 3/3 · 1.18 s · depth 1 · 3 nodes | 8/65 · 17.79 s | 21.667× |
| NTRU 910, n=4 | 0/3 · 0.22 s | 0/3 · 0.28 s | 5/6 · 0.55 s | 8/8 · 1.25 s · depth 4 · 13 nodes | 45/65 · 2.12 s | 8.125× |
| NTRU 901, n=4 | 0/3 · 0.26 s | 0/3 · 0.28 s | 0/6 · 0.58 s | 29/30 · 5.46 s · depth 6 · 57 nodes | 6/65 · 5.58 s | incomplete |
| NTRU 902, n=4 | 0/3 · 0.25 s | 0/3 · 0.24 s | 0/6 · 0.48 s | 32/36 · 5.42 s · depth 6 · 69 nodes | 0/65 · 4.71 s | incomplete |
| NTRU 1106, n=8 | 0/3 · 0.49 s | 0/3 · 0.99 s | 0/6 · 1.95 s | 0/96 · 62.54 s · depth 6 · 189 nodes | 0/65 · 10.55 s | incomplete |

Every ramified certificate uses a symmetric 6×6 field form and a rational trace matrix of order 6N. The six depth-two projective lines replace 65 real-prime subspaces for the rank-two cyclotomic problem. Seed 910 needs eight witnesses, a factor of 65/8 in leaf count. The JSON additionally gives the paper-to-actual matrix-order and entry-count ratios for each n. The greatest depth tested for seed 1106 is six. Its certified determinant minimum proves strict stability in exact Python arithmetic. The field-certificate frontier at that depth is incomplete. Extra slow SDP searches on five representative leaves, including the best and worst terminal ratios, also missed the threshold. The best terminal `Nm(γ)√r_parent` was 3.226280.

## Kernel statements and axiom reports

The generic tree theorem ranges over every commutative ring with the stated ramified parameter. The JSON also includes Lean’s fully quantified types.

### DeGalaxify.pfaffian_exterior_slope_unconditional

```lean
theorem pfaffian_exterior_slope_unconditional {n : ℕ} (L : Square n) (hL : L.det ≠ 0)
    (A : Matrix (Fin n) (Fin n) ℤ) (hs : Aᵀ = -A) (hn : A ≠ 0)
    (p : ℕ → ℝ) (zero : p 0 = 0) (conc : ∀ i, i+2 ≤ n → p i + p (i+2) ≤ 2*p (i+1))
    (major : FrameMajorant L p) :
    -Real.log (bivectorNormSq (L * realInt A * Lᵀ)) / 2 ≤ p 2
```

```text
'DeGalaxify.pfaffian_exterior_slope_unconditional' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### DeGalaxify.hitchin_exterior_slope_unconditional

```lean
theorem hitchin_exterior_slope_unconditional (L : Square 6) (hl : L.det ≠ 0)
    (w : Fin 20 → ℤ) (nw : w ≠ 0) (p : ℕ → ℝ) (p0 : p 0 = 0)
    (conc : ∀ i, i+2 ≤ 6 → p i + p (i+2) ≤ 2*p (i+1)) (major : FrameMajorant L p) :
    exteriorDegree (wedge₃ L *ᵥ fun i => (w i : ℝ)) ≤ p 3
```

```text
'DeGalaxify.hitchin_exterior_slope_unconditional' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### DeGalaxify.ExteriorCounterexample.rank_two_attains_chord

```lean
theorem rank_two_attains_chord : chordBlock = !![2,1;1,2] ∧ chordBlock.det = 3 ∧
    (-Real.log (chordBlock.det : ℝ)/2)/2 = (0 + (-Real.log 3/2))/2 ∧
    (-Real.log (chordBlock.det : ℝ)/2)/2 = -Real.log 3/4 ∧
    -Real.log 2/2 < (-Real.log (chordBlock.det : ℝ)/2)/2
```

```text
'DeGalaxify.ExteriorCounterexample.rank_two_attains_chord' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### DeGalaxify.ExteriorCounterexample.maximal_exterior_slope_eq_polygon

```lean
theorem maximal_exterior_slope_eq_polygon : sSup exteriorSlopeSet = polygonThree ∧
    -Real.log 2/2 < sSup exteriorSlopeSet
```

```text
'DeGalaxify.ExteriorCounterexample.maximal_exterior_slope_eq_polygon' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
```

### DeGalaxify.padic_tree_soundness

```lean
theorem padic_tree_soundness (s : RamifiedParameter R) {P : (R × R) → (R × R) → Prop}
    (first : s.PAdicCertTree (fun a b => P a (s.scale b)))
    (second : s.PAdicCertTree (fun a b => P (s.scale b) a))
    (diagonal : s.PAdicCertTree (fun a b => P a (a+s.scale b)))
    (a b : R × R) (prim : s.primitive a ∨ s.primitive b) (parallel : sameLine a b) : P a b
```

```text
'DeGalaxify.padic_tree_soundness' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### DeGalaxify.Instances.NTRU_seed910_semistable

```lean
theorem NTRU_seed910_semistable (a b : R₈ × R₈) (parallel : sameLine a b)
    (positive : 0 < lineVolume Seed910.H (intFrame a b)) :
    Seed910.H.det.norm ≤ lineVolume Seed910.H (intFrame a b)^2
```

```text
'DeGalaxify.Instances.NTRU_seed910_semistable' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Verification

The project uses leanprover/lean4:v4.36.0 and Mathlib v4.36.0 at `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`. The timed gate used the existing Mathlib and project caches, eight Lean threads, serial stages and a 25 ms Darwin process-tree RSS sample. The stage measurements sum to 161.57 s. Peak sampled aggregate RSS was 2,245.7 MB. The Lake log contained 0 warnings. The build compiled both generated certificate modules afresh. An earlier single-module build sampled 4,372 MB. Splitting the Phase 4 reference witnesses from the eight seed-910 leaves brought the measured build within the memory limit. The separate comparison runs above are outside the four-command gate.

| Command | Seconds | Peak aggregate RSS, MB |
|---|---:|---:|
| `python -m degalaxify.lean_export` | 2.54 | 134.0 |
| `lake build` | 105.64 | 2,245.7 |
| `python -m pytest -q` | 47.46 | 813.6 |
| `python scripts/audit_lean.py` | 5.93 | 2,230.1 |

The full Python suite passed 88 tests. The source scan and kernel check found zero proof placeholders, zero custom axioms, and zero unsafe project declarations. The audit queried 858 named declarations and inspected 1865 imported project kernel declarations, including private constants, generated declarations and constructors. Every dependency was in `{propext, Classical.choice, Quot.sound}`. The per-declaration ledgers and every adaptive frontier are in the metrics file. [Machine-readable results](lean_metrics.json)
