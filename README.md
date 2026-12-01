# Cyclotomic module lattices and exterior slopes

**degalaxify-filt** studies two questions about a lattice with cyclotomic symmetries. How small a witness suffices to certify its filtration? How large can the degree of a line in an exterior power be? The package combines exact rational verification in Python with proofs in Lean.

<!-- ledger:status -->
88 Python tests pass. Lean v4.36.0 and Mathlib v4.36.0 check 858 named declarations and 1,865 kernel declarations with zero `sorry` placeholders, custom axioms or build warnings.
<!-- /ledger -->

<!-- ledger:pitch -->
The direct rank-two routine reached ring degree **256** on controlled inputs. For the bounded-rank NP ∩ coNP semistability problem, the seed-910 proof uses **8 leaves**. Each leaf cuts the symmetric trace-matrix entry count by a factor greater than **10²²** relative to the published sufficient exponent.
<!-- /ledger -->

**Security scope. This work does not break ML-KEM, ML-DSA, Falcon, or cryptographic-scale NTRU.** Matching the polynomial ring degree of a standard exercises one arithmetic subroutine. Recovering a key requires solving a different problem. The exterior lift increases the search dimension, and a single linear Pfaffian perturbation can increase squared norms by less than a factor of two. The planted experiments below measure the resulting loss of signal. Paper 1 uses quantum Gaussian sampling in its high-exponent algorithm. Whether another classical algorithm could supply a comparable primitive remains open, as does a uniform polynomial running time for the rank-two routine. Its high-degree strategy, `nist_unit_dual_sos`, calls classical lattice reduction in dimension $2N$. [Paper 1 and its formalization](https://github.com/anthropics/formal-math/tree/main/lattices) · [ML-KEM](https://csrc.nist.gov/pubs/fips/203/final) · [ML-DSA](https://csrc.nist.gov/pubs/fips/204/final)

[Read the preprint (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Verification ledger](results/lean_metrics.json)

## Results and implementations

<!-- ledger:findings -->
| Finding | Evidence | Implementation and proof |
|---|---|---|
| Direct rank-two reduction | At real degree 128, the median field factor was 253.9 and the maximum was 1,817.9. Median wall time was 5.21 s. | [nist_rank_two](src/degalaxify/nist_rank_two.py) · [`fast_exact_pd_sound`](lean/DeGalaxify/Positivity.lean#L136) · [`traceForm_posDef_iff`](lean/DeGalaxify/Positivity.lean#L228) |
| Field-multiplier certificates | A positive multiplier at each place yields a bound in terms of its geometric mean. The hexagonal log gap was -0.07192. | [arakelov_plucker](src/degalaxify/arakelov_plucker.py) · [`arakelov_plucker_weak_duality_log`](lean/DeGalaxify/ArakelovPlucker.lean#L45) · [reference instances](lean/DeGalaxify/ReferenceInstances.lean) |
| Ramified localization | Seed 910 cleared 8/8 adaptive leaves at exponent one, up from 0/3 at depth one. | [padic_tree](src/degalaxify/padic_tree.py) · [`padic_tree_soundness`](lean/DeGalaxify/PAdic.lean#L78) · [`NTRU_seed910_semistable`](lean/DeGalaxify/VerifiedInstances.lean#L1196) |
| Classical exterior reduction | At degree 64, shaped and base BKZ-10 recovered 29/40 and 20/40 planted lines. At degree 128 the counts were 0/16 and 4/16. | [exterior_bkz](src/degalaxify/exterior_bkz.py) · [recovery ledger](results/phase2_metrics.json) · exterior metric identity [`compound₂_gram`](lean/DeGalaxify/CyclotomicTree.lean#L201) |
| Integral exterior slopes | Every nonzero integral bivector and every nonzero integral trivector in dimension six obey the parent polygon upper bound. A nonvertex example separates lines from maximal slope. | [hitchin_arakelov](src/degalaxify/hitchin_arakelov.py) · [`pfaffian_exterior_slope_unconditional`](lean/DeGalaxify/ExteriorPresentation.lean#L114) · [`hitchin_exterior_slope_unconditional`](lean/DeGalaxify/ExteriorTheorems.lean#L69) · [`maximal_exterior_slope_eq_polygon`](lean/DeGalaxify/ExteriorCounterexample.lean#L339) |
<!-- /ledger -->

<!-- ledger:scope -->
The library checks 10 quadratic-field reference certificates, both trace positivity equivalences, the rationally weighted 21-square Hitchin identity and the complete random seed-910 certificate. General number-field product-formula and filtration index laws are explicit hypotheses. Exact enumeration gives seed 1106 a positive margin of +0.247586, while its depth-6 field-certificate frontier cleared 0/96. [`traceForm_posSemidef_iff`](lean/DeGalaxify/Positivity.lean#L207) · [`hitchin_sos`](lean/DeGalaxify/ExteriorSlopes.lean#L147) · [Frontiers and witnesses](results/PHASE4_5_SUMMARY.md)
<!-- /ledger -->

## Figures

![Rank-two approximation factors and measured runtimes by real field degree](docs/figures/fig1_rank_two_nist.png)

The dashed curve gives the published worst-case comparator. The two full-unit curves report medians on form outputs. The paired runtime comparison uses identical high-skew inputs for both unit balancers.

![Certificate gap by matched NTRU seed and the complete adaptive certificate tree](docs/figures/fig2_certificates_and_padic_tree.png)

Each path ends at a primitive direction with an exact rational leaf bound. The real-prime count measures a different cover of the same parent. The rank-five subspace count illustrates scaling beyond the standardized ML-KEM module ranks.

![Planted recovery by input length and exact-witness exterior and tensor audits](docs/figures/fig3_exterior_bkz_and_arakelov.png)

Each recovery fraction includes its own sample size. In the lower right, open circles mark retained audit witnesses and filled circles mark the recorded maxima. Orthogonal controls attain equality. The remaining higher-rank conjectures are open.

## Reproduce the verification

On Apple Silicon or Linux, install Python 3.11 or later and [elan](https://github.com/leanprover/elan). From the repository root, create an environment and fetch the pinned Mathlib object cache.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[paper]'
export PATH="$HOME/.elan/bin:$PATH"
export LEAN_NUM_THREADS=8
(cd lean && lake exe cache get)
```

Run the four verification commands from the repository root.

```sh
python -m degalaxify.lean_export
(cd lean && lake build)
python -m pytest -q
python scripts/audit_lean.py
```

<!-- ledger:gate -->
The archived four-command run took **2.69 min** and peaked at **2.25 GB** of sampled aggregate RSS on an Apple M4 Pro, 14 cores, 24 GB unified memory, using a warm Mathlib cache. [Stage-by-stage measurements](results/lean_metrics.json)
<!-- /ledger -->

The campaigns below run the seeded searches and write fresh timings. The first three replace their corresponding campaign ledgers and reports. To reproduce the published figures with their archived times, use the paper build command before running a new campaign.

```sh
python scripts/run_campaign.py
python scripts/run_phase2.py
python scripts/run_phase3.py
python scripts/benchmark_ramified.py --tree /tmp/degalaxify-tree.json
```

Build the preprint, figures, and data tables, or verify the existing outputs by independent regeneration.

```sh
python scripts/build_paper_artifacts.py
python scripts/build_paper_artifacts.py --check
```

TeX build requirements and the source-only validation mode are documented in the [paper build notes](paper/README.md).

## Repository layout

```text
src/degalaxify/       Cyclotomic arithmetic, search, certificates, Lean export
lean/DeGalaxify/      Positivity, exterior powers, filtration, concrete witnesses
tests/                Exact arithmetic, regression and exporter checks
scripts/              Campaign runners, axiom audit, publication build
results/              Input ledgers, benchmark reports and axiom dependencies
paper/                Manuscript, bibliography, generated tables, vector figures
docs/figures/         Figures for this page
```

## Cite this work

<!-- ledger:citation -->
```bibtex
@misc{degalaxifyfilt,
  author = {Stephen Casella},
  title = {Concrete De-Galaxification, Arakelov–Plücker Certificates, and Machine-Checked Exterior Slope Bounds for Cyclotomic Module Lattices},
  year = {2026},
  note = {Research preprint and accompanying reproducibility package}
}
```
<!-- /ledger -->
