module
public import DeGalaxify.Positivity
public import DeGalaxify.PAdic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.RingTheory.Ideal.Operations
public import Mathlib.RingTheory.Ideal.Quotient.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.LinearAlgebra.Dimension.Free

@[expose] public section
open Finset Matrix
open scoped BigOperators Pointwise

namespace DeGalaxify

structure FieldPluckerCert (N r : ℕ) where
  T : Fin N → Matrix (Fin r) (Fin r) ℝ
  phi : Fin N → Matrix (Fin r) (Fin r) ℝ
  Q : Fin N → Matrix (Fin r) (Fin r) ℝ
  gamma : Fin N → ℝ
  gamma_pos : ∀ v, 0 < gamma v
  phi_pos : ∀ v, (phi v).PosDef
  dominates : ∀ v, (gamma v • T v + Q v - phi v).PosSemidef

variable {N r : ℕ}

/-- The product-formula input is a bound on the integral form evaluated on the flag. -/
theorem arakelov_plucker_weak_duality_mul (c : FieldPluckerCert N r) (p : Fin N → Fin r → ℝ)
    {a : ℝ} (vanishes : ∀ v, quad (c.Q v) (p v) = 0)
    (arithmetic : a ^ (-2 : ℤ) ≤ ∏ v, quad (c.phi v) (p v)) :
    a ^ (-2 : ℤ) ≤ (∏ v, c.gamma v) * ∏ v, quad (c.T v) (p v) := by
  rw [← Finset.prod_mul_distrib]
  apply arithmetic.trans (Finset.prod_le_prod₀ ?_ ?_)
  · intro v _; simpa [quad] using (c.phi_pos v).posSemidef.dotProduct_mulVec_nonneg (p v)
  · intro v _
    have h := (c.dominates v).dotProduct_mulVec_nonneg (p v)
    simp only [star_trivial, sub_mulVec, add_mulVec, smul_mulVec, dotProduct_sub,
      dotProduct_add, dotProduct_smul, smul_eq_mul] at h
    change 0 ≤ c.gamma v * quad (c.T v) (p v) + quad (c.Q v) (p v) - quad (c.phi v) (p v) at h
    linarith [vanishes v]

noncomputable def flagDegree (c : FieldPluckerCert N r) (p : Fin N → Fin r → ℝ) (a : ℝ) : ℝ :=
  -Real.log a / N - (∑ v, Real.log (quad (c.T v) (p v))) / (2 * N)

theorem arakelov_plucker_weak_duality_log (c : FieldPluckerCert N r) (p : Fin N → Fin r → ℝ)
    (hN : 0 < N) {m : ℕ} (hm : 0 < m) {a : ℝ} (ha : 0 < a)
    (vanishes : ∀ v, quad (c.Q v) (p v) = 0) (metric : ∀ v, 0 < quad (c.T v) (p v))
    (arithmetic : a ^ (-2 : ℤ) ≤ ∏ v, quad (c.phi v) (p v)) :
    2 * (m : ℝ) * (flagDegree c p a / m) ≤ (∑ v, Real.log (c.gamma v)) / N ∧
    (∑ v, Real.log (c.gamma v)) / N = Real.log (∏ v, c.gamma v) / N := by
  have gm := Finset.prod_pos (s := univ) (fun v _ => c.gamma_pos v)
  have tm := Finset.prod_pos (s := univ) (fun v _ => metric v)
  have h := Real.log_le_log (zpow_pos ha _) (arakelov_plucker_weak_duality_mul c p vanishes arithmetic)
  rw [Real.log_zpow, Real.log_mul gm.ne' tm.ne', Real.log_prod (fun v _ => (c.gamma_pos v).ne'),
    Real.log_prod (fun v _ => (metric v).ne')] at h
  constructor
  · unfold flagDegree
    have hn : 0 < (N : ℝ) := by exact_mod_cast hN
    have hM : 0 < (m : ℝ) := by exact_mod_cast hm
    field_simp [hn.ne', hM.ne']
    norm_num at h
    nlinarith
  · rw [Real.log_prod (fun v _ => (c.gamma_pos v).ne')]

/-- Scalar two-place data satisfying domination and the stated product lower bound,
with negative values of the integral form at both places. -/
theorem weak_duality_missing_sign :
    (0 : ℝ) ≤ 1 - (-2) ∧ (2:ℝ)⁻¹ ^ (-2:ℤ) ≤ (-2) * (-2) ∧
    ¬ (2:ℝ)⁻¹ ^ (-2:ℤ) ≤ 1 * 1 := by norm_num

section Polygon
variable {δ : ℕ}
abbrev Ranks (δ : ℕ) := Fin (δ+1)

def RankConcave (p : Ranks δ → ℝ) : Prop := ∀ i g j, i.val + 1 = g.val → g.val + 1 = j.val →
  p i + p j ≤ 2 * p g

/-- Least concave majorant of the rank-degree points indexed by `S`. -/
structure PolygonHull (S : Set (Ranks δ)) (d p : Ranks δ → ℝ) : Prop where
  concave : RankConcave p
  majorizes : ∀ i ∈ S, d i ≤ p i
  least : ∀ q, RankConcave q → (∀ i ∈ S, d i ≤ q i) → ∀ i, p i ≤ q i

theorem polygon_soundness {S : Set (Ranks δ)} {dW dU pW pU : Ranks δ → ℝ}
    (hw : PolygonHull S dW pW) (hu : PolygonHull Set.univ dU pU) {η : ℝ}
    (witness : ∀ g ∈ S, dW g ≤ dU g) (cert : ∀ g, dU g ≤ pW g + η) :
    ∀ g, pW g ≤ pU g ∧ pU g ≤ pW g + η := by
  intro g; constructor
  · exact hw.least _ hu.concave (fun i hi => (witness i hi).trans (hu.majorizes i trivial)) g
  · apply hu.least (fun i => pW i + η) _ (fun i _ => cert i) g
    intro i k j hl hr; dsimp; linarith [hw.concave i k j hl hr]

theorem corner_mem {S : Set (Ranks δ)} {d p : Ranks δ → ℝ} (h : PolygonHull S d p)
    {i g j : Ranks δ} (hl : i.val+1=g.val) (hr : g.val+1=j.val)
    (corner : p i + p j < 2 * p g) : g ∈ S := by
  classical
  by_contra hmem
  let q := fun k => if k = g then (p i+p j)/2 else p k
  have leq k : q k ≤ p k := by by_cases e : k = g <;> simp [q, e]; linarith
  have conc : RankConcave q := by
    intro a b c hab hbc
    by_cases e : b = g
    · subst b
      have ea : a = i := Fin.ext (by omega)
      have ec : c = j := Fin.ext (by omega)
      subst a; subst c
      have hg : q g = (p i+p j)/2 := by simp [q]
      linarith [leq i, leq j]
    · have hb : q b = p b := by simp [q, e]
      linarith [leq a, leq c, h.concave a b c hab hbc]
  have bound := h.least q conc (fun k hk => by
    have ne : k ≠ g := fun e => hmem (e ▸ hk)
    simpa [q, ne] using h.majorizes k hk) g
  simp [q] at bound
  linarith

theorem vertex_isolation {S : Set (Ranks δ)} {d pW pU : Ranks δ → ℝ} (hw : PolygonHull S d pW)
    {η : ℝ} (bounds : ∀ k, pW k ≤ pU k ∧ pU k ≤ pW k + η) {i g j : Ranks δ}
    (hl : i.val+1=g.val) (hr : g.val+1=j.val) (jump : 2 * pU g - pU i - pU j > 2*η) :
    2*pW g > pU i + pU j ∧ g ∈ S := by
  have hc : pU i + pU j < 2*pW g := by linarith [(bounds g).2]
  exact ⟨hc, corner_mem hw hl hr (by linarith [(bounds i).1, (bounds j).1])⟩
end Polygon

section Ramification
variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

abbrev primeTimesModule (I : Ideal R) := I • (⊤ : Submodule R M)

theorem quotient_scalar_eq {I : Ideal R} {a b : R} (h : a-b ∈ I) (x : M) :
    (primeTimesModule (M := M) I).mkQ (a • x) = (primeTimesModule I).mkQ (b • x) := by
  apply (Submodule.Quotient.eq _).2
  rw [← sub_smul]
  exact Submodule.smul_mem_smul h (Submodule.mem_top : x ∈ (⊤ : Submodule R M))

theorem ramified_prime_subspace_invariant (ζ : R) (I : Ideal R) (hI : 1-ζ ∈ I)
    (S : AddSubgroup (M ⧸ primeTimesModule (M := M) I)) {x : M} (hx : (primeTimesModule I).mkQ x ∈ S) :
    (primeTimesModule I).mkQ (ζ • x) ∈ S := by
  have h := quotient_scalar_eq hI x
  simpa only [one_smul] using h ▸ (show (primeTimesModule I).mkQ (1 • x) ∈ S by simpa using hx)

/-- Scalar closure of the additive preimage uses only the two residue classes. -/
def ramifiedPreimage (I : Ideal R) (e : R ⧸ I ≃+* ZMod 2)
    (S : AddSubgroup (M ⧸ primeTimesModule (M := M) I)) : Submodule R M where
  carrier := {x | (primeTimesModule I).mkQ x ∈ S}
  add_mem' := fun hx hy => by simpa using S.add_mem hx hy
  zero_mem' := by simp
  smul_mem' a x hx := by
    have two : ∀ z : ZMod 2, z = 0 ∨ z = 1 := by decide +kernel
    rcases two (e (Ideal.Quotient.mk I a)) with h | h
    · have ha : a ∈ I := Ideal.Quotient.eq_zero_iff_mem.mp (e.injective (by simpa using h))
      have hh := quotient_scalar_eq (b := 0) (by simpa using ha : a - 0 ∈ I) x
      change (primeTimesModule I).mkQ (a • x) ∈ S
      simp [hh]
    · have ha : a - 1 ∈ I := Ideal.Quotient.eq_zero_iff_mem.mp (by apply e.injective; simp [h])
      have hh := quotient_scalar_eq ha x
      change (primeTimesModule I).mkQ (a • x) ∈ S
      simpa [hh] using hx

theorem ramified_modification_eq (I : Ideal R) (W : Submodule R M) :
    (W.map (primeTimesModule I).mkQ).comap (primeTimesModule I).mkQ = W ⊔ primeTimesModule I := by
  rw [Submodule.comap_map_eq, Submodule.ker_mkQ]

/-- Rank of a filtration step after restriction from a quadratic field extension. -/
theorem module_filtration_even_ranks (F K W : Type*) [Field F] [Field K] [Algebra F K]
    [AddCommGroup W] [Module K W] [Module F W] [IsScalarTower F K W]
    (degree : Module.finrank F K = 2) : Even (Module.finrank F W) := by
  rw [← Module.finrank_mul_finrank F K W, degree]
  exact even_two_mul _

abbrev ResiduePair := ZMod 2 × ZMod 2

def residueLine (v : ResiduePair) : Set ResiduePair := {x | x = 0 ∨ x = v}

theorem three_residue_lines (S : AddSubgroup ResiduePair) (hn : S ≠ ⊥) (hp : S ≠ ⊤) :
    (S : Set ResiduePair) = residueLine (1,0) ∨ (S : Set ResiduePair) = residueLine (0,1) ∨
    (S : Set ResiduePair) = residueLine (1,1) := by
  let a : ResiduePair := (1,0)
  let b : ResiduePair := (0,1)
  let c : ResiduePair := (1,1)
  have allv : ∀ z : ResiduePair, z = 0 ∨ z = a ∨ z = b ∨ z = c := by decide +kernel
  have anyv : a ∈ S ∨ b ∈ S ∨ c ∈ S := by
    by_contra! none
    apply hn
    apply le_antisymm _ bot_le
    intro z hz
    rcases allv z with e|e|e|e <;> subst z <;> simp_all
  have allmem (ha : a ∈ S) (hb : b ∈ S) (hc : c ∈ S) : False := by
    apply hp
    apply le_antisymm le_top
    intro z _
    rcases allv z with e|e|e|e <;> subst z <;> simp_all
  have ab : ¬(a ∈ S ∧ b ∈ S) := fun h => allmem h.1 h.2 ((show a+b=c by decide +kernel) ▸ S.add_mem h.1 h.2)
  have bc : ¬(b ∈ S ∧ c ∈ S) := fun h => allmem ((show b+c=a by decide +kernel) ▸ S.add_mem h.1 h.2) h.1 h.2
  have ac : ¬(a ∈ S ∧ c ∈ S) := fun h => allmem h.1 ((show a+c=b by decide +kernel) ▸ S.add_mem h.1 h.2) h.2
  have distinct : a ≠ 0 ∧ b ≠ 0 ∧ c ≠ 0 ∧ a ≠ b ∧ a ≠ c ∧ b ≠ c := by decide +kernel
  change (S : Set _) = residueLine a ∨ (S : Set _) = residueLine b ∨ (S : Set _) = residueLine c
  rcases anyv with h|h|h
  · left; ext z; rcases allv z with e|e|e|e <;> subst z <;> simp_all [residueLine,eq_comm]
  · right; left; ext z; rcases allv z with e|e|e|e <;> subst z <;> simp_all [residueLine,eq_comm]
  · right; right; ext z; rcases allv z with e|e|e|e <;> subst z <;> simp_all [residueLine,eq_comm]

/-- Gaussian Pascal recurrence with q = 2. -/
def gaussianTwo : ℕ → ℕ → ℕ
  | 0, d => if d = 0 then 1 else 0
  | _+1, 0 => 1
  | n+1, d+1 => 2^(d+1) * gaussianTwo n (d+1) + gaussianTwo n d

def properSubspaceCount (k : ℕ) := ∑ d ∈ range (k-1), gaussianTwo k (d+1)

theorem ramified_subspace_counts : properSubspaceCount 2 = 3 ∧ properSubspaceCount 4 = 65 ∧
    properSubspaceCount 5 = 372 ∧ properSubspaceCount 10 = 229755603 := by decide +kernel
theorem rank_five_reduction_factor : (properSubspaceCount 10 : ℚ) / properSubspaceCount 5 =
    76585201 / 124 := by decide +kernel
end Ramification
end DeGalaxify
