module
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.FieldSimp

@[expose] public section

open Matrix Finset
open scoped BigOperators ComplexOrder

namespace DeGalaxify

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable def quad (B : Matrix ι ι ℝ) (y : ι → ℝ) : ℝ := y ⬝ᵥ B *ᵥ y

omit [DecidableEq ι] in
theorem quad_sum (B : Matrix ι ι ℝ) (y : ι → ℝ) :
    quad B y = ∑ i, ∑ j, B i j * y i * y j := by
  simp only [quad, dotProduct, mulVec, Finset.mul_sum]
  congr 1
  ext i
  congr 1
  ext j
  ring

/-- Off-diagonal part with a zero on every diagonal entry. -/
def off {α : Type*} [Zero α] (B : Matrix ι ι α) (i j : ι) : α :=
  if i = j then 0 else B i j

def radius {α : Type*} [AddCommGroup α] [LinearOrder α] (B : Matrix ι ι α) (i : ι) : α :=
  ∑ j, |off B i j|

noncomputable def pairSign (b : ℝ) : ℝ := if 0 ≤ b then 1 else -1

theorem pair_square (b u v : ℝ) :
    |b| * (u + pairSign b * v)^2 = |b| * u^2 + 2 * (b*u*v) + |b| * v^2 := by
  by_cases h : 0 ≤ b
  · simp [abs_of_nonneg h, pairSign, h]; ring
  · simp [abs_of_neg (lt_of_not_ge h), pairSign, h]; ring

/-- The two ordered copies of each edge contribute one square. -/
theorem diagDom_sos (B : Matrix ι ι ℝ) (hB : B.IsSymm) (y : ι → ℝ) :
    quad B y = (∑ i, (B i i - radius B i) * y i ^ 2) +
      (∑ i, ∑ j, |off B i j| * (y i + pairSign (off B i j) * y j)^2) / 2 := by
  classical
  have hs (i j : ι) : off B j i = off B i j := by
    by_cases h : i = j
    · subst j; rfl
    · simp [off, h, Ne.symm h, hB.apply i j]
  have swap : (∑ i, ∑ j, |off B i j| * y j ^ 2) = ∑ i, radius B i * y i ^ 2 := by
    rw [Finset.sum_comm]
    simp only [radius, Finset.sum_mul]
    exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by rw [hs i j]))
  have splitRow (i : ι) : (∑ j, B i j * y i * y j) =
      B i i * y i ^ 2 + ∑ j, off B i j * y i * y j := by
    calc
      _ = ∑ j, ((if i = j then B i i * y i ^ 2 else 0) + off B i j * y i * y j) := by
        apply Finset.sum_congr rfl; intro j _; by_cases h : i = j
        · subst j; simp [off, pow_two, mul_assoc]
        · simp [off, h]
      _ = _ := by simp [Finset.sum_add_distrib]
  rw [quad_sum]
  simp_rw [splitRow, pair_square, sub_mul]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [swap]
  simp only [radius, Finset.sum_mul]
  ring

theorem edge_nonneg (B : Matrix ι ι ℝ) (y : ι → ℝ) :
    0 ≤ (∑ i, ∑ j, |off B i j| * (y i + pairSign (off B i j) * y j)^2) / 2 := by
  positivity

theorem posSemidef_of_diagDom {B : Matrix ι ι ℝ} (hB : B.IsSymm)
    (h : ∀ i, radius B i ≤ B i i) : B.PosSemidef := by
  apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (isHermitian_iff_isSymm.mpr hB)
  intro y
  rw [star_trivial, ← quad, diagDom_sos B hB]
  exact add_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (sub_nonneg.mpr (h i)) (sq_nonneg _))
    (edge_nonneg _ _)

theorem posDef_of_strictDiagDom {B : Matrix ι ι ℝ} (hB : B.IsSymm)
    (h : ∀ i, radius B i < B i i) : B.PosDef := by
  apply Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_iff_isSymm.mpr hB)
  intro y hy
  rw [star_trivial, ← quad, diagDom_sos B hB]
  obtain ⟨j, hj⟩ : ∃ j, y j ≠ 0 := by simpa [funext_iff] using hy
  apply add_pos_of_pos_of_nonneg _ (edge_nonneg _ _)
  exact Finset.sum_pos' (fun i _ => mul_nonneg (sub_pos.mpr (h i)).le (sq_nonneg _))
    ⟨j, mem_univ _, mul_pos (sub_pos.mpr (h j)) (sq_pos_of_ne_zero hj)⟩

section Congruence
variable {d : ℕ}

abbrev realInt (M : Matrix (Fin d) (Fin d) ℤ) := (Int.castRingHom ℝ).mapMatrix M
noncomputable abbrev realRat (A : Matrix (Fin d) (Fin d) ℚ) := (Rat.castHom ℝ).mapMatrix A

def congruence (M Z : Matrix (Fin d) (Fin d) ℤ) := M * Z * Mᵀ

theorem radius_cast (Z : Matrix (Fin d) (Fin d) ℤ) (i : Fin d) :
    radius (realInt Z) i = ((radius Z i : ℤ) : ℝ) := by
  simp only [radius, Int.cast_sum]; apply Finset.sum_congr rfl; intro j _
  by_cases h : i = j <;> simp [off, h, RingHom.mapMatrix_apply]

theorem lower_isUnit {M : Matrix (Fin d) (Fin d) ℤ} (ht : M.IsLowerTriangular)
    (hd : ∀ i, 0 < M i i) : IsUnit (realInt M) := by
  rw [Matrix.isUnit_iff_isUnit_det, ← RingHom.map_det, Matrix.det_of_isLowerTriangular M ht]
  apply isUnit_iff_ne_zero.mpr
  change ((∏ i, M i i : ℤ) : ℝ) ≠ 0
  exact_mod_cast (Finset.prod_pos (s := Finset.univ) (fun i _ => hd i)).ne'

theorem scaled_congruence {A : Matrix (Fin d) (Fin d) ℚ} {D : ℚ}
    {M Z : Matrix (Fin d) (Fin d) ℤ} (hz : Z.map ((↑) : ℤ → ℚ) = D • A) :
    realInt (congruence M Z) = realInt M * ((D : ℝ) • realRat A) * star (realInt M) := by
  have hs : realInt Z = (D : ℝ) • realRat A := by
    ext i j
    have e := congrFun (congrFun hz i) j
    change (Z i j : ℚ) = D * A i j at e
    change (Z i j : ℝ) = (D : ℝ) * (A i j : ℝ)
    exact_mod_cast e
  simp only [congruence, map_mul, hs, Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial]
  rfl

theorem real_congruence_symm {A : Matrix (Fin d) (Fin d) ℚ} {D : ℚ}
    {M Z : Matrix (Fin d) (Fin d) ℤ} (hA : A.IsSymm) (hz : Z.map ((↑) : ℤ → ℚ) = D • A) :
    (realInt (congruence M Z)).IsSymm := by
  rw [scaled_congruence hz, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
  have h : (realRat A).IsSymm := hA.map _
  change _ᵀ = _
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_smul, h.eq, mul_assoc]

/-- Exact integer row-congruence certificate for a rational matrix. -/
theorem fast_exact_pd_sound {A : Matrix (Fin d) (Fin d) ℚ} {D : ℚ}
    {M Z : Matrix (Fin d) (Fin d) ℤ} (hA : A.IsSymm) (hD : 0 < D)
    (hz : Z.map ((↑) : ℤ → ℚ) = D • A) (ht : M.IsLowerTriangular) (hd : ∀ i, 0 < M i i)
    (h : ∀ i, radius (congruence M Z) i < congruence M Z i i) : (realRat A).PosDef := by
  have hh := posDef_of_strictDiagDom (real_congruence_symm (M := M) hA hz) (fun i => by
    rw [radius_cast]; change ((radius (congruence M Z) i : ℤ) : ℝ) < (congruence M Z i i : ℝ); exact_mod_cast h i)
  rw [scaled_congruence hz, (lower_isUnit ht hd).posDef_star_right_conjugate_iff] at hh
  have hp : 0 < (D : ℝ) := by exact_mod_cast hD
  simpa [smul_smul, hp.ne'] using hh.smul (inv_pos.mpr hp)

theorem fast_exact_psd_sound {A : Matrix (Fin d) (Fin d) ℚ} {D : ℚ}
    {M Z : Matrix (Fin d) (Fin d) ℤ} (hA : A.IsSymm) (hD : 0 < D)
    (hz : Z.map ((↑) : ℤ → ℚ) = D • A) (ht : M.IsLowerTriangular) (hd : ∀ i, 0 < M i i)
    (h : ∀ i, radius (congruence M Z) i ≤ congruence M Z i i) : (realRat A).PosSemidef := by
  have hh := posSemidef_of_diagDom (real_congruence_symm (M := M) hA hz) (fun i => by
    rw [radius_cast]; change ((radius (congruence M Z) i : ℤ) : ℝ) ≤ (congruence M Z i i : ℝ); exact_mod_cast h i)
  rw [scaled_congruence hz, (lower_isUnit ht hd).posSemidef_star_right_conjugate_iff] at hh
  have hp : 0 < (D : ℝ) := by exact_mod_cast hD
  simpa [smul_smul, hp.ne'] using hh.smul (inv_pos.mpr hp).le
end Congruence

section Trace
variable {N r : ℕ}

noncomputable def placeMap (θ : Matrix (Fin N) (Fin N) ℝ) (v : Fin N) :
    Matrix (Fin r) (Fin r × Fin N) ℝ := fun a j => if a = j.1 then θ v j.2 else 0

noncomputable def traceForm (θ : Matrix (Fin N) (Fin N) ℝ)
    (F : Fin N → Matrix (Fin r) (Fin r) ℝ) : Matrix (Fin r × Fin N) (Fin r × Fin N) ℝ :=
  (N : ℝ)⁻¹ • ∑ v, (placeMap θ v)ᵀ * F v * placeMap θ v

theorem traceForm_entry (θ : Matrix (Fin N) (Fin N) ℝ) (F : Fin N → Matrix (Fin r) (Fin r) ℝ)
    (a b : Fin r) (j l : Fin N) : traceForm θ F (a,j) (b,l) =
    (N : ℝ)⁻¹ * ∑ v, θ v j * θ v l * F v a b := by
  simp [traceForm, Matrix.sum_apply, Matrix.mul_apply, placeMap, mul_ite, mul_comm,
    mul_left_comm]

theorem placeMap_apply (θ : Matrix (Fin N) (Fin N) ℝ) (v : Fin N) (x : Fin r × Fin N → ℝ)
    (a : Fin r) : (placeMap θ v *ᵥ x) a = (θ *ᵥ (fun j => x (a,j))) v := by
  simp [Matrix.mulVec, dotProduct, placeMap, Fintype.sum_prod_type_right, ite_mul]

theorem traceForm_quad (θ : Matrix (Fin N) (Fin N) ℝ) (F : Fin N → Matrix (Fin r) (Fin r) ℝ)
    (x : Fin r × Fin N → ℝ) : quad (traceForm θ F) x =
    (N : ℝ)⁻¹ * ∑ v, quad (F v) (placeMap θ v *ᵥ x) := by
  simp only [quad, traceForm, smul_mulVec, Matrix.sum_mulVec, dotProduct_smul, dotProduct_sum,
    smul_eq_mul, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec x, Matrix.vecMul_transpose]

theorem traceForm_symm (θ : Matrix (Fin N) (Fin N) ℝ) {F : Fin N → Matrix (Fin r) (Fin r) ℝ}
    (hf : ∀ v, (F v).IsSymm) : (traceForm θ F).IsSymm := by
  apply Matrix.IsSymm.ext; rintro ⟨a,j⟩ ⟨b,l⟩
  simp only [traceForm_entry]; congr 1; apply Finset.sum_congr rfl; intro v _
  rw [(hf v).apply a b, mul_comm (θ v l) (θ v j)]

theorem liftPlace {θ : Matrix (Fin N) (Fin N) ℝ} (hθ : IsUnit θ)
    (v : Fin N) (y : Fin r → ℝ) : ∃ x : Fin r × Fin N → ℝ,
    ∀ w, placeMap θ w *ᵥ x = if w = v then y else 0 := by
  choose f hf using fun a => (Matrix.mulVec_surjective_iff_isUnit.mpr hθ)
    (fun w => if w = v then y a else 0)
  refine ⟨fun i => f i.1 i.2, fun w => ?_⟩
  ext a
  rw [placeMap_apply]
  simpa only [ite_apply, Pi.zero_apply] using congrFun (hf a) w

theorem all_places_zero {θ : Matrix (Fin N) (Fin N) ℝ} (hθ : IsUnit θ)
    (x : Fin r × Fin N → ℝ) (h : ∀ v, placeMap θ v *ᵥ x = 0) : x = 0 := by
  funext ⟨a,j⟩
  have hh : θ *ᵥ (fun l => x (a,l)) = θ *ᵥ 0 := by
    funext v
    simpa [← placeMap_apply] using congrFun (h v) a
  exact congrFun (Matrix.mulVec_injective_of_isUnit hθ hh) j

theorem traceForm_posSemidef_iff {θ : Matrix (Fin N) (Fin N) ℝ} (hN : 0 < N) (hθ : IsUnit θ)
    {F : Fin N → Matrix (Fin r) (Fin r) ℝ} (hf : ∀ v, (F v).IsSymm) :
    (traceForm θ F).PosSemidef ↔ ∀ v, (F v).PosSemidef := by
  have hn : 0 < (N : ℝ)⁻¹ := by positivity
  constructor
  · intro h v
    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (isHermitian_iff_isSymm.mpr (hf v))
    intro y
    obtain ⟨x,hx⟩ := liftPlace hθ v y
    have hh := h.dotProduct_mulVec_nonneg x
    rw [star_trivial, ← quad, traceForm_quad] at hh
    simp [hx, apply_ite, quad] at hh
    simpa using nonneg_of_mul_nonneg_right hh hn
  · intro h
    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (isHermitian_iff_isSymm.mpr (traceForm_symm θ hf))
    intro x
    rw [star_trivial, ← quad, traceForm_quad]
    apply mul_nonneg hn.le (Finset.sum_nonneg ?_)
    intro v _
    simpa [quad] using (h v).dotProduct_mulVec_nonneg (placeMap θ v *ᵥ x)

theorem traceForm_posDef_iff {θ : Matrix (Fin N) (Fin N) ℝ} (hN : 0 < N) (hθ : IsUnit θ)
    {F : Fin N → Matrix (Fin r) (Fin r) ℝ} (hf : ∀ v, (F v).IsSymm) :
    (traceForm θ F).PosDef ↔ ∀ v, (F v).PosDef := by
  have hn : 0 < (N : ℝ)⁻¹ := by positivity
  constructor
  · intro h v
    apply Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_iff_isSymm.mpr (hf v))
    intro y hy
    obtain ⟨x,hx⟩ := liftPlace hθ v y
    have hnz : x ≠ 0 := by rintro rfl; exact hy (by simpa using (hx v).symm)
    have hh := h.dotProduct_mulVec_pos hnz
    rw [star_trivial, ← quad, traceForm_quad] at hh
    simp [hx, apply_ite, quad] at hh
    simpa using pos_of_mul_pos_right hh hn.le
  · intro h
    apply Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_iff_isSymm.mpr (traceForm_symm θ hf))
    intro x hx
    obtain ⟨j,hj⟩ : ∃ j, placeMap θ j *ᵥ x ≠ 0 := by
      by_contra! hz; exact hx (all_places_zero hθ x hz)
    rw [star_trivial, ← quad, traceForm_quad]
    apply mul_pos hn
    exact Finset.sum_pos' (fun v _ => by simpa [quad] using
      (h v).posSemidef.dotProduct_mulVec_nonneg (placeMap θ v *ᵥ x))
      ⟨j, mem_univ _, by simpa [quad] using (h j).dotProduct_mulVec_pos hj⟩
end Trace

end DeGalaxify
