module
public import DeGalaxify.ArakelovPlucker
-- Serialize project elaboration to bound aggregate resident memory on the target Mac.
import DeGalaxify.Filtration
public import Mathlib.Algebra.QuadraticAlgebra.Basic
public import Mathlib.Tactic.FinCases

@[expose] public section
open Finset Matrix
open scoped BigOperators
namespace DeGalaxify

abbrev E₂ := QuadraticAlgebra ℚ 2 0
noncomputable def root₂ (v : Fin 2) : ℝ := if v = 0 then Real.sqrt 2 else -Real.sqrt 2
noncomputable def embedding₂ (v : Fin 2) : E₂ →ₐ[ℚ] ℝ :=
  QuadraticAlgebra.lift ⟨root₂ v, by
    have h := Real.mul_self_sqrt (by norm_num : (0:ℝ) ≤ 2)
    fin_cases v <;> norm_num [root₂, Algebra.smul_def, h]⟩

theorem embedding₂_apply (v : Fin 2) (x : E₂) : embedding₂ v x = x.re + x.im * root₂ v := by
  simp [embedding₂, QuadraticAlgebra.lift, Algebra.smul_def]

noncomputable def theta₂ : Matrix (Fin 2) (Fin 2) ℝ := fun v j => if j = 0 then 1 else root₂ v

theorem theta₂_unit : IsUnit theta₂ := by
  rw [Matrix.isUnit_iff_isUnit_det, isUnit_iff_ne_zero, Matrix.det_fin_two]
  norm_num [theta₂, root₂]; linarith [Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)]

variable {r : ℕ}
abbrev EMatrix (r : ℕ) := Matrix (Fin r) (Fin r) E₂
noncomputable def atPlace (F : EMatrix r) (v : Fin 2) := F.map (embedding₂ v)

/-- Rational normalized trace in the ordered basis `(1, √2)` of each component. -/
def rationalTrace (F : EMatrix r) : Matrix (Fin (r*2)) (Fin (r*2)) ℚ := fun i j =>
  let a := (finProdFinEquiv (m := r) (n := 2)).symm i
  let b := (finProdFinEquiv (m := r) (n := 2)).symm j
  let z := F a.1 b.1
  if a.2 = b.2 then (if a.2 = 0 then z.re else 2*z.re) else 2*z.im

theorem rationalTrace_eq (F : EMatrix r) : (realRat (rationalTrace F)).submatrix
    finProdFinEquiv finProdFinEquiv = traceForm theta₂ (atPlace F) := by
  ext ⟨a,j⟩ ⟨b,l⟩
  rw [traceForm_entry]
  simp only [Matrix.submatrix_apply, RingHom.mapMatrix_apply, Matrix.map_apply,
    rationalTrace, Equiv.symm_apply_apply, atPlace, embedding₂_apply]
  fin_cases j <;> fin_cases l <;> norm_num [Fin.sum_univ_two, theta₂, root₂] <;>
    ring_nf <;> norm_num

theorem quadratic_pd (F : EMatrix r) (hs : F.IsSymm) (hp : (realRat (rationalTrace F)).PosDef) :
    ∀ v, (atPlace F v).PosDef := by
  apply (traceForm_posDef_iff (by decide +kernel) theta₂_unit (fun v => hs.map (embedding₂ v))).mp
  change (traceForm theta₂ (atPlace F)).PosDef
  rw [← rationalTrace_eq]; exact hp.submatrix finProdFinEquiv.injective

theorem quadratic_psd (F : EMatrix r) (hs : F.IsSymm) (hp : (realRat (rationalTrace F)).PosSemidef) :
    ∀ v, (atPlace F v).PosSemidef := by
  apply (traceForm_posSemidef_iff (by decide +kernel) theta₂_unit (fun v => hs.map (embedding₂ v))).mp
  change (traceForm theta₂ (atPlace F)).PosSemidef
  rw [← rationalTrace_eq]; exact hp.submatrix _

theorem norm₂_product (x : E₂) : ∏ v : Fin 2, embedding₂ v x = (x.norm : ℝ) := by
  simp [Fin.prod_univ_two, embedding₂_apply, root₂, QuadraticAlgebra.norm_def]
  ring_nf; norm_num

theorem quadratic_totally_positive {x : E₂} (hr : 0 < x.re) (hn : 0 < x.norm) :
    ∀ v, 0 < embedding₂ v x := by
  have hp : 0 < embedding₂ 0 x * embedding₂ 1 x := by
    rw [← Fin.prod_univ_two (embedding₂ · x), norm₂_product]; exact_mod_cast hn
  have hs : 0 < embedding₂ 0 x + embedding₂ 1 x := by
    have hr' : 0 < (x.re : ℝ) := by exact_mod_cast hr
    norm_num [embedding₂_apply, root₂]; linarith
  rcases mul_pos_iff.mp hp with h | h
  · intro v; fin_cases v <;> tauto
  · linarith [h.1,h.2]

def fieldResidual (T Q phi : EMatrix r) (γ : E₂) := γ • T + Q - phi

theorem residual_atPlace (T Q phi : EMatrix r) (γ : E₂) (v : Fin 2) :
    atPlace (fieldResidual T Q phi γ) v = embedding₂ v γ • atPlace T v + atPlace Q v - atPlace phi v := by
  ext i j; simp [atPlace, fieldResidual, smul_eq_mul]

/-- The trace certificates check both real places of every matrix in this bundle. -/
noncomputable def fromQuadratic (T Q phi : EMatrix r) (γ : E₂) (hs : phi.IsSymm)
    (hd : (fieldResidual T Q phi γ).IsSymm) (hr : 0 < γ.re) (hn : 0 < γ.norm)
    (hp : (realRat (rationalTrace phi)).PosDef)
    (hc : (realRat (rationalTrace (fieldResidual T Q phi γ))).PosSemidef) : FieldPluckerCert 2 r where
  T := atPlace T
  Q := atPlace Q
  phi := atPlace phi
  gamma := fun v => embedding₂ v γ
  gamma_pos := quadratic_totally_positive hr hn
  phi_pos := quadratic_pd _ hs hp
  dominates v := by rw [← residual_atPlace]; exact quadratic_psd _ hd hc v
end DeGalaxify
