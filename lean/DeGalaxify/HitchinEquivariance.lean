module
public import DeGalaxify.ExteriorSlopes
public import Mathlib.LinearAlgebra.ExteriorPower.Basis
public import Mathlib.LinearAlgebra.Matrix.Transvection

@[expose] public section
open Matrix Finset Module
open scoped BigOperators
namespace DeGalaxify
set_option Elab.async false

/-- The lexicographic exterior basis used for Hitchin coordinates. -/
def triples : Fin 20 → Fin 3 → Fin 6 :=
  ![![0, 1, 2], ![0, 1, 3], ![0, 1, 4], ![0, 1, 5], ![0, 2, 3], ![0, 2, 4], ![0, 2, 5], ![0, 3, 4], ![0, 3, 5], ![0, 4, 5], ![1, 2, 3], ![1, 2, 4], ![1, 2, 5], ![1, 3, 4], ![1, 3, 5], ![1, 4, 5], ![2, 3, 4], ![2, 3, 5], ![2, 4, 5], ![3, 4, 5]]

theorem triples_increasing : ∀ i, StrictMono (triples i) := by
  change ∀ i (a b : Fin 3), a < b → triples i a < triples i b
  decide +kernel

def tripleEmbedding (i : Fin 20) := OrderEmbedding.ofStrictMono (triples i) (triples_increasing i)

noncomputable def tripleEquiv : Fin 20 ≃ Set.powersetCard (Fin 6) 3 :=
  Equiv.ofBijective (fun t => Set.powersetCard.ofFinEmbEquiv (tripleEmbedding t)) (by
    apply (Fintype.bijective_iff_injective_and_card _).mpr
    constructor
    · intro i j h
      have e := Set.powersetCard.ofFinEmbEquiv.injective h
      have inj : ∀ i j, triples i = triples j → i = j := by decide +kernel
      exact inj i j (congrArg DFunLike.coe e)
    · rw [← Nat.card_eq_fintype_card, ← Nat.card_eq_fintype_card, Set.powersetCard.card, Nat.card_fin, Nat.card_fin]; decide +kernel)

theorem sortedTriple (i : Fin 20) : Set.powersetCard.ofFinEmbEquiv.symm (tripleEquiv i) =
    tripleEmbedding i := Set.powersetCard.ofFinEmbEquiv.symm_apply_apply _

/-- Three-by-three determinant with the usual row and column orders. -/
def det₃ {R : Type*} [Add R] [Sub R] [Mul R] (A : Matrix (Fin 3) (Fin 3) R) :=
  A 0 0 * A 1 1 * A 2 2 - A 0 0 * A 1 2 * A 2 1 - A 0 1 * A 1 0 * A 2 2 +
  A 0 1 * A 1 2 * A 2 0 + A 0 2 * A 1 0 * A 2 1 - A 0 2 * A 1 1 * A 2 0

def wedge₃ {R : Type*} [CommRing R] (L : Matrix (Fin 6) (Fin 6) R) : Matrix (Fin 20) (Fin 20) R :=
  fun s t => det₃ (L.submatrix (triples s) (triples t))

noncomputable abbrev std := Pi.basisFun ℝ (Fin 6)
noncomputable abbrev wedgeBasis := std.exteriorPower 3

theorem wedge₃_toMatrix (L : Matrix (Fin 6) (Fin 6) ℝ) : wedge₃ L =
    ((exteriorPower.map 3 L.toLin').toMatrix wedgeBasis wedgeBasis).submatrix tripleEquiv tripleEquiv := by
  ext s t
  rw [Matrix.submatrix_apply, LinearMap.toMatrix_apply, exteriorPower.basis_apply,
    exteriorPower.map_apply_ιMulti_family, exteriorPower.basis_repr_apply, exteriorPower.ιMulti_family,
    exteriorPower.ιMultiDual_apply_ιMulti, sortedTriple, sortedTriple]
  change det₃ _ = _
  rw [show det₃ (L.submatrix (triples s) (triples t)) = (L.submatrix (triples s) (triples t)).det by rw [Matrix.det_fin_three]; rfl, ← Matrix.det_transpose]
  congr 1; ext i j
  simp [tripleEmbedding, Matrix.toLin'_apply, Basis.coord_apply, Pi.basisFun_apply, std]

theorem wedge₃_mul (A B : Matrix (Fin 6) (Fin 6) ℝ) : wedge₃ (A*B) = wedge₃ A * wedge₃ B := by
  simp only [wedge₃_toMatrix, Matrix.toLin'_mul, exteriorPower.map_comp, LinearMap.toMatrix_comp wedgeBasis wedgeBasis wedgeBasis,
    Matrix.submatrix_mul_equiv]

theorem det₃_cast (A : Matrix (Fin 3) (Fin 3) ℤ) :
    ((det₃ A : ℤ) : ℝ) = det₃ (A.map ((↑) : ℤ → ℝ)) := by simp [det₃, Matrix.map_apply]

theorem det₃_diagonal_rows (d : Fin 3 → ℝ) (X : Matrix (Fin 3) (Fin 3) ℝ) :
    det₃ (fun i j => d i * X i j) = (d 0 * d 1 * d 2) * det₃ X := by simp [det₃]; ring

theorem wedge_one_int : wedge₃ (1 : Matrix (Fin 6) (Fin 6) ℤ) = 1 := by decide +kernel

theorem minor_one (s t : Fin 20) :
    det₃ ((1 : Matrix (Fin 6) (Fin 6) ℝ).submatrix (triples s) (triples t)) =
        (1 : Matrix (Fin 20) (Fin 20) ℝ) s t := by
  have e := congrFun (congrFun wedge_one_int s) t
  change det₃ _ = _ at e
  have h := congrArg ((↑) : ℤ → ℝ) e
  rw [det₃_cast] at h
  simpa [Matrix.one_apply, Matrix.map, Matrix.submatrix, apply_ite] using h

def diagWeight (d : Fin 6 → ℝ) (s : Fin 20) := d (triples s 0) * d (triples s 1) * d (triples s 2)

theorem wedge_diagonal (d : Fin 6 → ℝ) : wedge₃ (Matrix.diagonal d) = Matrix.diagonal (diagWeight d) := by
  ext s t
  have e : ((Matrix.diagonal d).submatrix (triples s) (triples t)) =
      fun i j => d (triples s i) * (1 : Matrix (Fin 6) (Fin 6) ℝ) (triples s i) (triples t j) := by
    ext i j; simp [Matrix.diagonal_apply, Matrix.one_apply, mul_ite]
  change det₃ _ = _
  rw [e]
  trans (d (triples s 0)*d (triples s 1)*d (triples s 2)) *
      det₃ ((1 : Matrix (Fin 6) (Fin 6) ℝ).submatrix (triples s) (triples t))
  · exact det₃_diagonal_rows (fun i => d (triples s i)) _
  change diagWeight d s * det₃ ((1 : Matrix (Fin 6) (Fin 6) ℝ).submatrix (triples s) (triples t)) = _
  rw [minor_one]; simp [Matrix.one_apply, Matrix.diagonal_apply, mul_ite]

theorem det₃_rankOne (X : Matrix (Fin 3) (Fin 3) ℝ) (u v : Fin 3 → ℝ) (c : ℝ) :
    det₃ (fun i j => X i j + c * u i * v j) = det₃ X +
      c * (det₃ (fun i j => X i j + u i * v j) - det₃ X) := by unfold det₃; ring

/-- The new minor replaces row i by row j. Sorting its triple determines the sign. -/
def shearEntry : Fin 6 → Fin 6 → Fin 20 → ℤ × Fin 20 :=
  ![![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (1, 10), (1, 11), (1, 12), (1, 13), (1, 14), (1, 15), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (-1, 10), (-1, 11), (-1, 12), (0, 0), (0, 0), (0, 0), (1, 16), (1, 17), (1, 18), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(1, 10), (0, 0), (-1, 13), (-1, 14), (0, 0), (-1, 16), (-1, 17), (0, 0), (0, 0), (1, 19), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(1, 11), (1, 13), (0, 0), (-1, 15), (1, 16), (0, 0), (-1, 18), (0, 0), (-1, 19), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(1, 12), (1, 14), (1, 15), (0, 0), (1, 17), (1, 18), (0, 0), (1, 19), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]],
    ![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (1, 4), (1, 5), (1, 6), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 16), (1, 17), (1, 18), (0, 0), (0, 0), (0, 0), (0, 0)], ![(-1, 4), (0, 0), (1, 7), (1, 8), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 16), (-1, 17), (0, 0), (0, 0), (1, 19), (0, 0), (0, 0), (0, 0), (0, 0)], ![(-1, 5), (-1, 7), (0, 0), (1, 9), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 16), (0, 0), (-1, 18), (0, 0), (-1, 19), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(-1, 6), (-1, 8), (-1, 9), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 17), (1, 18), (0, 0), (1, 19), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]],
    ![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 1), (-1, 2), (-1, 3), (0, 0), (0, 0), (0, 0), (1, 7), (1, 8), (1, 9), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (1, 1), (1, 2), (1, 3), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 13), (1, 14), (1, 15), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(1, 1), (0, 0), (0, 0), (0, 0), (0, 0), (1, 7), (1, 8), (0, 0), (0, 0), (0, 0), (0, 0), (1, 13), (1, 14), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 19), (0, 0)], ![(1, 2), (0, 0), (0, 0), (0, 0), (-1, 7), (0, 0), (1, 9), (0, 0), (0, 0), (0, 0), (-1, 13), (0, 0), (1, 15), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 19), (0, 0), (0, 0)], ![(1, 3), (0, 0), (0, 0), (0, 0), (-1, 8), (-1, 9), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 14), (-1, 15), (0, 0), (0, 0), (0, 0), (0, 0), (1, 19), (0, 0), (0, 0), (0, 0)]],
    ![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 0), (0, 0), (0, 0), (-1, 2), (-1, 3), (0, 0), (-1, 5), (-1, 6), (0, 0), (1, 9)], ![(0, 0), (0, 0), (0, 0), (0, 0), (-1, 0), (0, 0), (0, 0), (1, 2), (1, 3), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 11), (-1, 12), (0, 0), (1, 15)], ![(0, 0), (1, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 5), (1, 6), (0, 0), (0, 0), (0, 0), (0, 0), (1, 11), (1, 12), (0, 0), (0, 0), (0, 0), (0, 0), (1, 18)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (1, 2), (0, 0), (0, 0), (1, 5), (0, 0), (0, 0), (0, 0), (1, 9), (0, 0), (1, 11), (0, 0), (0, 0), (0, 0), (1, 15), (0, 0), (0, 0), (1, 18), (0, 0), (0, 0)], ![(0, 0), (1, 3), (0, 0), (0, 0), (1, 6), (0, 0), (0, 0), (-1, 9), (0, 0), (0, 0), (1, 12), (0, 0), (0, 0), (-1, 15), (0, 0), (0, 0), (-1, 18), (0, 0), (0, 0), (0, 0)]],
    ![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 0), (0, 0), (1, 1), (0, 0), (-1, 3), (1, 4), (0, 0), (-1, 6), (-1, 8)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 0), (0, 0), (-1, 1), (0, 0), (1, 3), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 10), (0, 0), (-1, 12), (-1, 14)], ![(0, 0), (0, 0), (1, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 4), (0, 0), (1, 6), (0, 0), (0, 0), (0, 0), (-1, 10), (0, 0), (1, 12), (0, 0), (0, 0), (0, 0), (-1, 17)], ![(0, 0), (0, 0), (1, 1), (0, 0), (0, 0), (1, 4), (0, 0), (0, 0), (0, 0), (1, 8), (0, 0), (1, 10), (0, 0), (0, 0), (0, 0), (1, 14), (0, 0), (0, 0), (1, 17), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], ![(0, 0), (0, 0), (1, 3), (0, 0), (0, 0), (1, 6), (0, 0), (1, 8), (0, 0), (0, 0), (0, 0), (1, 12), (0, 0), (1, 14), (0, 0), (0, 0), (1, 17), (0, 0), (0, 0), (0, 0)]],
    ![![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 0), (0, 0), (1, 1), (1, 2), (0, 0), (1, 4), (1, 5), (1, 7)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 0), (0, 0), (-1, 1), (-1, 2), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (1, 10), (1, 11), (1, 13)], ![(0, 0), (0, 0), (0, 0), (1, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 4), (-1, 5), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 10), (-1, 11), (0, 0), (0, 0), (0, 0), (1, 16)], ![(0, 0), (0, 0), (0, 0), (1, 1), (0, 0), (0, 0), (1, 4), (0, 0), (0, 0), (-1, 7), (0, 0), (0, 0), (1, 10), (0, 0), (0, 0), (-1, 13), (0, 0), (0, 0), (-1, 16), (0, 0)], ![(0, 0), (0, 0), (0, 0), (1, 2), (0, 0), (0, 0), (1, 5), (0, 0), (1, 7), (0, 0), (0, 0), (0, 0), (1, 11), (0, 0), (1, 13), (0, 0), (0, 0), (1, 16), (0, 0), (0, 0)], ![(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]]]


def shearInt (i j : Fin 6) : Matrix (Fin 20) (Fin 20) ℤ :=
  fun s t => if (shearEntry i j s).2 = t then (shearEntry i j s).1 else 0

-- A single reduction over all 14,400 minors retains a large kernel cache.
-- Check the six rows separately so each finite certificate can be released.
theorem wedge_shear_row0 (j : Fin 6) : (0 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 0 j (1:ℤ)) = 1 + shearInt 0 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_row1 (j : Fin 6) : (1 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 1 j (1:ℤ)) = 1 + shearInt 1 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_row2 (j : Fin 6) : (2 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 2 j (1:ℤ)) = 1 + shearInt 2 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_row3 (j : Fin 6) : (3 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 3 j (1:ℤ)) = 1 + shearInt 3 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_row4 (j : Fin 6) : (4 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 4 j (1:ℤ)) = 1 + shearInt 4 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_row5 (j : Fin 6) : (5 : Fin 6) ≠ j →
    wedge₃ (Matrix.transvection 5 j (1:ℤ)) = 1 + shearInt 5 j := by
  fin_cases j <;> decide +kernel

theorem wedge_shear_int (i j : Fin 6) (ne : i ≠ j) :
    wedge₃ (Matrix.transvection i j (1:ℤ)) = 1 + shearInt i j := by
  fin_cases i
  · exact wedge_shear_row0 j ne
  · exact wedge_shear_row1 j ne
  · exact wedge_shear_row2 j ne
  · exact wedge_shear_row3 j ne
  · exact wedge_shear_row4 j ne
  · exact wedge_shear_row5 j ne

theorem cast_transvection (i j : Fin 6) : ((Matrix.transvection i j (1:ℤ)).map ((↑) : ℤ → ℝ)) =
    Matrix.transvection i j 1 := by
  ext a b
  by_cases h₁ : i = a <;> by_cases h₂ : j = b <;> by_cases h₃ : a = b <;>
    simp_all [Matrix.transvection, Matrix.single, eq_comm]; norm_num

theorem wedge_unit_shear {i j : Fin 6} (ne : i ≠ j) (s t : Fin 20) :
    wedge₃ (Matrix.transvection i j (1:ℝ)) s t =
      (1: Matrix (Fin 20) (Fin 20) ℝ) s t + (shearInt i j s t : ℝ) := by
  have e := congrFun (congrFun (wedge_shear_int i j ne) s) t
  have h := congrArg ((↑) : ℤ → ℝ) e
  change ((det₃ _ : ℤ) : ℝ) = _ at h
  rw [det₃_cast] at h
  rw [← cast_transvection]
  simpa [wedge₃, Matrix.submatrix, Matrix.map, Matrix.one_apply, apply_ite] using h

theorem wedge_shear {i j : Fin 6} (ne : i ≠ j) (c : ℝ) (s t : Fin 20) :
    wedge₃ (Matrix.transvection i j c) s t =
      (1: Matrix (Fin 20) (Fin 20) ℝ) s t + c * (shearInt i j s t : ℝ) := by
  let X := (1: Matrix (Fin 6) (Fin 6) ℝ).submatrix (triples s) (triples t)
  let u := fun a => if triples s a = i then (1:ℝ) else 0
  let v := fun b => if j = triples t b then (1:ℝ) else 0
  have shape (z : ℝ) : (Matrix.transvection i j z).submatrix (triples s) (triples t) =
      fun a b => X a b + z * u a * v b := by
    ext a b
    by_cases h : triples s a = i <;> by_cases h' : j = triples t b <;>
      simp_all [X, u, v, Matrix.transvection, Matrix.single, Matrix.submatrix, eq_comm]
  have one := wedge_unit_shear ne s t
  change det₃ _ = _ at one ⊢
  rw [shape 1] at one
  simp only [one_mul] at one
  rw [shape c, det₃_rankOne, one, show det₃ X = _ from minor_one s t]
  ring

theorem shear_action {i j : Fin 6} (ne : i ≠ j) (c : ℝ) (w : Fin 20 → ℝ) :
    (wedge₃ (Matrix.transvection i j c)) *ᵥ w =
    fun s => w s + c * ((shearEntry i j s).1 : ℝ) * w (shearEntry i j s).2 := by
  funext s
  have h t : (shearInt i j s t : ℝ) =
      if (shearEntry i j s).2 = t then ((shearEntry i j s).1 : ℝ) else 0 := by
    split_ifs with e <;> simp [shearInt, e]
  simp [Matrix.mulVec, dotProduct, wedge_shear ne, Matrix.one_apply, h,
    add_mul, Finset.sum_add_distrib, mul_ite, ite_mul]

/-- A factored quartic expression for the scalar, over every coefficient ring. -/
def hitchinQuartic {R : Type*} [CommRing R] (w : Fin 20 → R) :=
  (w 0 * w 19 - w 1 * w 18 + w 2 * w 17 - w 3 * w 16 + w 4 * w 15 - w 5 * w 14 + w 6 * w 13 + w 7 * w 12 - w 8 * w 11 + w 9 * w 10)^2
  + 4 * (w 10 * w 15 - w 11 * w 14 + w 12 * w 13) * (- w 4 * w 9 + w 5 * w 8 - w 6 * w 7)
  + 4 * (w 10 * w 18 - w 11 * w 17 + w 12 * w 16) * (w 1 * w 9 - w 2 * w 8 + w 3 * w 7)
  + 4 * (w 10 * w 19 - w 13 * w 17 + w 14 * w 16) * (- w 0 * w 9 + w 2 * w 6 - w 3 * w 5)
  + 4 * (w 11 * w 19 - w 13 * w 18 + w 15 * w 16) * (w 0 * w 8 - w 1 * w 6 + w 3 * w 4)
  + 4 * (w 12 * w 19 - w 14 * w 18 + w 15 * w 17) * (- w 0 * w 7 + w 1 * w 5 - w 2 * w 4)

set_option maxHeartbeats 4000000
set_option maxRecDepth 4096

theorem hitchinLambda_quartic {R : Type*} [CommRing R] (w : Fin 20 → R) :
    hitchinLambda w = hitchinQuartic w := by
  rw [hitchinLambda, Matrix.mul_apply]
  norm_num [hitchinQuartic, Fin.sum_univ_succ, hitchinK]
  ring

theorem lambda_shear {i j : Fin 6} (ne : i ≠ j) (c : ℝ) (w : Fin 20 → ℝ) :
    hitchinLambda (wedge₃ (Matrix.transvection i j c) *ᵥ w) = hitchinLambda w := by
  rw [shear_action ne, hitchinLambda_quartic, hitchinLambda_quartic]
  fin_cases i <;> fin_cases j <;> first | exact (ne rfl).elim | (
    norm_num [hitchinQuartic, shearEntry]
    ring)

theorem lambda_diagonal (d : Fin 6 → ℝ) (w : Fin 20 → ℝ) :
    hitchinLambda (wedge₃ (Matrix.diagonal d) *ᵥ w) = (Matrix.diagonal d).det^2 * hitchinLambda w := by
  rw [wedge_diagonal, hitchinLambda_quartic, hitchinLambda_quartic, Matrix.det_diagonal]
  simp [hitchinQuartic, Matrix.mulVec_diagonal, diagWeight, triples, Fin.prod_univ_succ]
  ring

/-- Relative invariance of the Hitchin quartic for the actual third exterior power. -/
theorem hitchin_equivariance (L : Matrix (Fin 6) (Fin 6) ℝ) (w : Fin 20 → ℝ) :
    hitchinLambda (wedge₃ L *ᵥ w) = L.det ^ 2 * hitchinLambda w := by
  apply Matrix.diagonal_transvection_induction (fun M => ∀ z,
    hitchinLambda (wedge₃ M *ᵥ z) = M.det ^ 2 * hitchinLambda z) L _ _ _ w
  · exact fun d _ => lambda_diagonal d
  · intro t z
    change hitchinLambda (wedge₃ (Matrix.transvection t.i t.j t.c) *ᵥ z) = _
    simp [Matrix.TransvectionStruct.toMatrix, lambda_shear t.hij, Matrix.det_transvection_of_ne t.i t.j t.hij]
  · intro A B ha hb z
    rw [wedge₃_mul, ← Matrix.mulVec_mulVec, ha, hb, Matrix.det_mul]
    ring

theorem lambda_int_cast (w : Fin 20 → ℤ) :
    hitchinLambda (fun a => (w a : ℝ)) = (hitchinLambda w : ℤ) := by
  simp [hitchinLambda_quartic, hitchinQuartic]

/-- The metric norm for either open orbit satisfies the integral discriminant bound. -/
theorem hitchin_stable_metric (L : Matrix (Fin 6) (Fin 6) ℝ) (w : Fin 20 → ℤ)
    (nz : hitchinLambda w ≠ 0) :
    4 * (Lᵀ * L).det ≤ (threeNormSq (wedge₃ L *ᵥ (fun a => (w a : ℝ))))^2 := by
  have hi : (1:ℝ) ≤ |((hitchinLambda w : ℤ) : ℝ)| := by
    exact_mod_cast (show (1:ℤ) ≤ |hitchinLambda w| by have := abs_pos.mpr nz; omega)
  have h := hitchin_stable_bound (wedge₃ L *ᵥ (fun a => (w a : ℝ)))
  rw [hitchin_equivariance, lambda_int_cast, abs_mul, abs_of_nonneg (sq_nonneg _)] at h
  rw [Matrix.det_mul, Matrix.det_transpose]
  nlinarith [mul_le_mul_of_nonneg_left hi (sq_nonneg L.det)]

end DeGalaxify
