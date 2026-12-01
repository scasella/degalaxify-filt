module
public import DeGalaxify.ExteriorCharts

@[expose] public section
open Matrix Finset
namespace DeGalaxify

/-- Coordinates of v ∧ w, dualized against the oriented volume. Rows index complementary pairs. -/
def wedgeWithThree {S : Type*} [OfNat S 0] [Neg S] (w : Fin 20 → S) : Matrix (Fin 15) (Fin 6) S :=
  ![![0, 0, w 19, -w 18, w 17, -w 16],
    ![0, -w 19, 0, w 15, -w 14, w 13],
    ![0, w 18, -w 15, 0, w 12, -w 11],
    ![0, -w 17, w 14, -w 12, 0, w 10],
    ![0, w 16, -w 13, w 11, -w 10, 0],
    ![w 19, 0, 0, -w 9, w 8, -w 7],
    ![-w 18, 0, w 9, 0, -w 6, w 5],
    ![w 17, 0, -w 8, w 6, 0, -w 4],
    ![-w 16, 0, w 7, -w 5, w 4, 0],
    ![w 15, -w 9, 0, 0, w 3, -w 2],
    ![-w 14, w 8, 0, -w 3, 0, w 1],
    ![w 13, -w 7, 0, w 2, -w 1, 0],
    ![w 12, -w 6, w 3, 0, 0, -w 0],
    ![-w 11, w 5, -w 2, 0, w 0, 0],
    ![w 10, -w 4, w 1, -w 0, 0, 0]]

/-- Columns of the double contraction map, indexed by lexicographic pairs of covectors. -/
def contractTwice {S : Type*} [OfNat S 0] [Neg S] (w : Fin 20 → S) : Matrix (Fin 6) (Fin 15) S :=
  ![![0, 0, 0, 0, 0, w 0, w 1, w 2, w 3, w 4, w 5, w 6, w 7, w 8, w 9],
    ![0, -w 0, -w 1, -w 2, -w 3, 0, 0, 0, 0, w 10, w 11, w 12, w 13, w 14, w 15],
    ![w 0, 0, -w 4, -w 5, -w 6, 0, -w 10, -w 11, -w 12, 0, 0, 0, w 16, w 17, w 18],
    ![w 1, w 4, 0, -w 7, -w 8, w 10, 0, -w 13, -w 14, 0, -w 16, -w 17, 0, 0, w 19],
    ![w 2, w 5, w 7, 0, -w 9, w 11, w 13, 0, -w 15, w 16, 0, -w 18, 0, -w 19, 0],
    ![w 3, w 6, w 8, w 9, 0, w 12, w 14, w 15, 0, w 17, w 18, 0, w 19, 0, 0]]

def pair₆ : Fin 15 → Fin 2 → Fin 6 :=
  ![![0,1], ![0,2], ![0,3], ![0,4], ![0,5], ![1,2], ![1,3], ![1,4], ![1,5], ![2,3], ![2,4], ![2,5], ![3,4], ![3,5], ![4,5]]

theorem eval_wedgeWithThree {S : Type*} [CommRing S] (v : ℕ → S) (w : Fin 20 → PolynomialCheck.Expr)
    (i : Fin 15) (j : Fin 6) : PolynomialCheck.eval v (wedgeWithThree w i j) =
      wedgeWithThree (fun a => PolynomialCheck.eval v (w a)) i j := by
  fin_cases i <;> fin_cases j <;> first | rfl | exact PolynomialCheck.eval_zero v

theorem eval_contractTwice {S : Type*} [CommRing S] (v : ℕ → S) (w : Fin 20 → PolynomialCheck.Expr)
    (i : Fin 6) (j : Fin 15) : PolynomialCheck.eval v (contractTwice w i j) =
      contractTwice (fun a => PolynomialCheck.eval v (w a)) i j := by
  fin_cases i <;> fin_cases j <;> first | rfl | exact PolynomialCheck.eval_zero v

def leibnizEntry {S : Type*} [OfNat S 0] [Add S] [Sub S] (k : Matrix (Fin 6) (Fin 6) S)
    (u v : Fin 15) :=
    (if pair₆ u 1 = pair₆ v 1 then k (pair₆ u 0) (pair₆ v 0) else 0) -
      (if pair₆ u 0 = pair₆ v 1 then k (pair₆ u 1) (pair₆ v 0) else 0) -
      (if pair₆ u 1 = pair₆ v 0 then k (pair₆ u 0) (pair₆ v 1) else 0) +
      (if pair₆ u 0 = pair₆ v 0 then k (pair₆ u 1) (pair₆ v 1) else 0)

private def contractionExpr (u v : Fin 15) : PolynomialCheck.Expr :=
  let w (i : Fin 20) := Lean.Grind.CommRing.Expr.var i.val
  let f (j : Fin 6) := wedgeWithThree w u j * contractTwice w j v
  2*(f 0+(f 1+(f 2+(f 3+(f 4+f 5))))) - leibnizEntry (hitchinK w) u v

/-- Polarization of the contraction product rule. -/
theorem hitchin_contraction_leibniz {S : Type*} [CommRing S] (w : Fin 20 → S) (u v : Fin 15) :
    2*(wedgeWithThree w * contractTwice w) u v =
      (if pair₆ u 1 = pair₆ v 1 then hitchinK w (pair₆ u 0) (pair₆ v 0) else 0) -
      (if pair₆ u 0 = pair₆ v 1 then hitchinK w (pair₆ u 1) (pair₆ v 0) else 0) -
      (if pair₆ u 1 = pair₆ v 0 then hitchinK w (pair₆ u 0) (pair₆ v 1) else 0) +
      (if pair₆ u 0 = pair₆ v 0 then hitchinK w (pair₆ u 1) (pair₆ v 1) else 0) := by
  let val (i : ℕ) := if h : i<20 then w ⟨i,h⟩ else 0
  have coord (a : Fin 20) : val a.val = w a := by simp [val]
  have coeff : ∀ (a b : Fin 15), PolynomialCheck.normalize (contractionExpr a b) = [] := by decide +kernel
  have e := PolynomialCheck.checked val _ (coeff u v)
  apply sub_eq_zero.mp
  rw [Matrix.mul_apply]
  have branching (p : Prop) [Decidable p] (x y : PolynomialCheck.Expr) :
      PolynomialCheck.eval val (if p then x else y) = if p then PolynomialCheck.eval val x else PolynomialCheck.eval val y := by
    split <;> rfl
  simpa [contractionExpr,leibnizEntry,branching,PolynomialCheck.eval,eval_hitchinK,
    eval_wedgeWithThree,eval_contractTwice,coord,Fin.sum_univ_succ] using e

def fiveDualSkew {S : Type*} [CommRing S] (w : Fin 20 → S) : Matrix (Fin 5) (Fin 5) S :=
  ![![0, w 16, -w 13, w 11, -w 10],
    ![-w 16, 0, w 7, -w 5, w 4],
    ![w 13, -w 7, 0, w 2, -w 1],
    ![-w 11, w 5, -w 2, 0, w 0],
    ![w 10, -w 4, w 1, -w 0, 0]]

theorem fiveDualSkew_skew {S : Type*} [CommRing S] (w : Fin 20 → S) : (fiveDualSkew w)ᵀ = -fiveDualSkew w := by
  ext i j
  change fiveDualSkew w j i = -(fiveDualSkew w i j)
  fin_cases i <;> fin_cases j <;> simp [fiveDualSkew]

def supportedInFive {S : Type*} [Zero S] (w : Fin 20 → S) :=
  ∀ t, triples t 2 = 5 → w t = 0

def extendFive (x : Fin 5 → ℤ) : Fin 6 → ℤ := ![x 0,x 1,x 2,x 3,x 4,0]

theorem five_skew_wedge (w : Fin 20 → ℤ) (hw : supportedInFive w) (x : Fin 5 → ℤ) :
    fiveDualSkew w *ᵥ x = 0 ↔ wedgeWithThree w *ᵥ extendFive x = 0 := by
  have vanish : w 3 = 0 ∧ w 6 = 0 ∧ w 8 = 0 ∧ w 9 = 0 ∧ w 12 = 0 ∧ w 14 = 0 ∧ w 15 = 0 ∧ w 17 = 0 ∧ w 18 = 0 ∧ w 19 = 0 := by
    exact ⟨hw 3 rfl, hw 6 rfl, hw 8 rfl, hw 9 rfl, hw 12 rfl, hw 14 rfl, hw 15 rfl, hw 17 rfl, hw 18 rfl, hw 19 rfl⟩
  rcases vanish with ⟨h3,h6,h8,h9,h12,h14,h15,h17,h18,h19⟩
  simp only [funext_iff,Matrix.mulVec,dotProduct]
  simp [Fin.forall_fin_succ,Fin.sum_univ_succ,fiveDualSkew,wedgeWithThree,extendFive,h3,h6,h8,h9,h12,h14,h15,h17,h18,h19]

theorem five_dimensional_wedge_kernel (w : Fin 20 → ℤ) (hw : supportedInFive w) :
    ∃ x : Fin 6 → ℤ, x ≠ 0 ∧ wedgeWithThree w *ᵥ x = 0 := by
  let A := fiveDualSkew w
  have singular : A.det = 0 := by
    have h := congrArg Matrix.det (fiveDualSkew_skew w)
    simp only [Matrix.det_transpose, Matrix.det_neg, Fintype.card_fin] at h
    change A.det = (-1:ℤ)^5 * A.det at h
    linarith
  have ni : ¬Function.Injective A.mulVec := fun hi => Matrix.nonsingular_iff_det_ne_zero.mp
    (Matrix.Nonsingular.of_linearIndependent_col (Matrix.mulVec_injective_iff.mp hi)) singular
  obtain ⟨x,y,hxy,ne⟩ := Function.not_injective_iff.mp ni
  have z : A *ᵥ (x-y) = 0 := by rw [Matrix.mulVec_sub,hxy,sub_self]
  refine ⟨extendFive (x-y),?_,(five_skew_wedge w hw _).mp z⟩
  intro hz
  apply sub_ne_zero.mpr ne
  funext i
  have e := congrFun hz i.castSucc
  fin_cases i <;> exact e

end DeGalaxify
