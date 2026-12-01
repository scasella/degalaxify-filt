module
public import DeGalaxify.PolynomialCheck
public import DeGalaxify.HitchinEquivariance

@[expose] public section
open Matrix Finset
namespace DeGalaxify
set_option Elab.async false
set_option maxHeartbeats 12000000
set_option maxRecDepth 8192

theorem hitchinK_diagonal (d : Fin 6 → ℝ) (w : Fin 20 → ℝ) :
    (diagonal d)ᵀ * hitchinK (wedge₃ (diagonal d) *ᵥ w) =
      (∏ i, d i) • (hitchinK w * (diagonal d)ᵀ) := by
  ext i j
  simp only [Matrix.diagonal_transpose,Matrix.diagonal_mul,Matrix.mul_diagonal,
    wedge_diagonal,Matrix.smul_apply,smul_eq_mul]
  fin_cases i <;> fin_cases j <;> simp [hitchinK,Matrix.mulVec_diagonal,diagWeight,triples,Fin.prod_univ_succ] <;> ring

private def shearExpr (i j a b : Fin 6) : PolynomialCheck.Expr :=
  let w (s : Fin 20) := Lean.Grind.CommRing.Expr.var s.val
  let c := Lean.Grind.CommRing.Expr.var 20
  let u (s : Fin 20) := w s + c * (.intCast (shearEntry i j s).1) * w (shearEntry i j s).2
  let k := hitchinK u
  (k a b + (if a=j then c*k i b else 0)) -
    (hitchinK w a b + (if b=i then hitchinK w a j*c else 0))

theorem eval_hitchinK {S : Type*} [CommRing S] (v : ℕ → S) (w : Fin 20 → PolynomialCheck.Expr) (a b : Fin 6) :
    PolynomialCheck.eval v (hitchinK w a b) =
      hitchinK (fun t => PolynomialCheck.eval v (w t)) a b := by
  fin_cases a <;> fin_cases b <;> simp [hitchinK]

private theorem shearCoefficients (i j : Fin 6) (ne : i ≠ j) (a b : Fin 6) :
    PolynomialCheck.normalize (shearExpr i j a b)=[] := by
  have check : ∀ (i j a b : Fin 6), i ≠ j → PolynomialCheck.normalize (shearExpr i j a b)=[] := by
    decide +kernel
  exact check i j a b ne

theorem hitchinK_shear_entry {i j : Fin 6} (ne : i ≠ j) (c : ℝ) (w : Fin 20 → ℝ) (a b : Fin 6) :
    let k := hitchinK (fun s => w s + c*((shearEntry i j s).1 : ℝ)*w (shearEntry i j s).2)
    k a b + (if a=j then c*k i b else 0) =
      hitchinK w a b + (if b=i then hitchinK w a j*c else 0) := by
  let v (k : ℕ) := if h : k < 20 then w ⟨k,h⟩ else c
  have ew (s : Fin 20) : v s.val = w s := by simp [v]
  have ec : v 20 = c := by simp [v]
  have e := PolynomialCheck.checked v (shearExpr i j a b) (shearCoefficients i j ne a b)
  apply sub_eq_zero.mp
  dsimp only [shearExpr] at e
  by_cases h : a=j <;> by_cases k : b=i <;>
    simpa [h,k,eval_hitchinK,PolynomialCheck.eval,ew,ec] using e

theorem hitchinK_equivariance (L : Matrix (Fin 6) (Fin 6) ℝ) (w : Fin 20 → ℝ) :
    Lᵀ * hitchinK (wedge₃ L *ᵥ w) = L.det • (hitchinK w * Lᵀ) := by
  apply Matrix.diagonal_transvection_induction (fun M => ∀ z,
    Mᵀ * hitchinK (wedge₃ M *ᵥ z) = M.det • (hitchinK z*Mᵀ)) L _ _ _ w
  · intro d _ z; rw [Matrix.det_diagonal]; exact hitchinK_diagonal d z
  · intro t z
    change (Matrix.transvection t.i t.j t.c)ᵀ * _ = (Matrix.transvection t.i t.j t.c).det • _
    rw [Matrix.det_transvection_of_ne _ _ t.hij,one_smul]
    ext a b
    have e := hitchinK_shear_entry t.hij t.c z a b
    change ((Matrix.transvection t.i t.j t.c)ᵀ*hitchinK (wedge₃ (Matrix.transvection t.i t.j t.c) *ᵥ z)) a b =
      (hitchinK z*(Matrix.transvection t.i t.j t.c)ᵀ) a b
    rw [shear_action t.hij]
    by_cases ha : a=t.j <;> by_cases hb : b=t.i <;>
      simpa [Matrix.transvection,Matrix.transpose_add,Matrix.add_mul,Matrix.mul_add,ha,hb] using e
  · intro A B ha hb z
    rw [wedge₃_mul,← Matrix.mulVec_mulVec,Matrix.transpose_mul,Matrix.mul_assoc,ha,
      Matrix.mul_smul,← Matrix.mul_assoc,hb,Matrix.smul_mul,smul_smul,Matrix.det_mul,Matrix.mul_assoc]

end DeGalaxify
