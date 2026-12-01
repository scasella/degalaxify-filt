module
public import DeGalaxify.ExteriorFrames
public import DeGalaxify.MinorBounds
public import DeGalaxify.HitchinMatrix

@[expose] public section
open Matrix Finset
namespace DeGalaxify
set_option Elab.async false
set_option maxHeartbeats 12000000
set_option maxRecDepth 8192

/-- Signed double-contraction indices for the twenty Plücker charts. -/
def chartIndex : Fin 20 → Matrix (Fin 6) (Fin 3) (ℤ × Fin 20) :=
  ![![![(1,0), (0,0), (0,0)], ![(0,0), (1,0), (0,0)], ![(0,0), (0,0), (1,0)], ![(1,10), (-1,4), (1,1)], ![(1,11), (-1,5), (1,2)], ![(1,12), (-1,6), (1,3)]],
    ![![(1,1), (0,0), (0,0)], ![(0,0), (1,1), (0,0)], ![(-1,10), (1,4), (1,0)], ![(0,0), (0,0), (1,1)], ![(1,13), (-1,7), (1,2)], ![(1,14), (-1,8), (1,3)]],
    ![![(1,2), (0,0), (0,0)], ![(0,0), (1,2), (0,0)], ![(-1,11), (1,5), (1,0)], ![(-1,13), (1,7), (1,1)], ![(0,0), (0,0), (1,2)], ![(1,15), (-1,9), (1,3)]],
    ![![(1,3), (0,0), (0,0)], ![(0,0), (1,3), (0,0)], ![(-1,12), (1,6), (1,0)], ![(-1,14), (1,8), (1,1)], ![(-1,15), (1,9), (1,2)], ![(0,0), (0,0), (1,3)]],
    ![![(1,4), (0,0), (0,0)], ![(1,10), (1,1), (-1,0)], ![(0,0), (1,4), (0,0)], ![(0,0), (0,0), (1,4)], ![(1,16), (-1,7), (1,5)], ![(1,17), (-1,8), (1,6)]],
    ![![(1,5), (0,0), (0,0)], ![(1,11), (1,2), (-1,0)], ![(0,0), (1,5), (0,0)], ![(-1,16), (1,7), (1,4)], ![(0,0), (0,0), (1,5)], ![(1,18), (-1,9), (1,6)]],
    ![![(1,6), (0,0), (0,0)], ![(1,12), (1,3), (-1,0)], ![(0,0), (1,6), (0,0)], ![(-1,17), (1,8), (1,4)], ![(-1,18), (1,9), (1,5)], ![(0,0), (0,0), (1,6)]],
    ![![(1,7), (0,0), (0,0)], ![(1,13), (1,2), (-1,1)], ![(1,16), (1,5), (-1,4)], ![(0,0), (1,7), (0,0)], ![(0,0), (0,0), (1,7)], ![(1,19), (-1,9), (1,8)]],
    ![![(1,8), (0,0), (0,0)], ![(1,14), (1,3), (-1,1)], ![(1,17), (1,6), (-1,4)], ![(0,0), (1,8), (0,0)], ![(-1,19), (1,9), (1,7)], ![(0,0), (0,0), (1,8)]],
    ![![(1,9), (0,0), (0,0)], ![(1,15), (1,3), (-1,2)], ![(1,18), (1,6), (-1,5)], ![(1,19), (1,8), (-1,7)], ![(0,0), (1,9), (0,0)], ![(0,0), (0,0), (1,9)]],
    ![![(1,4), (-1,1), (1,0)], ![(1,10), (0,0), (0,0)], ![(0,0), (1,10), (0,0)], ![(0,0), (0,0), (1,10)], ![(1,16), (-1,13), (1,11)], ![(1,17), (-1,14), (1,12)]],
    ![![(1,5), (-1,2), (1,0)], ![(1,11), (0,0), (0,0)], ![(0,0), (1,11), (0,0)], ![(-1,16), (1,13), (1,10)], ![(0,0), (0,0), (1,11)], ![(1,18), (-1,15), (1,12)]],
    ![![(1,6), (-1,3), (1,0)], ![(1,12), (0,0), (0,0)], ![(0,0), (1,12), (0,0)], ![(-1,17), (1,14), (1,10)], ![(-1,18), (1,15), (1,11)], ![(0,0), (0,0), (1,12)]],
    ![![(1,7), (-1,2), (1,1)], ![(1,13), (0,0), (0,0)], ![(1,16), (1,11), (-1,10)], ![(0,0), (1,13), (0,0)], ![(0,0), (0,0), (1,13)], ![(1,19), (-1,15), (1,14)]],
    ![![(1,8), (-1,3), (1,1)], ![(1,14), (0,0), (0,0)], ![(1,17), (1,12), (-1,10)], ![(0,0), (1,14), (0,0)], ![(-1,19), (1,15), (1,13)], ![(0,0), (0,0), (1,14)]],
    ![![(1,9), (-1,3), (1,2)], ![(1,15), (0,0), (0,0)], ![(1,18), (1,12), (-1,11)], ![(1,19), (1,14), (-1,13)], ![(0,0), (1,15), (0,0)], ![(0,0), (0,0), (1,15)]],
    ![![(1,7), (-1,5), (1,4)], ![(1,13), (-1,11), (1,10)], ![(1,16), (0,0), (0,0)], ![(0,0), (1,16), (0,0)], ![(0,0), (0,0), (1,16)], ![(1,19), (-1,18), (1,17)]],
    ![![(1,8), (-1,6), (1,4)], ![(1,14), (-1,12), (1,10)], ![(1,17), (0,0), (0,0)], ![(0,0), (1,17), (0,0)], ![(-1,19), (1,18), (1,16)], ![(0,0), (0,0), (1,17)]],
    ![![(1,9), (-1,6), (1,5)], ![(1,15), (-1,12), (1,11)], ![(1,18), (0,0), (0,0)], ![(1,19), (1,17), (-1,16)], ![(0,0), (1,18), (0,0)], ![(0,0), (0,0), (1,18)]],
    ![![(1,9), (-1,8), (1,7)], ![(1,15), (-1,14), (1,13)], ![(1,18), (-1,17), (1,16)], ![(1,19), (0,0), (0,0)], ![(0,0), (1,19), (0,0)], ![(0,0), (0,0), (1,19)]]]

def chartFrame {S : Type*} [OfNat S 0] [Neg S] (w : Fin 20 → S) (t : Fin 20) :
    Matrix (Fin 6) (Fin 3) S := fun i j =>
  let e := chartIndex t i j
  if e.1=1 then w e.2 else if e.1= -1 then -w e.2 else 0

abbrev ChartTerm := Bool × Fin 20 × Fin 6 × Fin 6

/-- Sparse coefficients of the cubic Plücker relations, indexed by chart and minor. -/
def chartTerms : Fin 20 → Fin 20 → List ChartTerm :=
  ![![[], [], [], [], [], [], [], [(false,0,5,0)], [(true,0,4,0)], [(false,0,3,0)], [], [], [], [(false,0,5,1)], [(true,0,4,1)], [(false,0,3,1)], [(false,0,5,2)], [(true,0,4,2)], [(false,0,3,2)], [(true,0,0,0), (true,0,1,1), (true,0,2,2), (false,10,3,0), (true,4,3,1), (false,1,3,2), (true,0,3,3)]],
    ![[], [], [], [], [], [(true,1,5,0)], [(false,1,4,0)], [], [], [(true,1,2,0)], [], [(true,1,5,1)], [(false,1,4,1)], [], [], [(true,1,2,1)], [(false,1,5,3)], [(true,1,4,3)], [(false,1,0,0), (false,1,1,1), (false,10,2,0), (true,4,2,1), (false,1,2,2), (true,0,2,3), (false,1,3,3)], [(true,1,2,3)]],
    ![[], [], [], [], [(false,2,5,0)], [], [(true,2,3,0)], [], [(false,2,2,0)], [], [(false,2,5,1)], [], [(true,2,3,1)], [], [(false,2,2,1)], [], [(false,2,5,4)], [(true,2,0,0), (true,2,1,1), (true,11,2,0), (false,5,2,1), (true,2,2,2), (false,0,2,4), (true,2,4,4)], [(false,2,3,4)], [(true,2,2,4)]],
    ![[], [], [], [], [(true,3,4,0)], [(false,3,3,0)], [], [(true,3,2,0)], [], [], [(true,3,4,1)], [(false,3,3,1)], [], [(true,3,2,1)], [], [], [(false,12,2,0), (true,6,2,1), (true,0,2,5), (true,3,3,3), (true,3,4,4)], [(true,3,4,5)], [(false,3,3,5)], [(true,3,2,5)]],
    ![[], [], [(false,4,5,0)], [(true,4,4,0)], [], [], [], [], [], [(false,4,1,0)], [], [(true,4,5,2)], [(false,4,4,2)], [(true,4,5,3)], [(false,4,4,3)], [(true,4,0,0), (false,10,1,0), (true,4,1,1), (false,1,1,2), (true,0,1,3), (true,4,2,2), (true,4,3,3)], [], [], [(false,4,1,2)], [(false,4,1,3)]],
    ![[], [(true,5,5,0)], [], [(false,5,3,0)], [], [], [], [], [(true,5,1,0)], [], [(false,5,5,2)], [], [(true,5,3,2)], [(true,5,5,4)], [(false,5,0,0), (true,11,1,0), (false,5,1,1), (true,2,1,2), (false,0,1,4), (false,5,2,2), (false,5,4,4)], [(true,5,3,4)], [], [(true,5,1,2)], [], [(false,5,1,4)]],
    ![[], [(false,6,4,0)], [(true,6,3,0)], [], [], [], [], [(false,6,1,0)], [], [], [(true,6,4,2)], [(false,6,3,2)], [], [(false,12,1,0), (false,3,1,2), (true,0,1,5), (false,6,3,3), (false,6,4,4)], [(false,6,4,5)], [(true,6,3,5)], [(false,6,1,2)], [], [], [(false,6,1,5)]],
    ![[(false,7,5,0)], [], [], [(true,7,2,0)], [], [], [(false,7,1,0)], [], [], [], [(false,7,5,3)], [(false,7,5,4)], [(true,7,0,0), (false,13,1,0), (true,7,1,1), (false,2,1,3), (true,1,1,4), (true,7,3,3), (true,7,4,4)], [], [(false,7,2,3)], [(false,7,2,4)], [], [(true,7,1,3)], [(true,7,1,4)], []],
    ![[(true,8,4,0)], [], [(false,8,2,0)], [], [], [(true,8,1,0)], [], [], [], [], [(true,8,4,3)], [(true,14,1,0), (true,3,1,3), (false,1,1,5), (true,8,2,2), (true,8,4,4)], [(true,8,4,5)], [(true,8,2,3)], [], [(false,8,2,5)], [(false,8,1,3)], [], [(true,8,1,5)], []],
    ![[(false,9,3,0)], [(true,9,2,0)], [], [], [(false,9,1,0)], [], [], [], [], [], [(false,15,1,0), (false,3,1,4), (true,2,1,5), (false,9,2,2), (false,9,3,3)], [(false,9,3,4)], [(false,9,3,5)], [(true,9,2,4)], [(true,9,2,5)], [], [(false,9,1,4)], [(false,9,1,5)], [], []],
    ![[], [], [(false,10,5,1)], [(true,10,4,1)], [], [(false,10,5,2)], [(true,10,4,2)], [(false,10,5,3)], [(true,10,4,3)], [(false,10,0,0), (true,4,0,1), (false,1,0,2), (true,0,0,3), (false,10,1,1), (false,10,2,2), (false,10,3,3)], [], [], [], [], [], [(true,10,0,1)], [], [], [(true,10,0,2)], [(true,10,0,3)]],
    ![[], [(true,11,5,1)], [], [(false,11,3,1)], [(true,11,5,2)], [], [(false,11,3,2)], [(false,11,5,4)], [(true,11,0,0), (false,5,0,1), (true,2,0,2), (false,0,0,4), (true,11,1,1), (true,11,2,2), (true,11,4,4)], [(false,11,3,4)], [], [], [], [], [(false,11,0,1)], [], [], [(false,11,0,2)], [], [(true,11,0,4)]],
    ![[], [(false,12,4,1)], [(true,12,3,1)], [], [(false,12,4,2)], [(true,12,3,2)], [], [(true,6,0,1), (false,3,0,2), (true,0,0,5), (true,12,3,3), (true,12,4,4)], [(true,12,4,5)], [(false,12,3,5)], [], [], [], [(true,12,0,1)], [], [], [(true,12,0,2)], [], [], [(true,12,0,5)]],
    ![[(false,13,5,1)], [], [], [(true,13,2,1)], [(true,13,5,3)], [(true,13,5,4)], [(false,13,0,0), (true,7,0,1), (false,2,0,3), (true,1,0,4), (false,13,1,1), (false,13,3,3), (false,13,4,4)], [], [(true,13,2,3)], [(true,13,2,4)], [], [], [(true,13,0,1)], [], [], [], [], [(false,13,0,3)], [(false,13,0,4)], []],
    ![[(true,14,4,1)], [], [(false,14,2,1)], [], [(false,14,4,3)], [(false,8,0,1), (true,3,0,3), (false,1,0,5), (false,14,2,2), (false,14,4,4)], [(false,14,4,5)], [(false,14,2,3)], [], [(true,14,2,5)], [], [(false,14,0,1)], [], [], [], [], [(true,14,0,3)], [], [(false,14,0,5)], []],
    ![[(false,15,3,1)], [(true,15,2,1)], [], [], [(true,9,0,1), (false,3,0,4), (true,2,0,5), (true,15,2,2), (true,15,3,3)], [(true,15,3,4)], [(true,15,3,5)], [(false,15,2,4)], [(false,15,2,5)], [], [(true,15,0,1)], [], [], [], [], [], [(true,15,0,4)], [(true,15,0,5)], [], []],
    ![[(false,16,5,2)], [(false,16,5,3)], [(false,16,5,4)], [(true,16,0,0), (false,7,0,2), (true,5,0,3), (false,4,0,4), (true,16,2,2), (true,16,3,3), (true,16,4,4)], [], [], [(false,16,1,2)], [], [(false,16,1,3)], [(false,16,1,4)], [], [], [(true,16,0,2)], [], [(true,16,0,3)], [(true,16,0,4)], [], [], [], []],
    ![[(true,17,4,2)], [(true,17,4,3)], [(true,8,0,2), (false,6,0,3), (true,4,0,5), (true,17,1,1), (true,17,4,4)], [(true,17,4,5)], [], [(true,17,1,2)], [], [(true,17,1,3)], [], [(false,17,1,5)], [], [(false,17,0,2)], [], [(false,17,0,3)], [], [(true,17,0,5)], [], [], [], []],
    ![[(false,18,3,2)], [(false,9,0,2), (true,6,0,4), (false,5,0,5), (false,18,1,1), (false,18,3,3)], [(false,18,3,4)], [(false,18,3,5)], [(false,18,1,2)], [], [], [(true,18,1,4)], [(true,18,1,5)], [], [(true,18,0,2)], [], [], [(false,18,0,4)], [(false,18,0,5)], [], [], [], [], []],
    ![[(true,9,0,3), (false,8,0,4), (true,7,0,5), (true,19,1,1), (true,19,2,2)], [(true,19,2,3)], [(true,19,2,4)], [(true,19,2,5)], [(false,19,1,3)], [(false,19,1,4)], [(false,19,1,5)], [], [], [], [(true,19,0,3)], [(true,19,0,4)], [(true,19,0,5)], [], [], [], [], [], [], []]]

def chartSum {S : Type*} [OfNat S 0] [Neg S] [Add S] [Mul S] (w : Fin 20 → S)
    (h : Matrix (Fin 6) (Fin 6) S) : List ChartTerm → S
  | [] => 0
  | (b,i,j,k)::ts => (if b then -(w i*h j k) else w i*h j k) + chartSum w h ts

def chartDefect {S : Type*} [OfNat S 0] [Neg S] [Add S] [Mul S] (w : Fin 20 → S)
    (h : Matrix (Fin 6) (Fin 6) S) (t s : Fin 20) := chartSum w h (chartTerms t s)

def minors₃ {S : Type*} [Add S] [Sub S] [Mul S] (X : Matrix (Fin 6) (Fin 3) S) (t : Fin 20) :=
  det₃ (X.submatrix (triples t) id)

theorem eval_chartFrame {S : Type*} [CommRing S] (v : ℕ → S) (w : Fin 20 → PolynomialCheck.Expr)
    (t : Fin 20) (i : Fin 6) (j : Fin 3) :
    PolynomialCheck.eval v (chartFrame w t i j) = chartFrame (fun k => PolynomialCheck.eval v (w k)) t i j := by
  by_cases plus : (chartIndex t i j).1 = 1 <;> by_cases minus : (chartIndex t i j).1 = -1 <;>
    simp [chartFrame,plus,minus]

theorem eval_chartDefect {S : Type*} [CommRing S] (v : ℕ → S) (w : Fin 20 → PolynomialCheck.Expr)
    (h : Matrix (Fin 6) (Fin 6) PolynomialCheck.Expr) (t s : Fin 20) :
    PolynomialCheck.eval v (chartDefect w h t s) =
      chartDefect (fun i => PolynomialCheck.eval v (w i)) (fun i j => PolynomialCheck.eval v (h i j)) t s := by
  unfold chartDefect
  induction chartTerms t s with
  | nil => simp [chartSum]
  | cons term ts ih =>
    rcases term with ⟨b,i,j,k⟩
    cases b <;> simp [chartSum,ih]

private def chartExpr (t s : Fin 20) : PolynomialCheck.Expr :=
  let w (i : Fin 20) := Lean.Grind.CommRing.Expr.var i.val
  2*(minors₃ (chartFrame w t) s - (w t*w t)*w s) - chartDefect w (hitchinK w) t s

theorem chart_defect_identity {S : Type*} [CommRing S] (w : Fin 20 → S) (t s : Fin 20) :
    2*(minors₃ (chartFrame w t) s - (w t)^2*w s) = chartDefect w (hitchinK w) t s := by
  let v (i : ℕ) := if h : i<20 then w ⟨i,h⟩ else 0
  have ew (i : Fin 20) : v i.val=w i := by simp [v]
  have coeff : ∀ (a b : Fin 20), PolynomialCheck.normalize (chartExpr a b) = [] := by decide +kernel
  have h := PolynomialCheck.checked v _ (coeff t s)
  apply sub_eq_zero.mp
  simpa [chartExpr,minors₃,det₃,PolynomialCheck.eval,
    eval_chartFrame,eval_chartDefect,eval_hitchinK,ew,sq] using h

theorem zero_hitchin_minors (w : Fin 20 → ℤ) (hw : hitchinK w=0) (t s : Fin 20) :
    minors₃ (chartFrame w t) s = (w t)^2*w s := by
  have e := chart_defect_identity w t s
  rw [hw] at e
  have z : chartDefect w 0 t s = 0 := by
    unfold chartDefect
    induction chartTerms t s with
    | nil => rfl
    | cons term ts ih =>
      rcases term with ⟨b,i,j,k⟩
      cases b <;> simp [chartSum,ih]
  linarith

end DeGalaxify
