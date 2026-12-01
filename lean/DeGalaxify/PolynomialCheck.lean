module
public import Init.Grind.Ring.CommSolver
public import Mathlib.Algebra.BigOperators.Group.List.Lemmas
public import Mathlib.Tactic.Ring

@[expose] public section
namespace DeGalaxify.PolynomialCheck

/-- Sparse monomials. A variable is named by its natural-number index. -/
abbrev Term := List ℕ × ℤ

def value {S : Type*} [CommRing S] (v : ℕ → S) (p : List Term) : S :=
  (p.map (fun t => (t.2 : S)*(t.1.map v).prod)).sum

def collect (m : List ℕ) (z : ℤ) : List Term → List Term
  | [] => if z=0 then [] else [(m,z)]
  | (n,k)::ts =>
    if m=n then (if z+k=0 then ts else (m,z+k)::ts)
    else (n,k)::collect m z ts

theorem value_collect {S : Type*} [CommRing S] (v : ℕ → S) (m : List ℕ) (z : ℤ) (p : List Term) :
    value v (collect m z p) = (z:S)*(m.map v).prod + value v p := by
  induction p with
  | nil => by_cases h : z=0 <;> simp [collect,value,h]
  | cons t ts ih =>
    rcases t with ⟨n,k⟩
    by_cases h : m=n
    · subst n
      by_cases eq : z+k=0
      · have hk : k = -z := by omega
        subst k; simp [collect,value]
      · simp [collect,eq,value]; ring
    · simp [collect,h,value] at ih ⊢; rw [ih]; ring

/-- Reuse the core commutative-ring expression syntax. -/
abbrev Expr := Lean.Grind.CommRing.Expr

instance (n : ℕ) : OfNat Expr n := ⟨.natCast n⟩
instance : Add Expr := ⟨.add⟩
instance : Sub Expr := ⟨.sub⟩
instance : Neg Expr := ⟨.neg⟩
instance : Mul Expr := ⟨.mul⟩

def eval {S : Type*} [CommRing S] (v : ℕ → S) : Expr → S
  | .var i => v i
  | .num z | .intCast z => z
  | .natCast n => n
  | .add x y => eval v x+eval v y
  | .sub x y => eval v x-eval v y
  | .neg x => -eval v x
  | .mul x y => eval v x*eval v y
  | .pow x n => eval v x ^ n

@[simp] theorem eval_add {S : Type*} [CommRing S] (v : ℕ → S) (x y : Expr) :
    eval v (x+y) = eval v x + eval v y := rfl
@[simp] theorem eval_sub {S : Type*} [CommRing S] (v : ℕ → S) (x y : Expr) :
    eval v (x-y) = eval v x - eval v y := rfl
@[simp] theorem eval_mul {S : Type*} [CommRing S] (v : ℕ → S) (x y : Expr) :
    eval v (x*y) = eval v x * eval v y := rfl
@[simp] theorem eval_neg {S : Type*} [CommRing S] (v : ℕ → S) (x : Expr) :
    eval v (-x) = -eval v x := rfl
@[simp] theorem eval_numeral {S : Type*} [CommRing S] (v : ℕ → S) (n : ℕ) :
    eval v (OfNat.ofNat n : Expr) = (n : S) := rfl

@[simp] theorem eval_two {S : Type*} [CommRing S] (v : ℕ → S) : eval v 2 = 2 := by
  change ((2 : ℕ) : S) = 2
  simp
@[simp] theorem eval_zero {S : Type*} [CommRing S] (v : ℕ → S) : eval v 0 = 0 := by
  change ((0 : ℕ) : S) = 0
  simp

def insertVar (i : ℕ) : List ℕ → List ℕ
  | [] => [i]
  | j::js => if i≤j then i::j::js else j::insertVar i js

theorem insertVar_prod {S : Type*} [CommRing S] (v : ℕ → S) (i : ℕ) (l : List ℕ) :
    ((insertVar i l).map v).prod = v i*(l.map v).prod := by
  induction l with
  | nil => simp [insertVar]
  | cons j js ih => by_cases h : i≤j <;> simp [insertVar,h,ih,mul_left_comm]

theorem merged_prod {S : Type*} [CommRing S] (v : ℕ → S) (a b : List ℕ) :
    ((a.foldr insertVar b).map v).prod = (a.map v).prod*(b.map v).prod := by
  induction a with
  | nil => simp
  | cons i is ih => simp [insertVar_prod,ih,mul_assoc]

def negate (p : List Term) : List Term := p.map (fun t => (t.1,-t.2))

def termsMul (a b : Term) : Term := ((a.1.foldr insertVar b.1), a.2*b.2)

def termsPow (p : List Term) : ℕ → List Term
  | 0 => [([],1)]
  | n+1 => (termsPow p n).flatMap (fun a => p.map (termsMul a))

def expand : Expr → List Term
  | .var i => [([i],1)]
  | .num z | .intCast z => if z=0 then [] else [([],z)]
  | .natCast n => if n=0 then [] else [([],n)]
  | .add x y => expand x ++ expand y
  | .sub x y => expand x ++ negate (expand y)
  | .neg x => negate (expand x)
  | .mul x y => (expand x).flatMap (fun a => (expand y).map (termsMul a))
  | .pow x n => termsPow (expand x) n

theorem value_negate {S : Type*} [CommRing S] (v : ℕ → S) (p : List Term) :
    value v (negate p) = -value v p := by
  induction p with
  | nil => simp [value,negate]
  | cons a p ih => simp [negate,value] at ih ⊢; rw [ih]; ring

theorem value_product {S : Type*} [CommRing S] (v : ℕ → S) (p q : List Term) :
    value v (p.flatMap (fun a => q.map (termsMul a))) = value v p * value v q := by
  have row (a : Term) : value v (q.map (termsMul a)) = ((a.2:S)*(a.1.map v).prod)*value v q := by
    induction q with
    | nil => simp [value]
    | cons b bs ih =>
      change _ + value v (bs.map (termsMul a)) = _*(_+value v bs)
      rw [ih]
      simp only [termsMul,Int.cast_mul,merged_prod]; ring
  induction p with
  | nil => simp [value]
  | cons a ps ih =>
    simp only [List.flatMap_cons]
    rw [show ∀ (i j : List Term), value v (i++j)=value v i+value v j by simp [value],row,ih]
    change _ = (_+value v ps)*value v q
    ring

theorem eval_expand {S : Type*} [CommRing S] (v : ℕ → S) (x : Expr) : value v (expand x) = eval v x := by
  have cat (p q : List Term) : value v (p++q)=value v p+value v q := by simp [value]
  induction x with
  | var => simp [expand,value,eval]
  | num z | intCast z => by_cases eq : z=0 <;> simp [expand,value,eval,eq]
  | natCast n => by_cases eq : n=0 <;> simp [expand,value,eval,eq]
  | add x y hx hy => rw [expand,cat,hx,hy,eval]
  | sub x y hx hy => rw [expand,cat,value_negate,hx,hy,eval,sub_eq_add_neg]
  | neg x hx => rw [expand,value_negate,hx,eval]
  | mul x y hx hy => rw [expand,value_product,hx,hy,eval]
  | pow x n hx =>
    change value v (termsPow (expand x) n) = eval v x ^ n
    induction n with
    | zero => simp [termsPow,value]
    | succ n ih => rw [termsPow,value_product,ih,hx,pow_succ]

def normalize (x : Expr) := (expand x).foldr (fun t => collect t.1 t.2) []

theorem checked {S : Type*} [CommRing S] (v : ℕ → S) (x : Expr) (h : normalize x = []) : eval v x = 0 := by
  have sound (p : List Term) : value v (p.foldr (fun t => collect t.1 t.2) []) = value v p := by
    induction p with
    | nil => rfl
    | cons a p ih => rw [List.foldr_cons,value_collect,ih]; rfl
  rw [← eval_expand,← sound,show (expand x).foldr _ []=normalize x from rfl,h]; rfl

end DeGalaxify.PolynomialCheck
