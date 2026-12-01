module
public import DeGalaxify.ExteriorOrbits
public import Mathlib.LinearAlgebra.FreeModule.PID
public import Mathlib.Algebra.Module.Projective
public import Mathlib.LinearAlgebra.Matrix.Nonsingular
public import Mathlib.Analysis.Matrix.Order

@[expose] public section
open Matrix Module
open scoped BigOperators ComplexOrder MatrixOrder
namespace DeGalaxify

/-- Integral coordinates on the image and an integral section of the quotient by the kernel. -/
theorem split_int_matrix_kernel {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℤ) :
    ∃ (r : ℕ) (C : Matrix (Fin n) (Fin r) ℤ) (D : Matrix (Fin r) (Fin n) ℤ),
      D*C = 1 ∧ A*C*D = A ∧ Function.Injective (A*C).mulVec := by
  classical
  let f := A.toLin'
  obtain ⟨r,b⟩ := (LinearMap.range f).basisOfPid (Pi.basisFun ℤ (Fin m))
  let e := b.equivFun
  let d := e.toLinearMap.comp f.rangeRestrict
  have surj : Function.Surjective d := e.surjective.comp f.surjective_rangeRestrict
  obtain ⟨c,hc⟩ := d.exists_rightInverse_of_surjective (LinearMap.range_eq_top.mpr surj)
  let C := LinearMap.toMatrix' c
  let D := LinearMap.toMatrix' d
  have section_id (v) : d (c v) = v := LinearMap.congr_fun hc v
  have recover (x) : f (c (d x)) = f x := congrArg Subtype.val (e.injective (section_id (d x)))
  refine ⟨r,C,D,?_,?_,?_⟩
  · simp only [C,D,← LinearMap.toMatrix'_comp,hc,LinearMap.toMatrix'_id]
  · apply Matrix.toLin'.injective
    apply LinearMap.ext
    intro v
    change (A*C*D) *ᵥ v = A *ᵥ v
    simpa only [← Matrix.mulVec_mulVec,C,D,LinearMap.toMatrix'_mulVec,f,Matrix.toLin'_apply] using recover v
  · intro x y h
    simp only [← Matrix.mulVec_mulVec,C,LinearMap.toMatrix'_mulVec] at h
    have h' : d (c x) = d (c y) := congrArg e (Subtype.ext h)
    simpa only [section_id] using h'



/-- Factor through the primitive integral support of the bivector. -/
theorem skew_support_factor {n : ℕ} (A : Matrix (Fin n) (Fin n) ℤ) (hs : Aᵀ = -A) (hn : A ≠ 0) :
    ∃ (k : ℕ) (_ : 0 < k) (_ : 2*k ≤ n) (B : Matrix (Fin n) (Fin (2*k)) ℤ)
      (C : Matrix (Fin (2*k)) (Fin n) ℤ) (S : Matrix (Fin (2*k)) (Fin (2*k)) ℤ),
      C*B = 1 ∧ A = B*S*Bᵀ ∧ Sᵀ = -S ∧ S.det ≠ 0 := by
  classical
  obtain ⟨r,C,D,hDC,fix,hAC⟩ := split_int_matrix_kernel A
  have left : Dᵀ*Cᵀ*A = A := by
    have h := congrArg Matrix.transpose fix
    simpa only [Matrix.transpose_mul, hs, Matrix.mul_neg, neg_inj, Matrix.mul_assoc] using h
  let S := Cᵀ*A*C
  have skew : Sᵀ = -S := by simp only [S, Matrix.transpose_mul, Matrix.transpose_transpose,
    hs, Matrix.mul_neg, Matrix.neg_mul,Matrix.mul_assoc]
  have recover : Dᵀ*S = A*C := by
    change Dᵀ*(Cᵀ*A*C) = A*C
    simp only [← Matrix.mul_assoc, left]
  have nonsing : S.det ≠ 0 := by
    apply Matrix.nonsingular_iff_det_ne_zero.mp
    apply Matrix.Nonsingular.of_linearIndependent_col
    apply Matrix.mulVec_injective_iff.mp
    intro x y eq
    apply hAC
    simpa only [Matrix.mulVec_mulVec,recover] using congrArg Dᵀ.mulVec eq
  have ev : Even r := by
    apply skew_nonsingular_even ((Int.castRingHom ℚ).mapMatrix S)
    · ext i j
      change ((S j i : ℤ) : ℚ) = -(S i j : ℚ)
      exact_mod_cast congrFun (congrFun skew i) j
    · rw [← RingHom.map_det]
      change (S.det : ℚ) ≠ 0
      exact_mod_cast nonsing
  obtain ⟨k,hk⟩ := ev
  rw [← two_mul] at hk
  subst r
  have pos : 0 < k := by
    by_contra! h
    have e : k = 0 := by omega
    subst k
    apply hn
    rw [← fix]
    ext i j
    simp [Matrix.mul_apply]
  have inj : Function.Injective C.mulVec := by
    intro x y eq
    apply hAC
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, eq]
  have bound := (Matrix.mulVec_injective_iff.mp inj).fintype_card_le_finrank
  refine ⟨k,pos,by simpa using bound,Dᵀ,Cᵀ,S,?_,?_,skew,nonsing⟩
  · simpa only [Matrix.transpose_mul, Matrix.transpose_one] using congrArg Matrix.transpose hDC
  · rw [Matrix.transpose_transpose,recover,fix]



/-- A polygon majorizes the degrees of every integral full-column-rank frame. -/
def FrameMajorant {n : ℕ} (L : Square n) (p : ℕ → ℝ) : Prop :=
  ∀ r (B : Matrix (Fin n) (Fin r) ℤ),
    let X := L * B.map (Int.castRingHom ℝ)
    0 < (Xᵀ*X).det → -Real.log (Xᵀ*X).det / 2 ≤ p r

theorem gram_congruence_trace {n r : ℕ} (X : Matrix (Fin n) (Fin r) ℝ) (S : Square r) :
    ((X*S*Xᵀ)ᵀ*(X*S*Xᵀ)).trace = (Sᵀ*(Xᵀ*X)*S*(Xᵀ*X)).trace := by
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  rw [Matrix.trace_mul_comm X]
  simp only [Matrix.mul_assoc]

theorem skew_congruence_norm {n r : ℕ} (X : Matrix (Fin n) (Fin r) ℝ)
    (F : Square r) (S : Square r) (hs : Sᵀ = -S) (gram : Xᵀ*X = Fᵀ*F) :
    bivectorNormSq (X*S*Xᵀ) = bivectorNormSq (F*S*Fᵀ) := by
  rw [bivector_norm_trace (M := X*S*Xᵀ) (by simp [Matrix.transpose_mul,hs,Matrix.mul_assoc]),
      bivector_norm_trace (M := F*S*Fᵀ) (by simp [Matrix.transpose_mul,hs,Matrix.mul_assoc]),
      gram_congruence_trace, gram_congruence_trace,gram]

theorem pfaffian_exterior_slope_unconditional {n : ℕ} (L : Square n) (hL : L.det ≠ 0)
    (A : Matrix (Fin n) (Fin n) ℤ) (hs : Aᵀ = -A) (hn : A ≠ 0)
    (p : ℕ → ℝ) (zero : p 0 = 0) (conc : ∀ i, i+2 ≤ n → p i + p (i+2) ≤ 2*p (i+1))
    (major : FrameMajorant L p) :
    -Real.log (bivectorNormSq (L * realInt A * Lᵀ)) / 2 ≤ p 2 := by
  obtain ⟨k,hk,hr,B,C,S,left,rep,skew,nz⟩ := skew_support_factor A hs hn
  let X := L * B.map (Int.castRingHom ℝ)
  have leftR : C.map (Int.castRingHom ℝ) * B.map (Int.castRingHom ℝ) = 1 := by
    rw [← Matrix.map_mul,left,Matrix.map_one _ (by simp) (by simp)]
  have inj : Function.Injective X.mulVec := by
    intro x y eq
    have h := Matrix.mulVec_injective_of_det_ne_zero hL (by
      simpa only [X,← Matrix.mulVec_mulVec] using eq)
    have e := congrArg ((C.map (Int.castRingHom ℝ)).mulVec) h
    simpa only [Matrix.mulVec_mulVec,leftR,Matrix.one_mulVec] using e
  have pd : (Xᵀ*X).PosDef := by simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.PosDef.conjTranspose_mul_self X inj
  obtain ⟨F,hF⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp pd.posSemidef.nonneg
  have gram : Xᵀ*X = Fᵀ*F := by simpa only [Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial] using hF
  have fnz : F.det ≠ 0 := by
    have h := pd.det_pos
    rw [gram,Matrix.det_mul,Matrix.det_transpose] at h
    exact fun e => by simp [e] at h
  have bound := major (2*k) B pd.det_pos
  change -Real.log (Xᵀ*X).det / 2 ≤ p (2*k) at bound
  rw [gram] at bound
  have sk : (realInt S)ᵀ = -realInt S := by
    ext i j
    change ((S j i : ℤ) : ℝ) = -(S i j : ℝ)
    exact_mod_cast congrFun (congrFun skew i) j
  have factor : L * realInt A * Lᵀ = X * realInt S * Xᵀ := by
    rw [rep]
    simp only [X,realInt,RingHom.mapMatrix_apply,Matrix.map_mul,Matrix.transpose_mul,Matrix.mul_assoc]
    rfl
  rw [factor,skew_congruence_norm X F (realInt S) sk gram]
  exact (pfaffian_exterior_slope hk hr p zero conc F S fnz nz skew bound).1.trans
    (pfaffian_exterior_slope hk hr p zero conc F S fnz nz skew bound).2

end DeGalaxify
