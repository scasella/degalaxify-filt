module
public import DeGalaxify.ExteriorFrames

@[expose] public section
open Matrix Finset
open scoped ComplexOrder MatrixOrder
namespace DeGalaxify

def joinCols {S : Type*} {n r s : ℕ} (X : Matrix (Fin n) (Fin r) S)
    (Y : Matrix (Fin n) (Fin s) S) : Matrix (Fin n) (Fin (r+s)) S :=
  fun i => Fin.addCases (X i) (Y i)

theorem joinCols_gram {S : Type*} [CommRing S] {n r s : ℕ}
    (C X : Matrix (Fin n) (Fin r) S) (F Y : Matrix (Fin n) (Fin s) S) :
    (joinCols C F)ᵀ * joinCols X Y =
      (Matrix.fromBlocks (Cᵀ*X) (Cᵀ*Y) (Fᵀ*X) (Fᵀ*Y)).submatrix finSumFinEquiv.symm finSumFinEquiv.symm := by
  ext i j
  refine Fin.addCases (fun a => ?_) (fun b => ?_) i <;>
    refine Fin.addCases (fun c => ?_) (fun d => ?_) j <;>
    simp [Matrix.mul_apply,joinCols,Matrix.submatrix_apply]

theorem mul_joinCols {S : Type*} [CommRing S] {n m r s : ℕ} (A : Matrix (Fin m) (Fin n) S)
    (C : Matrix (Fin n) (Fin r) S) (F : Matrix (Fin n) (Fin s) S) :
    A*joinCols C F = joinCols (A*C) (A*F) := by
  ext i j; refine Fin.addCases (fun a => ?_) (fun b => ?_) j <;> simp [Matrix.mul_apply,joinCols]

theorem joinCols_unit {r s : ℕ} (C : Matrix (Fin (r+s)) (Fin r) ℤ) (F : Matrix (Fin (r+s)) (Fin s) ℤ)
    (D : Matrix (Fin r) (Fin (r+s)) ℤ) (E : Matrix (Fin s) (Fin (r+s)) ℤ)
    (total : C*D+F*E=1) : IsUnit (joinCols C F).det := by
  let J : Matrix (Fin (r+s)) (Fin (r+s)) ℤ := Fin.addCases D E
  have jl (j : Fin r) : J (Fin.castAdd s j) = D j := Fin.addCases_left j
  have jr (j : Fin s) : J (Fin.natAdd r j) = E j := Fin.addCases_right j
  have h : joinCols C F * J = 1 := by
    ext i j; rw [Matrix.mul_apply,Fin.sum_univ_add]
    simpa only [jl,jr,joinCols,Fin.addCases_left,Fin.addCases_right,Matrix.mul_apply,Matrix.add_apply] using congrFun (congrFun total i) j
  exact .of_mul_eq_one J.det (by simpa only [Matrix.det_mul,Matrix.det_one] using congrArg Matrix.det h)

theorem integral_frame_injective {n r : ℕ} (A : Matrix (Fin n) (Fin r) ℤ) (inj : Function.Injective A.mulVec) :
    Function.Injective (A.map (Int.castRingHom ℝ)).mulVec := by
  have ig : Function.Injective (Aᵀ*A).mulVec := by
    apply (injective_iff_map_eq_zero (Aᵀ*A).toLin').mpr
    intro x hx
    change (Aᵀ*A) *ᵥ x = 0 at hx
    have dot : (A *ᵥ x) ⬝ᵥ (A *ᵥ x) = 0 := by
      have h := congrArg (dotProduct x) hx
      simpa only [← Matrix.mulVec_mulVec,Matrix.dotProduct_mulVec,Matrix.vecMul_transpose,dotProduct_zero] using h
    exact inj ((dotProduct_self_eq_zero.mp dot).trans (Matrix.mulVec_zero _).symm)
  have d := Matrix.nonsingular_iff_det_ne_zero.mp (Matrix.Nonsingular.of_linearIndependent_col (Matrix.mulVec_injective_iff.mp ig))
  have nz : ((Aᵀ*A).map (Int.castRingHom ℝ)).det ≠ 0 := by
    change ((Int.castRingHom ℝ).mapMatrix (Aᵀ*A)).det ≠ 0
    rw [← RingHom.map_det]; change (((Aᵀ*A).det:ℤ):ℝ) ≠ 0; exact_mod_cast d
  intro x y e
  apply Matrix.mulVec_injective_of_det_ne_zero nz
  simp only [Matrix.map_mul,← Matrix.mulVec_mulVec,e]

/-- Dual rows and the complementary primitive kernel have reciprocal covolumes. -/
theorem dual_gram_determinant {r s : ℕ} (L : Square (r+s)) (hl : L.det ≠ 0)
    (C : Matrix (Fin (r+s)) (Fin r) ℝ) (F : Matrix (Fin (r+s)) (Fin s) ℝ)
    (D : Matrix (Fin r) (Fin (r+s)) ℝ) (dc : D*C=1) (df : D*F=0)
    (unit : (joinCols C F).det^2=1) (pd : 0 < ((L*F)ᵀ*(L*F)).det) :
    let Z := (D*L⁻¹)ᵀ
    (Zᵀ*Z).det * L.det^2 = ((L*F)ᵀ*(L*F)).det := by
  dsimp only
  let Y := L*F
  let Z := (D*L⁻¹)ᵀ
  let U := joinCols (L*C) Y
  let V := joinCols Z Y
  have cancel := Matrix.nonsing_inv_mul L (isUnit_iff_ne_zero.mpr hl)
  have eval (k : ℕ) (X : Matrix (Fin (r+s)) (Fin k) ℝ) : (L*X)ᵀ*Z = (D*X)ᵀ := by
    apply Matrix.transpose_injective
    simp only [Z,Matrix.transpose_mul,Matrix.transpose_transpose]
    rw [Matrix.mul_assoc,← Matrix.mul_assoc L⁻¹,cancel,Matrix.one_mul]
  have z : Yᵀ*Z=0 := by rw [show Y=L*F from rfl,eval,df,Matrix.transpose_zero]
  have z' : Zᵀ*Y=0 := by simpa only [Matrix.transpose_mul,Matrix.transpose_transpose,Matrix.transpose_zero] using congrArg Matrix.transpose z
  have uv : U.det * V.det = (Yᵀ*Y).det := by
    rw [← Matrix.det_transpose U,← Matrix.det_mul]
    change ((joinCols (L*C) Y)ᵀ*joinCols Z Y).det = _
    rw [joinCols_gram,Matrix.det_submatrix_equiv_self,z,eval,dc,Matrix.transpose_one,
      Matrix.det_fromBlocks_zero₂₁,Matrix.det_one,one_mul]
  have vv : V.det^2 = (Zᵀ*Z).det*(Yᵀ*Y).det := by
    rw [sq]; nth_rw 1 [← Matrix.det_transpose V]; rw [← Matrix.det_mul]
    change ((joinCols Z Y)ᵀ*joinCols Z Y).det = _
    rw [joinCols_gram,Matrix.det_submatrix_equiv_self,z,z',Matrix.det_fromBlocks_zero₂₁]
  have uu : U.det^2=L.det^2 := by
    change (joinCols (L*C) (L*F)).det^2=_
    rw [← mul_joinCols,Matrix.det_mul,mul_pow,unit,mul_one]
  apply mul_right_cancel₀ pd.ne'
  change (Zᵀ*Z).det*L.det^2*(Yᵀ*Y).det = (Yᵀ*Y).det*(Yᵀ*Y).det
  calc
    _ = U.det^2 * ((Zᵀ*Z).det*(Yᵀ*Y).det) := by rw [uu]; ring
    _ = (U.det*V.det)^2 := by rw [← vv,mul_pow]
    _ = _ := by rw [uv,sq]

theorem gram_trace_power {r : ℕ} (hr : 0 < r) (M : Square r) (hm : M.det ≠ 0) :
    (Mᵀ*M).det ≤ (Mᵀ*M).trace ^ r ∧ 0 < (Mᵀ*M).trace := by
  let P := Mᵀ*M
  have hP : P.PosSemidef := by simpa only [P,Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.posSemidef_conjTranspose_mul_self M
  let e := hP.1.eigenvalues
  have nn (i) : 0 ≤ e i := hP.eigenvalues_nonneg i
  have ep : P.det = ∏ i, e i := by simpa [e] using hP.1.det_eq_prod_eigenvalues
  have et : P.trace = ∑ i, e i := by simpa [e] using hP.1.trace_eq_sum_eigenvalues
  have pos : 0 < P.det := gram_det_pos hm
  have le : P.det ≤ P.trace^r := by
    rw [ep,et]
    have h := Finset.prod_le_prod₀ (s := univ) (f := e) (g := fun _ => ∑ j, e j)
      (fun i _ => nn i) (fun i _ => Finset.single_le_sum (fun j _ => nn j) (Finset.mem_univ i))
    simpa only [Finset.prod_const,Finset.card_univ,Fintype.card_fin] using h
  refine ⟨le,lt_of_le_of_ne (et ▸ Finset.sum_nonneg (fun i _ => nn i)) ?_⟩
  intro h
  rw [← h,zero_pow hr.ne'] at le
  linarith

theorem rectangular_trace (n r : ℕ) (X Y : Matrix (Fin n) (Fin r) ℝ) :
    ((X*Yᵀ)ᵀ*(X*Yᵀ)).trace = ((Xᵀ*X)*(Yᵀ*Y)).trace := by
  simp only [Matrix.transpose_mul,Matrix.transpose_transpose,Matrix.mul_assoc]
  rw [Matrix.trace_mul_comm Y]
  simp only [Matrix.mul_assoc]

theorem two_frame_trace {n r : ℕ} (hr : 0 < r) (X Z : Matrix (Fin n) (Fin r) ℝ)
    (px : (Xᵀ*X).PosDef) (pz : (Zᵀ*Z).PosDef) :
    (Xᵀ*X).det*(Zᵀ*Z).det ≤ ((X*Zᵀ)ᵀ*(X*Zᵀ)).trace^r ∧ 0 < ((X*Zᵀ)ᵀ*(X*Zᵀ)).trace := by
  obtain ⟨U,eu⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp px.posSemidef.nonneg
  obtain ⟨V,ev⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp pz.posSemidef.nonneg
  simp only [Matrix.star_eq_conjTranspose,Matrix.conjTranspose_eq_transpose_of_trivial] at eu ev
  let M := U*Vᵀ
  have det : (Mᵀ*M).det = (Xᵀ*X).det*(Zᵀ*Z).det := by
    simp only [eu,ev,M,Matrix.det_mul,Matrix.det_transpose]; ring
  have nz : M.det ≠ 0 := by
    have pos : 0 < (Mᵀ*M).det := det ▸ mul_pos px.det_pos pz.det_pos
    intro e; simp [Matrix.det_mul,e] at pos
  have trace : ((X*Zᵀ)ᵀ*(X*Zᵀ)).trace = (Mᵀ*M).trace := by
    rw [rectangular_trace,eu,ev,← rectangular_trace]
  rw [trace,← det]; exact gram_trace_power hr M nz

theorem left_inverse_injective {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (D : Matrix (Fin n) (Fin m) ℝ) (h : D*A=1) : Function.Injective A.mulVec := by
  intro x y eq; simpa only [Matrix.mulVec_mulVec,h,Matrix.one_mulVec] using congrArg D.mulVec eq

theorem frame_posDef {m n : ℕ} {A : Matrix (Fin m) (Fin n) ℝ} (inj : Function.Injective A.mulVec) :
    (Aᵀ*A).PosDef := by simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using
      Matrix.PosDef.conjTranspose_mul_self A inj

/-- Conjugating an integral endomorphism bounds its Hilbert–Schmidt norm in terms
of the degrees of its image, its primitive kernel and the full lattice. -/
theorem integral_operator_slope {n : ℕ} (L : Square n) (hl : L.det ≠ 0)
    (A : Matrix (Fin n) (Fin n) ℤ) (anz : A ≠ 0) (p : ℕ → ℝ) (major : FrameMajorant L p)
    (target : ℝ) (full : p n ≤ 2*target) (symm : ∀ r s, r+s=n → p r+p s ≤ 2*target)
    (v : ℝ) (vp : 0 < v)
    (bound : let M := L*realInt A*L⁻¹; L.det^2*(Mᵀ*M).trace ≤ v^2) :
    -Real.log v/2 ≤ target := by
  classical
  obtain ⟨r,C,D,dc,restore,inj⟩ := split_int_matrix_kernel A
  obtain ⟨s,F,E,sz,df,_,ef,total⟩ := complete_int_section C D dc
  have hr : 0 < r := by
    by_contra! h; have e : r=0 := by omega
    subst r; apply anz; rw [← restore]; ext i j; simp [Matrix.mul_apply]
  subst n
  let φ := Int.castRingHom ℝ
  let X := L*(A*C).map φ
  let Y := L*F.map φ
  let Z := (D.map φ*L⁻¹)ᵀ
  have dc' : D.map φ * C.map φ=1 := by rw [← Matrix.map_mul,dc,Matrix.map_one _ (by simp) (by simp)]
  have df' : D.map φ * F.map φ=0 := by rw [← Matrix.map_mul,df,Matrix.map_zero _ (by simp)]
  have ef' : E.map φ * F.map φ=1 := by rw [← Matrix.map_mul,ef,Matrix.map_one _ (by simp) (by simp)]
  have lx (k : ℕ) (V : Matrix (Fin (r+s)) (Fin k) ℝ) (hi : Function.Injective V.mulVec) :
      ((L*V)ᵀ*(L*V)).PosDef := by
    apply frame_posDef
    intro a b e; apply hi; apply Matrix.mulVec_injective_of_det_ne_zero hl
    simpa only [← Matrix.mulVec_mulVec] using e
  have px : (Xᵀ*X).PosDef := lx _ _ (integral_frame_injective _ inj)
  have py : (Yᵀ*Y).PosDef := lx _ _ (left_inverse_injective _ _ ef')
  have dz : (L*C.map φ)ᵀ*Z=1 := by
    apply Matrix.transpose_injective
    simp only [Z,Matrix.transpose_mul,Matrix.transpose_transpose,Matrix.transpose_one,Matrix.mul_assoc]
    rw [← Matrix.mul_assoc L⁻¹,Matrix.nonsing_inv_mul L (isUnit_iff_ne_zero.mpr hl),Matrix.one_mul,dc']
  have pz := frame_posDef (left_inverse_injective Z _ dz)
  have pack : joinCols (C.map φ) (F.map φ) = (joinCols C F).map φ := by
    ext i j; refine Fin.addCases (fun a => ?_) (fun b => ?_) j <;> simp [joinCols]
  have unit : (joinCols (C.map φ) (F.map φ)).det^2=1 := by
    rw [pack]; change (φ.mapMatrix (joinCols C F)).det ^ 2=1
    rw [← RingHom.map_det]
    obtain u|u := Int.isUnit_iff.mp (joinCols_unit C F D E total) <;> simp [u,φ]
  have du := dual_gram_determinant L hl _ _ _ dc' df' unit py.det_pos
  change (Zᵀ*Z).det * L.det^2=(Yᵀ*Y).det at du
  have factor : X*Zᵀ = L*realInt A*L⁻¹ := by
    simp only [X,Z,realInt,RingHom.mapMatrix_apply,Matrix.transpose_transpose,Matrix.mul_assoc]
    rw [← Matrix.mul_assoc ((A*C).map φ),← Matrix.map_mul,restore]
  let t := ((X*Zᵀ)ᵀ*(X*Zᵀ)).trace
  have b : L.det^2*t ≤ v^2 := by simpa only [t,factor] using bound
  obtain ⟨low,tpos⟩ := two_frame_trace hr X Z px pz
  change (Xᵀ*X).det*(Zᵀ*Z).det ≤ t^r at low
  change 0 < t at tpos
  have lg := Real.log_le_log (mul_pos px.det_pos pz.det_pos) low
  rw [Real.log_mul px.det_pos.ne' pz.det_pos.ne',Real.log_pow] at lg
  have ld := congrArg Real.log du
  rw [Real.log_mul pz.det_pos.ne' (pow_ne_zero 2 hl)] at ld
  have lv := (Real.log_le_log_iff (mul_pos (sq_pos_of_ne_zero hl) tpos) (sq_pos_of_pos vp)).mpr b
  rw [Real.log_mul (pow_ne_zero 2 hl) tpos.ne',
    show Real.log (v^2) = 2*Real.log v by rw [Real.log_pow]; norm_num] at lv
  have bx := major r (A*C) px.det_pos
  have by' := major s F py.det_pos
  change -Real.log (Xᵀ*X).det/2 ≤ p r at bx
  change -Real.log (Yᵀ*Y).det/2 ≤ p s at by'
  have bg := major (r+s) 1 (by simpa using gram_det_pos hl)
  have gr : (Lᵀ*L).det = L.det^2 := by simp [Matrix.det_mul,sq]
  change -Real.log ((L*((1 : Matrix (Fin (r+s)) (Fin (r+s)) ℤ).map (Int.castRingHom ℝ)))ᵀ*(L*((1 : Matrix (Fin (r+s)) (Fin (r+s)) ℤ).map (Int.castRingHom ℝ)))).det/2 ≤ p (r+s) at bg
  simp only [Matrix.map_one (Int.castRingHom ℝ) (by simp) (by simp),Matrix.mul_one,gr] at bg
  have h1 : (1:ℝ) ≤ r := by exact_mod_cast hr
  have hs := symm r s rfl
  by_contra! fail
  nlinarith only [lg,ld,bx,by',hs, mul_le_mul_of_nonneg_left lv (zero_le_one.trans h1),
    mul_le_mul_of_nonneg_left (bg.trans full) (sub_nonneg.mpr h1),
    mul_lt_mul_of_pos_left fail (zero_lt_one.trans_le h1)]

end DeGalaxify
