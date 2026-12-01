module
public import DeGalaxify.ExteriorPresentation

@[expose] public section
open Matrix Module
namespace DeGalaxify

/-- Complete any integral section to a basis, keeping its kernel as the other summand. -/
theorem complete_int_section {n r : ℕ} (C : Matrix (Fin n) (Fin r) ℤ)
    (D : Matrix (Fin r) (Fin n) ℤ) (section_id : D*C=1) :
    ∃ (s : ℕ) (F : Matrix (Fin n) (Fin s) ℤ) (E : Matrix (Fin s) (Fin n) ℤ),
      r+s = n ∧ D*F = 0 ∧ E*C = 0 ∧ E*F = 1 ∧ C*D+F*E = 1 := by
  classical
  let d := D.toLin'
  let c := C.toLin'
  have dc (u) : d (c u) = u := by
    simp only [d,c,Matrix.toLin'_apply,Matrix.mulVec_mulVec,section_id,Matrix.one_mulVec]
  obtain ⟨s,b⟩ := (LinearMap.ker d).basisOfPid (Pi.basisFun ℤ (Fin n))
  let f := (LinearMap.ker d).subtype.comp b.equivFun.symm.toLinearMap
  let j : (Fin n → ℤ) →ₗ[ℤ] LinearMap.ker d :=
    (LinearMap.id-c.comp d).codRestrict _ (by intro x; change d (x-c (d x)) = 0; rw [map_sub,dc,sub_self])
  let e := b.equivFun.toLinearMap.comp j
  have fe (x) : f (e x) = x-c (d x) := by
    change (b.equivFun.symm (b.equivFun (j x)) : LinearMap.ker d).val = _
    rw [LinearEquiv.symm_apply_apply]; rfl
  have df (u) : d (f u) = 0 := (b.equivFun.symm u).property
  have ef (u) : e (f u) = u := by
    change b.equivFun (j (f u)) = u
    apply b.equivFun.symm.injective
    rw [LinearEquiv.symm_apply_apply]
    apply Subtype.ext
    change f u - c (d (f u)) = f u
    rw [df,map_zero,sub_zero]
  have ec (u) : e (c u) = 0 := by
    change b.equivFun (j (c u)) = 0
    apply (map_eq_zero_iff _ b.equivFun.injective).mpr
    apply Subtype.ext
    change c u - c (d (c u)) = 0
    rw [dc,sub_self]
  let eqv : ((Fin r → ℤ) × (Fin s → ℤ)) ≃ₗ[ℤ] (Fin n → ℤ) :=
    LinearEquiv.ofBijective (c.coprod f) (by
      constructor
      · rintro ⟨x,y⟩ ⟨x',y'⟩ h
        change c x+f y = c x'+f y' at h
        exact Prod.ext (by simpa only [map_add,dc,df,add_zero] using congrArg d h)
          (by simpa only [map_add,ec,ef,zero_add] using congrArg e h)
      · intro x; exact ⟨(d x,e x),by change c (d x) + f (e x) = x; rw [fe]; abel⟩)
  refine ⟨s,LinearMap.toMatrix' f,LinearMap.toMatrix' e,by simpa using eqv.finrank_eq,?_,?_,?_,?_⟩
  all_goals apply Matrix.toLin'.injective; apply LinearMap.ext; intro x
  · simpa only [Matrix.toLin'_apply,← Matrix.mulVec_mulVec,LinearMap.toMatrix'_mulVec,Matrix.zero_mulVec,d] using df x
  · simpa only [Matrix.toLin'_apply,← Matrix.mulVec_mulVec,LinearMap.toMatrix'_mulVec,Matrix.zero_mulVec,c] using ec x
  · simpa only [Matrix.toLin'_apply,← Matrix.mulVec_mulVec,LinearMap.toMatrix'_mulVec,Matrix.one_mulVec] using ef x
  · simp only [Matrix.toLin'_apply,Matrix.add_mulVec,← Matrix.mulVec_mulVec,LinearMap.toMatrix'_mulVec,Matrix.one_mulVec]
    change c (d x) + f (e x) = x
    rw [fe]; abel

/-- The full unimodular change of integer basis with the image coordinates first. -/
theorem split_int_matrix_kernel_basis {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℤ) :
    ∃ (r s : ℕ) (h : r+s=n) (P : Matrix (Fin n) (Fin n) ℤ),
      IsUnit P ∧ (∀ i j, (A*P) i ((Fin.natAdd r j).cast h) = 0) ∧
      Function.Injective (((A*P).submatrix id (fun i : Fin r => (Fin.castAdd s i).cast h)).map
        (Int.castRingHom ℚ)).mulVec := by
  classical
  obtain ⟨r,C,D,dc,fix,inj⟩ := split_int_matrix_kernel A
  obtain ⟨s,F,E,size,df,ec,ef,total⟩ := complete_int_section C D dc
  subst n
  let P : Matrix (Fin (r+s)) (Fin (r+s)) ℤ := fun i => Fin.addCases (C i) (F i)
  let J : Matrix (Fin (r+s)) (Fin (r+s)) ℤ := Fin.addCases D E
  have jl (j : Fin r) : J (Fin.castAdd s j) = D j := Fin.addCases_left j
  have jr (j : Fin s) : J (Fin.natAdd r j) = E j := Fin.addCases_right j
  have pj : P*J = 1 := by
    ext i j
    have t := congrFun (congrFun total i) j
    rw [Matrix.mul_apply,Fin.sum_univ_add]
    simpa only [Matrix.mul_apply,jl,jr,P,Fin.addCases_left,Fin.addCases_right,Matrix.add_apply] using t
  have lf (i : Fin m) (j : Fin r) : (A*P) i (Fin.castAdd s j) = (A*C) i j := by
    rw [Matrix.mul_apply,Matrix.mul_apply]; simp [P]
  have rf (i : Fin m) (j : Fin s) : (A*P) i (Fin.natAdd r j) = 0 := by
    have f : A*F=0 := by calc
      A*F = (A*C*D)*F := congrArg (·*F) fix.symm
      _ = 0 := by rw [Matrix.mul_assoc,df,Matrix.mul_zero]
    rw [Matrix.mul_apply]; simpa [Matrix.mul_apply,P] using congrFun (congrFun f i) j
  refine ⟨r,s,rfl,P,(Matrix.isUnit_iff_isUnit_det P).mpr (.of_mul_eq_one J.det (by simpa only [Matrix.det_mul,Matrix.det_one] using congrArg Matrix.det pj)),rf,?_⟩
  have rep : (A*P).submatrix id (fun i : Fin r => (Fin.castAdd s i).cast rfl) = A*C := by
    ext i j; exact lf i j
  rw [rep]
  apply (injective_iff_map_eq_zero ((A*C).map (Int.castRingHom ℚ)).toLin').mpr
  intro x hx
  obtain ⟨b, hb⟩ := IsLocalization.exist_integer_multiples_of_finite (nonZeroDivisors ℤ) x
  choose z hz using hb
  have clear (i) : ((z i : ℤ) : ℚ) = (b.val:ℚ)*x i := by simpa [zsmul_eq_mul] using hz i
  have eq : (A*C) *ᵥ z = 0 := by
    funext i
    apply Int.cast_injective (α := ℚ)
    have t := congrFun hx i
    change (((A*C).map (Int.castRingHom ℚ)) *ᵥ x) i = 0 at t
    simp only [Matrix.mulVec,dotProduct,Matrix.map_apply,Int.coe_castRingHom] at t
    simp only [Matrix.mulVec,dotProduct,Int.cast_sum,Int.cast_mul,clear,Pi.zero_apply,Int.cast_zero]
    simpa only [Finset.mul_sum,mul_left_comm,mul_zero] using congrArg ((b.val:ℚ) * ·) t
  have zero := inj (eq.trans (Matrix.mulVec_zero _).symm)
  have nz : (b.val : ℚ) ≠ 0 := by exact_mod_cast nonZeroDivisors.ne_zero b.property
  funext i
  apply (mul_eq_zero.mp ?_).resolve_left nz
  rw [← clear,zero]; simp

end DeGalaxify
