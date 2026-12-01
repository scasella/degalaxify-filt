module
public import DeGalaxify.ExteriorCharts

@[expose] public section
open Matrix Finset Module
namespace DeGalaxify

theorem minors₃_det {S : Type*} [CommRing S] (X : Matrix (Fin 6) (Fin 3) S) (t : Fin 20) :
    minors₃ X t = (X.submatrix (triples t) id).det := by rw [Matrix.det_fin_three]; rfl

noncomputable def fullThree : Subsets 3 3 :=
  Set.powersetCard.ofFinEmbEquiv (OrderIso.refl (Fin 3)).toOrderEmbedding

theorem fullThree_rows : ((orderedRows fullThree) : Fin 3 → Fin 3) = id :=
  congrArg DFunLike.coe (Set.powersetCard.ofFinEmbEquiv.symm_apply_apply (OrderIso.refl (Fin 3)).toOrderEmbedding)

theorem triple_rows (t : Fin 20) : ((orderedRows (tripleEquiv t)) : Fin 3 → Fin 6) = triples t :=
  congrArg DFunLike.coe (sortedTriple t)

theorem minors₃_mul {S : Type*} [CommRing S] (L : Matrix (Fin 6) (Fin 6) S)
    (X : Matrix (Fin 6) (Fin 3) S) : minors₃ (L*X) = wedge₃ L *ᵥ minors₃ X := by
  funext t
  have h := congrFun (congrFun (compound_mul 3 L X) (tripleEquiv t)) fullThree
  rw [Matrix.mul_apply,← Equiv.sum_comp tripleEquiv] at h
  simpa only [Matrix.mulVec,dotProduct,compound,fullThree_rows,triple_rows,
    minors₃,wedge₃,Matrix.det_fin_three,det₃] using h

theorem minors₃_norm (X : Matrix (Fin 6) (Fin 3) ℝ) : threeNormSq (minors₃ X) = (Xᵀ*X).det := by
  have e := weighted_gram_det (fun _ : Fin 6 => (1 : ℝ)) X
  rw [← Equiv.sum_comp tripleEquiv] at e
  simpa only [threeNormSq,minors₃_det,Matrix.diagonal_one,Matrix.mul_one,Finset.prod_const_one,
    one_mul,triple_rows] using e.symm

theorem minors₃_pair {S : Type*} [CommRing S] (D : Matrix (Fin 3) (Fin 6) S)
    (X : Matrix (Fin 6) (Fin 3) S) :
    (D*X).det = ∑ t, (D.submatrix id (triples t)).det * minors₃ X t := by
  have e := congrFun (congrFun (compound_mul 3 D X) fullThree) fullThree
  rw [Matrix.mul_apply,← Equiv.sum_comp tripleEquiv] at e
  simpa only [compound,fullThree_rows,triple_rows,minors₃_det,Matrix.submatrix_id_id] using e

theorem minors₃_right_mul {S : Type*} [CommRing S] (X : Matrix (Fin 6) (Fin 3) S)
    (M : Matrix (Fin 3) (Fin 3) S) (t : Fin 20) : minors₃ (X*M) t = minors₃ X t * M.det := by
  rw [minors₃_det,minors₃_det,← Matrix.det_mul]
  congr 1

/-- Saturation replaces a rationally decomposable integral trivector by an integral frame and its content. -/
theorem saturate_trivector (w : Fin 20 → ℤ) (hw : w ≠ 0) (a : ℤ) (ha : a ≠ 0)
    (X : Matrix (Fin 6) (Fin 3) ℤ) (hx : ∀ t, minors₃ X t = a*w t) :
    ∃ (B : Matrix (Fin 6) (Fin 3) ℤ) (D : Matrix (Fin 3) (Fin 6) ℤ) (b : ℤ),
       D*B=1 ∧ b ≠ 0 ∧ ∀ t, w t = b*minors₃ B t := by
  classical
  obtain ⟨t,ht⟩ : ∃ t, w t ≠ 0 := Function.ne_iff.mp hw
  have det : (X.submatrix (triples t) id).det ≠ 0 := by rw [← minors₃_det,hx]; exact mul_ne_zero ha ht
  have xinj : Function.Injective X.mulVec := by
    intro v z h
    apply Matrix.mulVec_injective_of_det_ne_zero det
    exact funext fun i => congrFun h (triples t i)
  obtain ⟨r,C,D,left,restore,ind⟩ := split_int_matrix_kernel Xᵀ
  have back : Dᵀ*(Cᵀ*X)=X := by simpa only [Matrix.transpose_mul,Matrix.transpose_transpose] using congrArg Matrix.transpose restore
  have inj : Function.Injective (Cᵀ*X).mulVec := by
    intro v z h; apply xinj
    simpa only [Matrix.mulVec_mulVec,back] using congrArg Dᵀ.mulVec h
  have le : r ≤ 3 := by simpa using (Matrix.mulVec_injective_iff.mp ind).fintype_card_le_finrank
  have ge : 3 ≤ r := by simpa using (Matrix.mulVec_injective_iff.mp inj).fintype_card_le_finrank
  obtain rfl : r=3 := le_antisymm le ge
  let B := Dᵀ
  let J := Cᵀ
  let M := Cᵀ*X
  have jb : J*B=1 := by simpa only [Matrix.transpose_mul,Matrix.transpose_one] using congrArg Matrix.transpose left
  let b := ∑ s, (J.submatrix id (triples s)).det * w s
  have formula (s) : minors₃ B s * M.det = a*w s := by rw [← minors₃_right_mul,show B*M=X from back,hx]
  have content : a*b = M.det := by
    calc
      a*b = ∑ s, (J.submatrix id (triples s)).det * (a*w s) := by simp only [b,Finset.mul_sum,mul_left_comm]
      _ = (∑ s, (J.submatrix id (triples s)).det * minors₃ B s) * M.det := by simp only [← formula,Finset.sum_mul,mul_assoc]
      _ = M.det := by rw [← minors₃_pair,jb,Matrix.det_one,one_mul]
  have rep (s) : w s=b*minors₃ B s := by
    apply mul_left_cancel₀ ha
    calc
      a*w s = minors₃ B s*M.det := (formula s).symm
      _ = a*(b*minors₃ B s) := by rw [← content]; ring
  exact ⟨B,J,b,jb,fun e => ht (by rw [rep,e,zero_mul]),rep⟩

theorem zero_hitchin_integral_support (w : Fin 20 → ℤ) (hw : w ≠ 0) (hk : hitchinK w=0) :
    ∃ (B : Matrix (Fin 6) (Fin 3) ℤ) (D : Matrix (Fin 3) (Fin 6) ℤ) (b : ℤ),
       D*B=1 ∧ b ≠ 0 ∧ ∀ t, w t = b*minors₃ B t := by
  obtain ⟨t,ht⟩ : ∃ t, w t ≠ 0 := Function.ne_iff.mp hw
  exact saturate_trivector w hw _ (pow_ne_zero 2 ht) (chartFrame w t) (zero_hitchin_minors w hk t)

theorem zero_hitchin_slope (L : Square 6) (hL : L.det ≠ 0) (w : Fin 20 → ℤ)
    (hw : w ≠ 0) (hk : hitchinK w=0) (p : ℕ → ℝ) (major : FrameMajorant L p) :
    exteriorDegree (wedge₃ L *ᵥ fun i => (w i : ℝ)) ≤ p 3 := by
  obtain ⟨B,D,b,jb,bnz,rep⟩ := zero_hitchin_integral_support w hw hk
  let X := B.map (Int.castRingHom ℝ)
  have left : D.map (Int.castRingHom ℝ)*X=1 := by
    rw [← Matrix.map_mul,jb,Matrix.map_one _ (by simp) (by simp)]
  have inj : Function.Injective (L*X).mulVec := by
    intro y z e
    have h := Matrix.mulVec_injective_of_det_ne_zero hL (by simpa only [← Matrix.mulVec_mulVec] using e)
    simpa only [Matrix.mulVec_mulVec,left,Matrix.one_mulVec] using congrArg (D.map (Int.castRingHom ℝ)).mulVec h
  have pos : ((L*X)ᵀ*(L*X)).PosDef := by
    simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.PosDef.conjTranspose_mul_self _ inj
  have scaled : (fun i => (w i : ℝ)) = (b:ℝ) • minors₃ X := by
    funext i
    simp only [Pi.smul_apply,smul_eq_mul,rep,minors₃,Int.cast_mul,det₃_cast]; rfl
  have bound := major 3 B pos.det_pos
  change -Real.log ((L*X)ᵀ*(L*X)).det/2 ≤ p 3 at bound
  rw [scaled,Matrix.mulVec_smul,← minors₃_mul]
  have norm : threeNormSq ((b:ℝ) • minors₃ (L*X)) = (b:ℝ)^2*((L*X)ᵀ*(L*X)).det := by
    rw [← minors₃_norm]; simp only [threeNormSq,Pi.smul_apply,smul_eq_mul,mul_pow,Finset.mul_sum]
  rw [exteriorDegree,norm]
  have big : (1:ℝ) ≤ (b:ℝ)^2 := by
    have e := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 1) (integral_abs_one bnz) 2
    simpa only [one_pow,sq_abs] using e
  linarith [Real.log_le_log pos.det_pos (le_mul_of_one_le_left pos.det_pos.le big)]

end DeGalaxify
