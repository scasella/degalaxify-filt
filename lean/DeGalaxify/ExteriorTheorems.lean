module
public import DeGalaxify.ExteriorVolumes
public import DeGalaxify.ExteriorSimple
public import DeGalaxify.HitchinMatrix

@[expose] public section
open Finset Matrix
namespace DeGalaxify
set_option maxHeartbeats 2000000

theorem hitchinK_cast (w : Fin 20 → ℤ) :
    hitchinK (fun i => (w i : ℝ)) = realInt (hitchinK w) := by
  ext i j
  change hitchinK (fun t => (w t : ℝ)) i j = ((hitchinK w i j : ℤ) : ℝ)
  fin_cases i <;> fin_cases j <;> simp [hitchinK]

/-- The integral nilpotent Hitchin matrix is divisible by two, including on its diagonal. -/
theorem nilpotent_hitchin_even (w : Fin 20 → ℤ) (h : hitchinLambda w=0) (i j : Fin 6) :
    2 ∣ hitchinK w i j := by
  by_cases ij : i=j
  · subst j
    let K := hitchinK w
    have zero : ∑ j, K i j*K j i = 0 := by
      simpa only [Matrix.mul_apply,h,zero_smul,Matrix.zero_apply] using congrFun (congrFun (hitchin_sq_scalar w) i) i
    have rest : 2 ∣ ∑ j ∈ univ.erase i, K i j*K j i :=
      Finset.dvd_sum fun j hj => dvd_mul_of_dvd_right (hitchin_offdiag_even w (Finset.ne_of_mem_erase hj)) _
    have decomp := Finset.add_sum_erase univ (fun j => K i j*K j i) (mem_univ i)
    rw [zero] at decomp
    obtain ⟨d,hd⟩ := rest
    have sq : (K i i*K i i)%2=0 := Int.dvd_iff_emod_eq_zero.mp ⟨-d,by linarith⟩
    rw [Int.mul_emod] at sq
    have low := Int.emod_nonneg (K i i) (by decide +kernel : (2:ℤ) ≠ 0)
    have up := Int.emod_lt_of_pos (K i i) (by decide +kernel : (0:ℤ) < 2)
    apply Int.dvd_iff_emod_eq_zero.mpr
    change (K i i)%2=0
    by_contra ne
    have e : K i i%2=1 := by omega
    norm_num [e] at sq
  · exact hitchin_offdiag_even w ij

theorem wedge₃_injective (L : Square 6) (hl : L.det ≠ 0) : Function.Injective (wedge₃ L).mulVec := by
  apply left_inverse_injective _ (wedge₃ L⁻¹)
  rw [← wedge₃_mul,Matrix.nonsing_inv_mul L (isUnit_iff_ne_zero.mpr hl)]
  ext i j; exact minor_one i j

theorem threeNormSq_pos (w : Fin 20 → ℝ) (h : w ≠ 0) : 0 < threeNormSq w := by
  obtain ⟨i,hi⟩ : ∃ i,w i≠0 := Function.ne_iff.mp h
  exact lt_of_lt_of_le (sq_pos_of_ne_zero hi) (Finset.single_le_sum (f := fun j => (w j)^2)
    (fun j _ => sq_nonneg _) (Finset.mem_univ i))

theorem frobeniusSq_trace (M : Square 6) : frobeniusSq M = (M*Mᵀ).trace := by
  simp [frobeniusSq,Matrix.trace,Matrix.diag,Matrix.mul_apply,sq]

theorem six_chords (p : ℕ → ℝ) (p0 : p 0=0)
    (conc : ∀ i, i+2 ≤ 6 → p i+p (i+2) ≤ 2*p (i+1)) :
    p 6 ≤ 2*p 3 ∧ ∀ r s, r+s=6 → p r+p s ≤ 2*p 3 := by
  have c0 := conc 0 (by decide +kernel)
  have c1 := conc 1 (by decide +kernel)
  have c2 := conc 2 (by decide +kernel)
  have c3 := conc 3 (by decide +kernel)
  have c4 := conc 4 (by decide +kernel)
  norm_num at c0 c1 c2 c3 c4
  refine ⟨by linarith,?_⟩
  intro r s eq
  have h : r ≤ 6 := by omega
  interval_cases r <;> obtain rfl : s=_ := Nat.eq_sub_of_add_eq' eq <;> norm_num <;> linarith

/-- Every nonzero integral trivector satisfies the rank-three polygon bound. -/
theorem hitchin_exterior_slope_unconditional (L : Square 6) (hl : L.det ≠ 0)
    (w : Fin 20 → ℤ) (nw : w ≠ 0) (p : ℕ → ℝ) (p0 : p 0 = 0)
    (conc : ∀ i, i+2 ≤ 6 → p i + p (i+2) ≤ 2*p (i+1)) (major : FrameMajorant L p) :
    exteriorDegree (wedge₃ L *ᵥ fun i => (w i : ℝ)) ≤ p 3 := by
  by_cases hk : hitchinK w=0
  · exact zero_hitchin_slope L hl w nw hk p major
  obtain ⟨full,symm⟩ := six_chords p p0 conc
  by_cases hdis : hitchinLambda w=0
  · let J : Matrix (Fin 6) (Fin 6) ℤ := fun i j => hitchinK w j i / 2
    have jf :  (hitchinK w)ᵀ = (2:ℤ) • J := by
      ext i j
      change hitchinK w j i=2*(hitchinK w j i/2)
      rw [mul_comm,Int.ediv_mul_cancel (nilpotent_hitchin_even w hdis j i)]
    have jnz : J ≠ 0 := by
      intro e; apply hk; apply Matrix.transpose_injective
      rw [jf,e,smul_zero,Matrix.transpose_zero]
    let v := wedge₃ L *ᵥ fun i => (w i : ℝ)
    have vn : v ≠ 0 := by
      intro e
      have hw := wedge₃_injective L hl (e.trans (Matrix.mulVec_zero _).symm)
      apply nw; funext i
      have e' : (w i : ℝ)=0 := congrFun hw i
      exact_mod_cast e'
    have jac : (hitchinK v)ᵀ = (2*L.det) • (L*realInt J*L⁻¹) := by
      have rj : (realInt (hitchinK w))ᵀ = (2:ℝ) • realInt J := by
        ext i j
        have e := congrFun (congrFun jf i) j
        change hitchinK w j i = 2*J i j at e
        change ((hitchinK w j i:ℤ):ℝ) = 2*(J i j:ℝ)
        exact_mod_cast e
      have eq := congrArg Matrix.transpose (hitchinK_equivariance L (fun i => (w i:ℝ)))
      change (Lᵀ*hitchinK v)ᵀ = (L.det • (hitchinK (fun i => (w i : ℝ))*Lᵀ))ᵀ at eq
      simp only [Matrix.transpose_mul,Matrix.transpose_smul,Matrix.transpose_transpose,hitchinK_cast,rj,
        Matrix.mul_smul,smul_smul] at eq
      have e := congrArg (·*L⁻¹) eq
      simpa only [Matrix.mul_assoc,Matrix.mul_nonsing_inv L (isUnit_iff_ne_zero.mpr hl),Matrix.mul_one,
        Matrix.smul_mul,mul_comm L.det 2] using e
    have bd := hitchin_frobenius_bound v
    rw [frobeniusSq_trace] at bd
    let M := L*realInt J*L⁻¹
    have t : (hitchinK v*(hitchinK v)ᵀ).trace = (2*L.det)^2*(Mᵀ*M).trace := by
      nth_rw 1 [← Matrix.transpose_transpose (hitchinK v)]
      rw [jac,Matrix.transpose_smul,Matrix.smul_mul,Matrix.mul_smul,Matrix.trace_smul,Matrix.trace_smul]
      simp only [smul_eq_mul]; ring
    rw [t] at bd
    exact integral_operator_slope L hl J jnz p major (p 3) full symm (threeNormSq v) (threeNormSq_pos v vn)
      (by change L.det^2*(Mᵀ*M).trace ≤ (threeNormSq v)^2; nlinarith only [bd,sq_nonneg (threeNormSq v)])
  · have bg := major 6 1 (by simpa using gram_det_pos hl)
    change -Real.log ((L*((1:Matrix (Fin 6) (Fin 6) ℤ).map (Int.castRingHom ℝ)))ᵀ*(L*((1:Matrix (Fin 6) (Fin 6) ℤ).map (Int.castRingHom ℝ)))).det/2 ≤ p 6 at bg
    simp only [Matrix.map_one (Int.castRingHom ℝ) (by simp) (by simp),Matrix.mul_one] at bg
    have bound := stable_slope L w hl hdis
    unfold volumeDegree at bound
    linarith [Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)]

/-- The Phase 4 tags refer to a fixed orthonormal coordinate frame. The unit vector
e₃₄₅ already shows why a uniform tag in the original frame is too strong. -/
theorem fixed_frame_presentation_obstruction :
    ¬ ExteriorPresentation (fun _ => 0) (Pi.single (19 : Fin 20) (1 : ℝ)) := by
  have exclude : ∀ w, ExteriorPresentation (fun _ => 0) w → w 0=0 → exteriorDegree w=0 → False := by
    intro w pres
    cases pres with
    | decomposable w A b hb hn eq _ =>
      intro h _
      exact mul_ne_zero (by exact_mod_cast hb) hn (eq.symm.trans h)
    | rankFive w l A B hl ha hb sk coeff one five =>
      intro _ d
      have z := rank_five_slope w hl A B ha hb sk coeff
      linarith [Real.log_pos (by norm_num : (1:ℝ)<2)]
    | nilpotent w A B C ha hb hc coeff three six =>
      intro _ d
      have z := nilpotent_slope w A B C ha hb hc coeff
      linarith [Real.log_pos (by norm_num : (1:ℝ)<3)]
    | stable A w ha hw six =>
      intro _ d
      have z := stable_slope A w ha hw
      linarith [Real.log_pos (by norm_num : (1:ℝ)<2)]
  intro h
  apply exclude _ h
  · simp
  · simp [exteriorDegree,threeNormSq,Pi.single_apply]

end DeGalaxify
