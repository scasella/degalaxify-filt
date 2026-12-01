module
public import DeGalaxify.HitchinEquivariance
-- Serialize project elaboration to bound aggregate resident memory on the target Mac.
import DeGalaxify.ExteriorCounterexample

@[expose] public section
open Matrix Finset
open scoped BigOperators ComplexOrder
namespace DeGalaxify

abbrev Square (n : ℕ) := Matrix (Fin n) (Fin n) ℝ
noncomputable def volumeDegree {n : ℕ} (A : Square n) := -Real.log (Aᵀ*A).det / 2
noncomputable def exteriorDegree (w : Fin 20 → ℝ) := -Real.log (threeNormSq w)/2

theorem gram_det_pos {n : ℕ} {A : Square n} (hn : A.det ≠ 0) : 0 < (Aᵀ*A).det := by
  simpa only [Matrix.det_mul, Matrix.det_transpose] using mul_self_pos.mpr hn

theorem threeNormSq_nonneg (w : Fin 20 → ℝ) : 0 ≤ threeNormSq w := sum_nonneg fun _ _ => sq_nonneg _

theorem integral_abs_one {a : ℤ} (ha : a ≠ 0) : (1:ℝ) ≤ |(a:ℝ)| := by
  exact_mod_cast (show (1:ℤ) ≤ |a| by have := abs_pos.mpr ha; omega)

/-- The first adapted coordinate is the volume of the integral support times its integer content. -/
theorem decomposable_slope (w : Fin 20 → ℝ) (A : Square 3) (a : ℤ) (hn : A.det ≠ 0)
    (ha : a ≠ 0) (coord : w 0 = (a:ℝ)*A.det) : exteriorDegree w ≤ volumeDegree A := by
  have hc := single_le_sum (s := univ) (f := fun t => (w t)^2) (fun t _ => sq_nonneg _) (mem_univ 0)
  have hsq := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 1) (integral_abs_one ha) 2
  rw [sq_abs] at hsq
  have le : (Aᵀ*A).det ≤ threeNormSq w := by
    rw [coord,mul_pow] at hc
    rw [Matrix.det_mul, Matrix.det_transpose]
    change _ ≤ ∑ t, (w t)^2
    nlinarith [mul_le_mul_of_nonneg_right hsq (sq_nonneg A.det)]
  unfold exteriorDegree volumeDegree
  linarith [Real.log_le_log (gram_det_pos hn) le]

/-- The six coordinates containing the common line in its five-dimensional support. -/
def rankFiveBlock (w : Fin 20 → ℝ) : Square 4 :=
  !![0, w 0, w 1, w 2; -w 0, 0, w 4, w 5; -w 1, -w 4, 0, w 7; -w 2, -w 5, -w 7, 0]

theorem rank_five_projection (w : Fin 20 → ℝ) : bivectorNormSq (rankFiveBlock w) ≤ threeNormSq w := by
  norm_num [bivectorNormSq, threeNormSq, rankFiveBlock, Fin.sum_univ_succ]
  linarith only [sq_nonneg (w 3),sq_nonneg (w 6),sq_nonneg (w 8),sq_nonneg (w 9),
    sq_nonneg (w 10),sq_nonneg (w 11),sq_nonneg (w 12),sq_nonneg (w 13),sq_nonneg (w 14),
    sq_nonneg (w 15),sq_nonneg (w 16),sq_nonneg (w 17),sq_nonneg (w 18),sq_nonneg (w 19)]

theorem rank_five_slope (w : Fin 20 → ℝ) {l : ℝ} (hl : 0 < l) (A : Square 4)
    (B : Matrix (Fin 4) (Fin 4) ℤ) (hA : A.det ≠ 0) (hB : B.det ≠ 0) (skew : Bᵀ = -B)
    (coord : rankFiveBlock w = l • (A * realInt B * Aᵀ)) :
    exteriorDegree w ≤ (-Real.log l + (-Real.log l + volumeDegree A))/2 - Real.log 2 / 2 := by
  let M := A * realInt B * Aᵀ
  have hs : Mᵀ = -M := by
    have hb : (realInt B)ᵀ = -realInt B := by
      ext i j
      change ((B j i : ℤ) : ℝ) = -(B i j : ℝ)
      exact_mod_cast congrFun (congrFun skew i) j
    simp only [M, Matrix.transpose_mul, Matrix.transpose_transpose, hb, neg_mul, mul_neg, mul_assoc]
  have scale : bivectorNormSq (l • M) = l^2 * bivectorNormSq M := by
    simp only [bivectorNormSq, Finset.mul_sum, Matrix.smul_apply, smul_eq_mul, mul_pow, mul_ite, mul_zero]
  have proj := rank_five_projection w
  rw [coord, scale, bivector_norm_trace hs] at proj
  have norm := gram_det_mean (k := 2) (by decide +kernel) M
  have nz : M.det ≠ 0 := by
    have h : (realInt B).det = (B.det:ℝ) := ((Int.castRingHom ℝ).map_det B).symm
    simp only [M, Matrix.det_mul, Matrix.det_transpose,h]
    exact mul_ne_zero (mul_ne_zero hA (by exact_mod_cast hB)) hA
  have pos : 0 < (Mᵀ*M).trace / 2 :=
    lt_of_lt_of_le (mul_pos (by norm_num) (Real.rpow_pos_of_pos (abs_pos.mpr nz) _)) norm
  have logs := Real.log_le_log (mul_pos (sq_pos_of_pos hl) pos) proj
  rw [Real.log_mul (sq_pos_of_pos hl).ne' pos.ne', Real.log_pow] at logs
  have h := gram_log_bound (k := 2) (by decide +kernel) A B hB hA
  change Real.log (2:ℝ) + Real.log (Aᵀ*A).det/2 ≤ Real.log ((Mᵀ*M).trace/2) at h
  unfold exteriorDegree volumeDegree
  norm_num only [Nat.cast_ofNat] at logs
  linarith

/-- Projection onto two support factors and one quotient factor, in signed cofactor coordinates. -/
def mixedBlock (w : Fin 20 → ℝ) : Square 3 :=
  !![w 10, w 11, w 12; -w 4, -w 5, -w 6; w 1, w 2, w 3]

theorem mixed_projection (w : Fin 20 → ℝ) : ((mixedBlock w)ᵀ * mixedBlock w).trace ≤ threeNormSq w := by
  norm_num [threeNormSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, mixedBlock, Fin.sum_univ_succ]
  nlinarith only [sq_nonneg (w 0),sq_nonneg (w 7),sq_nonneg (w 8),sq_nonneg (w 9),sq_nonneg (w 13),
    sq_nonneg (w 14),sq_nonneg (w 15),sq_nonneg (w 16),sq_nonneg (w 17),sq_nonneg (w 18),sq_nonneg (w 19)]

theorem gram_three_log (M : Square 3) (hn : M.det ≠ 0) :
    Real.log 3 + 2*Real.log |M.det| / 3 ≤ Real.log (Mᵀ*M).trace ∧ 0 < (Mᵀ*M).trace := by
  let P := Mᵀ*M
  have hP : P.PosSemidef := by simpa [P, Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_conjTranspose_mul_self M
  have h := Real.geom_mean_le_arith_mean univ (fun _ : Fin 3 => (1:ℝ)) hP.1.eigenvalues
    (by simp) (by norm_num) (fun i _ => hP.eigenvalues_nonneg i)
  have ep : P.det = ∏ i, hP.1.eigenvalues i := by simpa using hP.1.det_eq_prod_eigenvalues
  have et : P.trace = ∑ i, hP.1.eigenvalues i := by simpa using hP.1.trace_eq_sum_eigenvalues
  norm_num only [Real.rpow_one, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_ofNat, mul_one, ← ep, ← et] at h
  rw [le_div_iff₀ (by norm_num)] at h
  have pd : 0 < P.det := gram_det_pos hn
  have hpos : 0 < P.det ^ (1/3:ℝ) * 3 := mul_pos (Real.rpow_pos_of_pos pd _) (by norm_num)
  have logs := Real.log_le_log hpos h
  rw [Real.log_mul (Real.rpow_pos_of_pos pd _).ne' (by norm_num), Real.log_rpow pd] at logs
  have ed : P.det = |M.det|^2 := by simp [P, Matrix.det_mul, sq]
  rw [ed,Real.log_pow] at logs
  exact ⟨by convert logs using 1; ring, hpos.trans_le h⟩

theorem nilpotent_slope (w : Fin 20 → ℝ) (A B : Square 3) (C : Matrix (Fin 3) (Fin 3) ℤ)
    (hA : A.det ≠ 0) (hB : B.det ≠ 0) (hC : C.det ≠ 0)
    (coord : mixedBlock w = A.adjugateᵀ * realInt C * Bᵀ) :
    exteriorDegree w ≤ (volumeDegree A + (volumeDegree A + volumeDegree B))/3 - Real.log 3/2 := by
  have hc : (realInt C).det = (C.det:ℝ) := ((Int.castRingHom ℝ).map_det C).symm
  have ed : (mixedBlock w).det = A.det^2 * (C.det:ℝ) * B.det := by
    rw [coord, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, Matrix.det_transpose, Matrix.det_adjugate, hc]
    rfl
  have hn : (mixedBlock w).det ≠ 0 := by simp [ed,hA,hB,hC]
  obtain ⟨bound,pos⟩ := gram_three_log (mixedBlock w) hn
  have logs := Real.log_le_log pos (mixed_projection w)
  rw [ed, abs_mul, abs_mul, abs_pow, Real.log_mul (by positivity) (abs_ne_zero.mpr hB),
    Real.log_mul (by positivity) (by exact_mod_cast abs_ne_zero.mpr hC), Real.log_pow] at bound
  have nonneg := Real.log_nonneg (integral_abs_one hC)
  have vol (X : Square 3) : volumeDegree X = -Real.log |X.det| := by
    rw [volumeDegree, Matrix.det_mul, Matrix.det_transpose, ← sq, ← sq_abs, Real.log_pow]
    ring
  rw [vol,vol]; unfold exteriorDegree; linarith

theorem stable_slope (A : Square 6) (w : Fin 20 → ℤ) (hA : A.det ≠ 0) (hw : hitchinLambda w ≠ 0) :
    exteriorDegree (wedge₃ A *ᵥ fun i => (w i : ℝ)) ≤ volumeDegree A/2 - Real.log 2/2 := by
  let v := wedge₃ A *ᵥ (fun i => (w i : ℝ))
  have hp := gram_det_pos hA
  have le := hitchin_stable_metric A w hw
  have logb := Real.log_le_log (mul_pos (by norm_num) hp) le
  rw [Real.log_mul (by norm_num) hp.ne', Real.log_pow,
    show Real.log 4 = 2*Real.log 2 by rw [show (4:ℝ)=2^2 by norm_num,Real.log_pow]; norm_num] at logb
  unfold exteriorDegree volumeDegree
  norm_num only [Nat.cast_ofNat] at logb
  linarith

/-- Metric and integral coordinates in an adapted orthonormal frame. The degree
hypotheses compare the degrees of support flags with the ambient polygon. -/
inductive ExteriorPresentation (p : ℕ → ℝ) : (Fin 20 → ℝ) → Prop where
  | decomposable (w : Fin 20 → ℝ) (A : Square 3) (a : ℤ) (ha : a ≠ 0) (hA : A.det ≠ 0)
      (coeff : w 0 = (a:ℝ)*A.det) (d3 : volumeDegree A ≤ p 3) : ExteriorPresentation p w
  | rankFive (w : Fin 20 → ℝ) (l : ℝ) (A : Square 4) (B : Matrix (Fin 4) (Fin 4) ℤ)
      (hl : 0 < l) (hA : A.det ≠ 0) (hB : B.det ≠ 0) (hs : Bᵀ = -B)
      (coeff : rankFiveBlock w = l • (A * realInt B * Aᵀ))
      (d1 : -Real.log l ≤ p 1) (d5 : -Real.log l + volumeDegree A ≤ p 5) : ExteriorPresentation p w
  | nilpotent (w : Fin 20 → ℝ) (A B : Square 3) (C : Matrix (Fin 3) (Fin 3) ℤ)
      (hA : A.det ≠ 0) (hB : B.det ≠ 0) (hC : C.det ≠ 0)
      (coeff : mixedBlock w = A.adjugateᵀ * realInt C * Bᵀ)
      (d3 : volumeDegree A ≤ p 3) (d6 : volumeDegree A + volumeDegree B ≤ p 6) : ExteriorPresentation p w
  | stable (A : Square 6) (w : Fin 20 → ℤ) (hA : A.det ≠ 0) (hw : hitchinLambda w ≠ 0)
      (d6 : volumeDegree A ≤ p 6) : ExteriorPresentation p (wedge₃ A *ᵥ fun i => (w i : ℝ))

theorem hitchin_exterior_slope {p : ℕ → ℝ} (p0 : p 0 = 0)
    (hc : ∀ i, i+2 ≤ 6 → p i + p (i+2) ≤ 2*p (i+1)) {w : Fin 20 → ℝ}
    (presentation : ExteriorPresentation p w) : exteriorDegree w ≤ p 3 := by
  have c0 := hc 0 (by decide +kernel)
  have c1 := hc 1 (by decide +kernel)
  have c2 := hc 2 (by decide +kernel)
  have c3 := hc 3 (by decide +kernel)
  have c4 := hc 4 (by decide +kernel)
  norm_num at c0 c1 c2 c3 c4
  have symm : p 1 + p 5 ≤ 2*p 3 := by linarith
  have half : p 6 ≤ 2*p 3 := by linarith
  cases presentation with
  | decomposable w A a ha hA coeff d3 => exact (decomposable_slope w A a hA ha coeff).trans d3
  | rankFive w l A B hl hA hB hs coeff d1 d5 =>
    linarith [rank_five_slope w hl A B hA hB hs coeff, Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)]
  | nilpotent w A B C hA hB hC coeff d3 d6 =>
    linarith [nilpotent_slope w A B C hA hB hC coeff, Real.log_nonneg (by norm_num : (1:ℝ) ≤ 3)]
  | stable A w hA hw d6 =>
    linarith [stable_slope A w hA hw, Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)]

end DeGalaxify
