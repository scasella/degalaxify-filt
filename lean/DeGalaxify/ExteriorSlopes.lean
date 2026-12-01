module
public import DeGalaxify.ArakelovPlucker
-- Serialize project elaboration to bound aggregate resident memory on the target Mac.
import DeGalaxify.QuadraticCertificates
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.MeanInequalities
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

@[expose] public section

open Matrix Finset
open scoped BigOperators ComplexOrder

namespace DeGalaxify

/-- The coordinates are the lexicographically sorted triples in `Fin 6`.
Entry `(j,i)` is the coefficient of the volume form in
`eⱼ ∧ (ιᵢ ω) ∧ ω`. The factor two pairs the two orders of an off-diagonal term. -/
def hitchinK {R : Type*} [Add R] [Sub R] [Mul R] [Neg R] [OfNat R 2] (w : Fin 20 → R) : Matrix (Fin 6) (Fin 6) R :=
  ![![w 0 * w 19 - w 1 * w 18 + w 2 * w 17 - w 3 * w 16 + w 4 * w 15 - w 5 * w 14 + w 6 * w 13 + w 7 * w 12 - w 8 * w 11 + w 9 * w 10,
      2 * (w 10 * w 15 - w 11 * w 14 + w 12 * w 13),
      2 * (w 10 * w 18 - w 11 * w 17 + w 12 * w 16),
      2 * (w 10 * w 19 - w 13 * w 17 + w 14 * w 16),
      2 * (w 11 * w 19 - w 13 * w 18 + w 15 * w 16),
      2 * (w 12 * w 19 - w 14 * w 18 + w 15 * w 17)],
    ![2 * (- w 4 * w 9 + w 5 * w 8 - w 6 * w 7),
      w 0 * w 19 - w 1 * w 18 + w 2 * w 17 - w 3 * w 16 - w 4 * w 15 + w 5 * w 14 - w 6 * w 13 - w 7 * w 12 + w 8 * w 11 - w 9 * w 10,
      2 * (- w 4 * w 18 + w 5 * w 17 - w 6 * w 16),
      2 * (- w 4 * w 19 + w 7 * w 17 - w 8 * w 16),
      2 * (- w 5 * w 19 + w 7 * w 18 - w 9 * w 16),
      2 * (- w 6 * w 19 + w 8 * w 18 - w 9 * w 17)],
    ![2 * (w 1 * w 9 - w 2 * w 8 + w 3 * w 7),
      2 * (w 1 * w 15 - w 2 * w 14 + w 3 * w 13),
      w 0 * w 19 + w 1 * w 18 - w 2 * w 17 + w 3 * w 16 + w 4 * w 15 - w 5 * w 14 + w 6 * w 13 - w 7 * w 12 + w 8 * w 11 - w 9 * w 10,
      2 * (w 1 * w 19 - w 7 * w 14 + w 8 * w 13),
      2 * (w 2 * w 19 - w 7 * w 15 + w 9 * w 13),
      2 * (w 3 * w 19 - w 8 * w 15 + w 9 * w 14)],
    ![2 * (- w 0 * w 9 + w 2 * w 6 - w 3 * w 5),
      2 * (- w 0 * w 15 + w 2 * w 12 - w 3 * w 11),
      2 * (- w 0 * w 18 + w 5 * w 12 - w 6 * w 11),
      - w 0 * w 19 - w 1 * w 18 - w 2 * w 17 + w 3 * w 16 + w 4 * w 15 + w 5 * w 14 - w 6 * w 13 + w 7 * w 12 - w 8 * w 11 - w 9 * w 10,
      2 * (- w 2 * w 18 + w 5 * w 15 - w 9 * w 11),
      2 * (- w 3 * w 18 + w 6 * w 15 - w 9 * w 12)],
    ![2 * (w 0 * w 8 - w 1 * w 6 + w 3 * w 4),
      2 * (w 0 * w 14 - w 1 * w 12 + w 3 * w 10),
      2 * (w 0 * w 17 - w 4 * w 12 + w 6 * w 10),
      2 * (w 1 * w 17 - w 4 * w 14 + w 8 * w 10),
      - w 0 * w 19 + w 1 * w 18 + w 2 * w 17 + w 3 * w 16 - w 4 * w 15 - w 5 * w 14 - w 6 * w 13 + w 7 * w 12 + w 8 * w 11 + w 9 * w 10,
      2 * (w 3 * w 17 - w 6 * w 14 + w 8 * w 12)],
    ![2 * (- w 0 * w 7 + w 1 * w 5 - w 2 * w 4),
      2 * (- w 0 * w 13 + w 1 * w 11 - w 2 * w 10),
      2 * (- w 0 * w 16 + w 4 * w 11 - w 5 * w 10),
      2 * (- w 1 * w 16 + w 4 * w 13 - w 7 * w 10),
      2 * (- w 2 * w 16 + w 5 * w 13 - w 7 * w 11),
      - w 0 * w 19 + w 1 * w 18 - w 2 * w 17 - w 3 * w 16 - w 4 * w 15 + w 5 * w 14 + w 6 * w 13 - w 7 * w 12 - w 8 * w 11 + w 9 * w 10]]

/-- Gram matrix of the six contractions `ιᵢ ω` in the orthonormal two-form basis. -/
def contractionGram {R : Type*} [CommRing R] (w : Fin 20 → R) : Matrix (Fin 6) (Fin 6) R :=
  ![![(w 0)^2 + (w 1)^2 + (w 2)^2 + (w 3)^2 + (w 4)^2 + (w 5)^2 + (w 6)^2 + (w 7)^2 + (w 8)^2 + (w 9)^2,
      w 4 * w 10 + w 5 * w 11 + w 6 * w 12 + w 7 * w 13 + w 8 * w 14 + w 9 * w 15,
      - w 1 * w 10 - w 2 * w 11 - w 3 * w 12 + w 7 * w 16 + w 8 * w 17 + w 9 * w 18,
      w 0 * w 10 - w 2 * w 13 - w 3 * w 14 - w 5 * w 16 - w 6 * w 17 + w 9 * w 19,
      w 0 * w 11 + w 1 * w 13 - w 3 * w 15 + w 4 * w 16 - w 6 * w 18 - w 8 * w 19,
      w 0 * w 12 + w 1 * w 14 + w 2 * w 15 + w 4 * w 17 + w 5 * w 18 + w 7 * w 19],
    ![w 4 * w 10 + w 5 * w 11 + w 6 * w 12 + w 7 * w 13 + w 8 * w 14 + w 9 * w 15,
      (w 0)^2 + (w 1)^2 + (w 2)^2 + (w 3)^2 + (w 10)^2 + (w 11)^2 + (w 12)^2 + (w 13)^2 + (w 14)^2 + (w 15)^2,
      w 1 * w 4 + w 2 * w 5 + w 3 * w 6 + w 13 * w 16 + w 14 * w 17 + w 15 * w 18,
      - w 0 * w 4 + w 2 * w 7 + w 3 * w 8 - w 11 * w 16 - w 12 * w 17 + w 15 * w 19,
      - w 0 * w 5 - w 1 * w 7 + w 3 * w 9 + w 10 * w 16 - w 12 * w 18 - w 14 * w 19,
      - w 0 * w 6 - w 1 * w 8 - w 2 * w 9 + w 10 * w 17 + w 11 * w 18 + w 13 * w 19],
    ![- w 1 * w 10 - w 2 * w 11 - w 3 * w 12 + w 7 * w 16 + w 8 * w 17 + w 9 * w 18,
      w 1 * w 4 + w 2 * w 5 + w 3 * w 6 + w 13 * w 16 + w 14 * w 17 + w 15 * w 18,
      (w 0)^2 + (w 4)^2 + (w 5)^2 + (w 6)^2 + (w 10)^2 + (w 11)^2 + (w 12)^2 + (w 16)^2 + (w 17)^2 + (w 18)^2,
      w 0 * w 1 + w 5 * w 7 + w 6 * w 8 + w 11 * w 13 + w 12 * w 14 + w 18 * w 19,
      w 0 * w 2 - w 4 * w 7 + w 6 * w 9 - w 10 * w 13 + w 12 * w 15 - w 17 * w 19,
      w 0 * w 3 - w 4 * w 8 - w 5 * w 9 - w 10 * w 14 - w 11 * w 15 + w 16 * w 19],
    ![w 0 * w 10 - w 2 * w 13 - w 3 * w 14 - w 5 * w 16 - w 6 * w 17 + w 9 * w 19,
      - w 0 * w 4 + w 2 * w 7 + w 3 * w 8 - w 11 * w 16 - w 12 * w 17 + w 15 * w 19,
      w 0 * w 1 + w 5 * w 7 + w 6 * w 8 + w 11 * w 13 + w 12 * w 14 + w 18 * w 19,
      (w 1)^2 + (w 4)^2 + (w 7)^2 + (w 8)^2 + (w 10)^2 + (w 13)^2 + (w 14)^2 + (w 16)^2 + (w 17)^2 + (w 19)^2,
      w 1 * w 2 + w 4 * w 5 + w 8 * w 9 + w 10 * w 11 + w 14 * w 15 + w 17 * w 18,
      w 1 * w 3 + w 4 * w 6 - w 7 * w 9 + w 10 * w 12 - w 13 * w 15 - w 16 * w 18],
    ![w 0 * w 11 + w 1 * w 13 - w 3 * w 15 + w 4 * w 16 - w 6 * w 18 - w 8 * w 19,
      - w 0 * w 5 - w 1 * w 7 + w 3 * w 9 + w 10 * w 16 - w 12 * w 18 - w 14 * w 19,
      w 0 * w 2 - w 4 * w 7 + w 6 * w 9 - w 10 * w 13 + w 12 * w 15 - w 17 * w 19,
      w 1 * w 2 + w 4 * w 5 + w 8 * w 9 + w 10 * w 11 + w 14 * w 15 + w 17 * w 18,
      (w 2)^2 + (w 5)^2 + (w 7)^2 + (w 9)^2 + (w 11)^2 + (w 13)^2 + (w 15)^2 + (w 16)^2 + (w 18)^2 + (w 19)^2,
      w 2 * w 3 + w 5 * w 6 + w 7 * w 8 + w 11 * w 12 + w 13 * w 14 + w 16 * w 17],
    ![w 0 * w 12 + w 1 * w 14 + w 2 * w 15 + w 4 * w 17 + w 5 * w 18 + w 7 * w 19,
      - w 0 * w 6 - w 1 * w 8 - w 2 * w 9 + w 10 * w 17 + w 11 * w 18 + w 13 * w 19,
      w 0 * w 3 - w 4 * w 8 - w 5 * w 9 - w 10 * w 14 - w 11 * w 15 + w 16 * w 19,
      w 1 * w 3 + w 4 * w 6 - w 7 * w 9 + w 10 * w 12 - w 13 * w 15 - w 16 * w 18,
      w 2 * w 3 + w 5 * w 6 + w 7 * w 8 + w 11 * w 12 + w 13 * w 14 + w 16 * w 17,
      (w 3)^2 + (w 6)^2 + (w 8)^2 + (w 9)^2 + (w 12)^2 + (w 14)^2 + (w 15)^2 + (w 17)^2 + (w 18)^2 + (w 19)^2]]

def hitchinLambda {R : Type*} [CommRing R] (w : Fin 20 → R) : R :=
  (hitchinK w * hitchinK w) 0 0

theorem hitchin_trace_zero {R : Type*} [CommRing R] (w : Fin 20 → R) : (hitchinK w).trace = 0 := by
  simp [Matrix.trace, Matrix.diag, Fin.sum_univ_succ, hitchinK]; ring

set_option maxHeartbeats 4000000 in
theorem hitchin_sq_scalar {R : Type*} [CommRing R] (w : Fin 20 → R) :
    hitchinK w * hitchinK w = hitchinLambda w • 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul, Matrix.one_apply, mul_ite, mul_one, mul_zero, hitchinLambda]
  fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_succ, hitchinK] <;> ring

theorem hitchin_offdiag_even (w : Fin 20 → ℤ) {i j : Fin 6} (h : i ≠ j) :
    2 ∣ hitchinK w i j := by
  fin_cases i <;> fin_cases j <;> first | exact (h rfl).elim | exact dvd_mul_right 2 _

theorem hitchin_lambda_mod4 (w : Fin 20 → ℤ) :
    hitchinLambda w ≡ (hitchinK w 0 0)^2 [ZMOD 4] := by
  rw [Int.modEq_iff_dvd]
  have terms (j : Fin 6) (h : j ≠ 0) : 4 ∣ hitchinK w 0 j * hitchinK w j 0 := by
    simpa using mul_dvd_mul (hitchin_offdiag_even w h.symm) (hitchin_offdiag_even w h)
  have hh := Finset.dvd_sum (s := univ.erase 0) (fun j hj => terms j (Finset.ne_of_mem_erase hj))
  have e := Finset.add_sum_erase univ (fun j => hitchinK w 0 j * hitchinK w j 0) (mem_univ 0)
  change 4 ∣ (hitchinK w 0 0)^2 - ∑ j, hitchinK w 0 j * hitchinK w j 0
  rw [← e, sq, sub_add_cancel_left]
  exact dvd_neg.mpr hh

theorem hitchin_lambda_negative (w : Fin 20 → ℤ) (h : hitchinLambda w < 0) : hitchinLambda w ≤ -3 := by
  have hm := hitchin_lambda_mod4 w
  change hitchinLambda w % 4 = (hitchinK w 0 0 ^ 2) % 4 at hm
  rw [sq, Int.mul_emod] at hm
  have hb := Int.emod_nonneg (hitchinK w 0 0) (by decide +kernel : (4 : ℤ) ≠ 0)
  have hu := Int.emod_lt_of_pos (hitchinK w 0 0) (by decide +kernel : (0 : ℤ) < 4)
  set a := hitchinK w 0 0 % 4
  have : a = 0 ∨ a = 1 ∨ a = 2 ∨ a = 3 := by omega
  rcases this with ha | ha | ha | ha <;> rw [ha] at hm <;> norm_num at hm <;> omega


/-- Squared Euclidean norm in the orthonormal ordered-triple basis. -/
def threeNormSq (w : Fin 20 → ℝ) := ∑ t, (w t)^2

def frobeniusSq (A : Matrix (Fin 6) (Fin 6) ℝ) := ∑ i, ∑ j, (A i j)^2

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 8192 in
/-- Exact rational SOS. The 36 ordered squares are six diagonal squares and two
copies of each of the fifteen symmetric off-diagonal squares. -/
theorem hitchin_sos (w : Fin 20 → ℝ) :
    3 / 2 * threeNormSq w ^ 2 - frobeniusSq (hitchinK w) =
      frobeniusSq (contractionGram w - (threeNormSq w / 2) • 1) := by
  simp only [frobeniusSq, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Matrix.one_apply]
  norm_num [threeNormSq, Fin.sum_univ_succ, hitchinK, contractionGram]
  ring

theorem hitchin_frobenius_bound (w : Fin 20 → ℝ) :
    frobeniusSq (hitchinK w) ≤ 3 / 2 * threeNormSq w ^ 2 := by
  apply sub_nonneg.mp
  rw [hitchin_sos, frobeniusSq]
  positivity

/-- The two stable signs have the same Euclidean estimate. -/
theorem hitchin_stable_bound (w : Fin 20 → ℝ) : 4 * |hitchinLambda w| ≤ threeNormSq w ^ 2 := by
  let K := hitchinK w
  have ht : (K*K).trace = 6 * hitchinLambda w := by
    rw [show K*K = _ from hitchin_sq_scalar w, Matrix.trace_smul]; simp [mul_comm]
  have hf : |(K*K).trace| ≤ frobeniusSq K := by
    have h₁ : |∑ i, ∑ j, K i j * K j i| ≤ ∑ i, ∑ j, |K i j * K j i| :=
      (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum (fun i _ => Finset.abs_sum_le_sum_abs _ _))
    have pair (a b : ℝ) : |a*b| ≤ (a^2 + b^2)/2 := by
      rw [abs_mul]; nlinarith [sq_nonneg (|a|-|b|), sq_abs a, sq_abs b]
    change |∑ i, ∑ j, K i j * K j i| ≤ _
    apply h₁.trans
    calc
      _ ≤ ∑ i, ∑ j, ((K i j)^2 + (K j i)^2)/2 :=
        Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => pair _ _))
      _ = frobeniusSq K := by
        simp only [← Finset.sum_div, Finset.sum_add_distrib, frobeniusSq]
        rw [Finset.sum_comm (f := fun i j => K j i ^ 2)]; ring
  rw [ht, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 6)] at hf
  linarith [hitchin_frobenius_bound w]


theorem skew_nonsingular_even {d : ℕ} (A : Matrix (Fin d) (Fin d) ℚ)
    (h : Aᵀ = -A) (hn : A.det ≠ 0) : Even d := by
  by_contra he
  have ho := Nat.not_even_iff_odd.mp he
  have e := congrArg Matrix.det h
  rw [Matrix.det_transpose, Matrix.det_neg, Fintype.card_fin, ho.neg_one_pow] at e
  exact hn (by linarith)

theorem gram_det_mean {k : ℕ} (hk : 0 < k) (M : Matrix (Fin (2*k)) (Fin (2*k)) ℝ) :
    (k : ℝ) * |M.det| ^ (k : ℝ)⁻¹ ≤ (Mᵀ * M).trace / 2 := by
  let P := Mᵀ * M
  have hP : P.PosSemidef := by simpa [P, Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_conjTranspose_mul_self M
  have hcard : (0:ℝ) < 2*(k:ℝ) := by positivity
  have ham := Real.geom_mean_le_arith_mean univ (fun _ : Fin (2*k) => (1:ℝ))
    hP.1.eigenvalues (by simp) (by simpa using hcard) (fun i _ => hP.eigenvalues_nonneg i)
  have ep : P.det = M.det ^ 2 := by simp [P, Matrix.det_mul, sq]
  have e1 : P.det = ∏ i, hP.1.eigenvalues i := by simpa using hP.1.det_eq_prod_eigenvalues
  have e2 : P.trace = ∑ i, hP.1.eigenvalues i := by simpa using hP.1.trace_eq_sum_eigenvalues
  simp only [Real.rpow_one, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, Nat.cast_mul, Nat.cast_ofNat, ← e1, ← e2, ep] at ham
  have poweq : (M.det ^ 2) ^ (2*(k:ℝ))⁻¹ = |M.det| ^ (k:ℝ)⁻¹ := by
    rw [← sq_abs, ← Real.rpow_two, ← Real.rpow_mul (abs_nonneg _)]
    congr 1; field_simp
  rw [poweq, le_div_iff₀ hcard] at ham
  change _ ≤ P.trace / 2
  linarith

theorem gram_log_bound {k : ℕ} (hk : 0 < k) (L : Matrix (Fin (2*k)) (Fin (2*k)) ℝ)
    (A : Matrix (Fin (2*k)) (Fin (2*k)) ℤ) (hA : A.det ≠ 0) (hL : L.det ≠ 0) :
    let M := L * realInt A * Lᵀ
    Real.log (k:ℝ) + Real.log (Lᵀ*L).det / k ≤ Real.log ((Mᵀ*M).trace/2) := by
  dsimp only
  let M := L * realInt A * Lᵀ
  have hG : 0 < (Lᵀ*L).det := by simpa [Matrix.det_mul] using mul_self_pos.mpr hL
  have hdet : |M.det| = (Lᵀ*L).det * |(A.det : ℝ)| := by
    have e : (realInt A).det = (A.det : ℝ) := ((Int.castRingHom ℝ).map_det A).symm
    simp only [M, Matrix.det_mul, Matrix.det_transpose, e]
    rw [show L.det * (A.det : ℝ) * L.det = (L.det * L.det) * (A.det : ℝ) by ring, abs_mul, abs_of_nonneg (mul_self_nonneg _)]
  have ha : (1:ℝ) ≤ |(A.det : ℝ)| := by exact_mod_cast (show (1:ℤ) ≤ |A.det| by have := abs_pos.mpr hA; omega)
  have hg : (Lᵀ*L).det ≤ |M.det| := by rw [hdet]; exact le_mul_of_one_le_right hG.le ha
  have kk : 0 < (k:ℝ) := by exact_mod_cast hk
  have bound := (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hG.le hg (inv_nonneg.mpr kk.le)) kk.le).trans
    (gram_det_mean hk M)
  have logs := Real.log_le_log (mul_pos kk (Real.rpow_pos_of_pos hG _)) bound
  rw [Real.log_mul kk.ne' (Real.rpow_pos_of_pos hG _).ne', Real.log_rpow hG] at logs
  simpa only [div_eq_inv_mul] using logs

/-- Consecutive slopes decrease up to the support rank. -/
theorem slope_le {p : ℕ → ℝ} {d : ℕ} (h : ∀ i, i+2 ≤ d → p i + p (i+2) ≤ 2*p (i+1))
    {a b : ℕ} (hab : a ≤ b) (hb : b+1 ≤ d) : p (b+1) - p b ≤ p (a+1) - p a := by
  induction b, hab using Nat.le_induction with
  | base => rfl
  | succ b _ ih => linarith [ih (by omega), h b (by omega)]

theorem two_column_chord {p : ℕ → ℝ} {d : ℕ} (zero : p 0 = 0)
    (concave : ∀ i, i+2 ≤ d → p i + p (i+2) ≤ 2*p (i+1))
    (k : ℕ) (bound : 2*k ≤ d) : p (2*k) ≤ (k:ℝ)*p 2 := by
  induction k with
  | zero => simp [zero]
  | succ k ih =>
    have h₀ := slope_le concave (a := 0) (b := 2*k) (by omega) (by omega)
    have h₁ := slope_le concave (a := 1) (b := 2*k+1) (by omega) (by omega)
    have hi := ih (by omega)
    rw [Nat.mul_succ, Nat.cast_succ]; simp only [zero] at h₀
    linarith

/-- Upper-triangular bivector coordinates count each skew coefficient once. -/
noncomputable def bivectorNormSq {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) :=
  ∑ i, ∑ j, if i < j then (M i j)^2 else 0

theorem bivector_norm_trace {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ} (hs : Mᵀ = -M) :
    bivectorNormSq M = (Mᵀ*M).trace / 2 := by
  have skew (i j : Fin n) : M j i = -M i j := congrFun (congrFun hs i) j
  have split (i j : Fin n) : M j i * M j i =
      (if i < j then M i j ^ 2 else 0) + (if j < i then M j i ^ 2 else 0) := by
    rcases lt_trichotomy i j with h | h | h
    · simp [h, not_lt_of_ge h.le, skew i j, sq]
    · subst j; have hz := skew i i; simp [show M i i = 0 by linarith]
    · simp [h, not_lt_of_ge h.le, sq]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, split, Finset.sum_add_distrib]
  rw [Finset.sum_comm (f := fun i j => if j < i then M j i ^ 2 else 0)]
  unfold bivectorNormSq; ring

theorem pfaffian_exterior_slope {k d : ℕ} (hk : 0 < k) (bound : 2*k ≤ d) (p : ℕ → ℝ)
    (p0 : p 0 = 0) (concave : ∀ i, i+2 ≤ d → p i + p (i+2) ≤ 2*p (i+1))
    (L : Matrix (Fin (2*k)) (Fin (2*k)) ℝ) (A : Matrix (Fin (2*k)) (Fin (2*k)) ℤ)
    (hL : L.det ≠ 0) (hA : A.det ≠ 0) (skew : Aᵀ = -A)
    (support : -Real.log (Lᵀ * L).det / 2 ≤ p (2*k)) :
    -Real.log (bivectorNormSq (L * realInt A * Lᵀ)) / 2 ≤ p 2 - Real.log k / 2 ∧
    p 2 - Real.log k / 2 ≤ p 2 := by
  have hs : (L * realInt A * Lᵀ)ᵀ = -(L * realInt A * Lᵀ) := by
    have ha : (realInt A)ᵀ = -realInt A := by
      ext i j
      change ((A j i : ℤ) : ℝ) = -(A i j : ℝ)
      exact_mod_cast congrFun (congrFun skew i) j
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, ha, neg_mul, mul_neg, mul_assoc]
  rw [bivector_norm_trace hs]
  have kk : 0 < (k:ℝ) := by exact_mod_cast hk
  have hc := support.trans (two_column_chord p0 concave k bound)
  have hc' : -Real.log (Lᵀ*L).det / k ≤ 2 * p 2 := by apply (div_le_iff₀ kk).mpr; linarith
  constructor
  · have hb := gram_log_bound hk L A hA hL
    dsimp only at hb
    rw [neg_div] at hc'
    linarith
  · linarith [Real.log_nonneg (show 1 ≤ (k:ℝ) by exact_mod_cast hk)]

/-- A₂ has minimum squared line norm 2 and its determinant is 3. -/
theorem hexagonal_line_gap :
    (∀ a b : ℤ, a ≠ 0 ∨ b ≠ 0 → 2 ≤ 2*a^2+2*a*b+2*b^2) ∧
    (2:ℤ)*1^2+2*1*0+2*0^2 = 2 ∧
    -Real.log 2 / 2 < -Real.log 3 / 4 := by
  refine ⟨?_, by decide +kernel, ?_⟩
  · intro a b hab
    have hp : 0 < a^2 + a*b + b^2 := by
      by_cases h : b = 0
      · subst b; simp at hab; simpa using (sq_pos_of_ne_zero hab)
      · nlinarith [sq_nonneg (2*a+b), sq_pos_of_ne_zero h]
    have hp' : 1 ≤ a^2 + a*b + b^2 := by omega
    linarith
  · have h := Real.log_lt_log (by norm_num : (0:ℝ) < 3) (by norm_num : (3:ℝ) < 2^2)
    rw [Real.log_pow] at h; norm_num at h; linarith

end DeGalaxify
