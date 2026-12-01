module
public import DeGalaxify.HitchinEquivariance

@[expose] public section
open Matrix Module Finset
open scoped BigOperators
namespace DeGalaxify

abbrev Subsets (n r : ℕ) := Set.powersetCard (Fin n) r
noncomputable abbrev orderedRows {n r : ℕ} (s : Subsets n r) : Fin r ↪o Fin n :=
  Set.powersetCard.ofFinEmbEquiv.symm s

noncomputable def compound {S : Type*} [CommRing S] {m n : ℕ} (r : ℕ) (A : Matrix (Fin m) (Fin n) S) :
    Matrix (Subsets m r) (Subsets n r) S :=
  fun s t => (A.submatrix (orderedRows s) (orderedRows t)).det

theorem compound_toMatrix {S : Type*} [CommRing S] {m n : ℕ} (r : ℕ) (A : Matrix (Fin m) (Fin n) S) :
    compound r A = (exteriorPower.map r A.toLin').toMatrix
      ((Pi.basisFun S (Fin n)).exteriorPower r) ((Pi.basisFun S (Fin m)).exteriorPower r) := by
  ext s t
  rw [LinearMap.toMatrix_apply,exteriorPower.basis_apply,exteriorPower.map_apply_ιMulti_family,
    exteriorPower.basis_repr_apply,exteriorPower.ιMulti_family,exteriorPower.ιMultiDual_apply_ιMulti]
  change (A.submatrix _ _).det = _
  rw [← Matrix.det_transpose]
  congr 1
  ext i j
  simp [Matrix.toLin'_apply,Basis.coord_apply,Pi.basisFun_apply,orderedRows]

theorem compound_mul {S : Type*} [CommRing S] {m n k : ℕ} (r : ℕ)
    (A : Matrix (Fin m) (Fin n) S) (B : Matrix (Fin n) (Fin k) S) :
    compound r (A*B) = compound r A * compound r B := by
  rw [compound_toMatrix,compound_toMatrix,compound_toMatrix,Matrix.toLin'_mul,
    exteriorPower.map_comp,LinearMap.toMatrix_comp _ ((Pi.basisFun S (Fin n)).exteriorPower r) _]

theorem weighted_gram_det {S : Type*} [CommRing S] {n r : ℕ} (d : Fin n → S) (X : Matrix (Fin n) (Fin r) S) :
    (Xᵀ * diagonal d * X).det = ∑ s : Subsets n r,
      (∏ i, d (orderedRows s i)) * (X.submatrix (orderedRows s) id).det^2 := by
  classical
  let full : Subsets r r := Set.powersetCard.ofFinEmbEquiv ((OrderIso.refl (Fin r)).toOrderEmbedding)
  have hf : orderedRows full = (OrderIso.refl (Fin r)).toOrderEmbedding := Set.powersetCard.ofFinEmbEquiv.symm_apply_apply _
  have hie : ((orderedRows full) : Fin r → Fin r) = id := congrArg DFunLike.coe hf
  have h := congrFun (congrFun (compound_mul r Xᵀ (diagonal d * X)) full) full
  simp only [compound,Matrix.mul_apply,hie,Matrix.submatrix_id_id,
    ← Matrix.mul_assoc] at h
  rw [h]
  apply Finset.sum_congr rfl
  intro s _
  have trans : Xᵀ.submatrix id (orderedRows s) = (X.submatrix (orderedRows s) id)ᵀ := rfl
  have rows : (diagonal d * X).submatrix (orderedRows s) id =
      diagonal (d ∘ orderedRows s) * X.submatrix (orderedRows s) id := by
    ext i j; simp [Matrix.diagonal_mul,Matrix.submatrix_apply]
  rw [trans,Matrix.det_transpose,rows,Matrix.det_mul,Matrix.det_diagonal]
  change _ * ((∏ i, d (orderedRows s i)) * _) = _
  ring

theorem weighted_gram_lower {n r : ℕ} (d : Fin n → ℝ) (X : Matrix (Fin n) (Fin r) ℝ) (c : ℝ)
    (h : ∀ s : Subsets n r, c ≤ ∏ i, d (orderedRows s i)) :
    c*(Xᵀ*X).det ≤ (Xᵀ * diagonal d * X).det := by
  have unit := weighted_gram_det (fun _ : Fin n => (1:ℝ)) X
  simp only [Matrix.diagonal_one,Matrix.mul_one,Finset.prod_const_one,one_mul] at unit
  rw [unit,weighted_gram_det,Finset.mul_sum]
  exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_right (h s) (sq_nonneg _)


theorem ordered_product {S : Type*} [CommMonoid S] {n r : ℕ} (s : Subsets n r) (f : Fin n → S) :
    (∏ i, f (orderedRows s i)) = ∏ j ∈ s.val, f j := by
  classical
  rw [← Finset.prod_coe_sort s.val f]
  exact Fintype.prod_equiv (s.val.orderIsoOfFin s.prop).toEquiv (f ∘ orderedRows s) (fun j => f j.val) fun _ => rfl

/-- A rational orthogonal eigenbasis can be kept integral by retaining its row weights. -/
theorem integral_gram_lower {n r : ℕ} (H V : Matrix (Fin n) (Fin n) ℤ)
    (w l : Fin n → ℤ) (hw : ∀ i, 0 ≤ w i)
    (unit : Vᵀ * diagonal w * V = (2:ℤ) • 1)
    (diag : Vᵀ * diagonal (fun i => w i*l i) * V = (2:ℤ) • H)
    (c : ℤ) (bound : ∀ s : Finset (Fin n), s.card = r → c ≤ ∏ i ∈ s, l i)
    (X : Matrix (Fin n) (Fin r) ℤ) :
    c*(Xᵀ*X).det ≤ (Xᵀ*H*X).det := by
  let Y := V*X
  have step : c*(Yᵀ*diagonal w*Y).det ≤ (Yᵀ*diagonal (fun i => w i*l i)*Y).det := by
    rw [weighted_gram_det,weighted_gram_det,Finset.mul_sum]
    apply Finset.sum_le_sum
    intro s _
    rw [Finset.prod_mul_distrib]
    have b := bound s.val s.prop
    rw [← ordered_product s] at b
    have nn := Finset.prod_nonneg (s := univ) (fun i _ => hw (orderedRows s i))
    nlinarith only [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left b nn)
      (sq_nonneg (Y.submatrix (orderedRows s) id).det)]
  have eq (f : Fin n → ℤ) :
      Yᵀ*diagonal f*Y = Xᵀ*(Vᵀ*diagonal f*V)*X := by
    simp only [Y,Matrix.transpose_mul,Matrix.mul_assoc]
  rw [eq,eq,unit,diag] at step
  simp only [Matrix.mul_smul,Matrix.smul_mul,Matrix.mul_one,Matrix.det_smul,Fintype.card_fin] at step
  exact le_of_mul_le_mul_left (by simpa only [mul_left_comm c] using step) (by positivity : (0:ℤ)<2^r)

end DeGalaxify
