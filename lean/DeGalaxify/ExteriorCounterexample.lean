module
public import DeGalaxify.MinorBounds
public import DeGalaxify.Filtration

@[expose] public section
open Matrix Finset
namespace DeGalaxify
namespace ExteriorCounterexample

/-- The Gram matrix of ℤ² ⊥ A₂ ⊥ 2ℤ². -/
def G : Matrix (Fin 6) (Fin 6) ℤ :=
  !![1,0,0,0,0,0; 0,1,0,0,0,0; 0,0,2,1,0,0; 0,0,1,2,0,0; 0,0,0,0,4,0; 0,0,0,0,0,4]

theorem gram_posDef : (realInt G).PosDef := by
  apply posDef_of_strictDiagDom
  · exact (show G.IsSymm by decide +kernel).map _
  · intro i
    fin_cases i <;> norm_num [radius,off,G,realInt,Fin.sum_univ_succ,RingHom.mapMatrix_apply,Matrix.map_apply]

def normSq (w : Fin 20 → ℤ) := w ⬝ᵥ (wedge₃ G) *ᵥ w

def hexForm (u v : ℤ) := 2*u^2 + 2*u*v + 2*v^2

theorem hexForm_lower (u v : ℤ) :
    (0 ≤ hexForm u v) ∧ (u ≠ 0 ∨ v ≠ 0 → 2 ≤ hexForm u v) := by
  constructor
  · unfold hexForm; nlinarith [sq_nonneg (u+v),sq_nonneg u,sq_nonneg v]
  · exact hexagonal_line_gap.1 u v

def exteriorGram : Matrix (Fin 20) (Fin 20) ℤ :=
  ![![2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 8, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 8, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 4, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 4, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 4, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 4, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 8, 0, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 8, 0, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 16],
    ![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 32]]

theorem exterior_gram_eq : wedge₃ G = exteriorGram := by decide +kernel

def gramAction (w : Fin 20 → ℤ) :=
  ![2 * w 0 + 1 * w 1, 1 * w 0 + 2 * w 1, 4 * w 2, 4 * w 3, 3 * w 4, 8 * w 5 + 4 * w 7, 8 * w 6 + 4 * w 8, 4 * w 5 + 8 * w 7, 4 * w 6 + 8 * w 8, 16 * w 9, 3 * w 10, 8 * w 11 + 4 * w 13, 8 * w 12 + 4 * w 14, 4 * w 11 + 8 * w 13, 4 * w 12 + 8 * w 14, 16 * w 15, 12 * w 16, 12 * w 17, 32 * w 18 + 16 * w 19, 16 * w 18 + 32 * w 19]

theorem gram_action (w : Fin 20 → ℤ) : wedge₃ G *ᵥ w = gramAction w := by
  rw [exterior_gram_eq]
  funext i
  fin_cases i <;> norm_num [Matrix.mulVec, dotProduct, Fin.sum_univ_succ, exteriorGram, gramAction]

theorem norm_split (w : Fin 20 → ℤ) : normSq w =
      4*(w 2)^2 +
      4*(w 3)^2 +
      16*(w 9)^2 +
      16*(w 15)^2 +
      3*(w 4)^2 +
      3*(w 10)^2 +
      12*(w 16)^2 +
      12*(w 17)^2 +
      1*hexForm (w 0) (w 1) +
      4*hexForm (w 5) (w 7) +
      4*hexForm (w 6) (w 8) +
      4*hexForm (w 11) (w 13) +
      4*hexForm (w 12) (w 14) +
      16*hexForm (w 18) (w 19) := by
  rw [normSq, gram_action]
  norm_num [dotProduct, Fin.sum_univ_succ, gramAction, hexForm]
  ring

theorem line_minimum : (∀ w, w ≠ 0 → 2 ≤ normSq w) ∧ ∃ w, normSq w = 2 := by
  constructor
  · intro w hw
    obtain ⟨i,hi⟩ : ∃ i, w i ≠ 0 := by
      by_contra! h
      exact hw (funext h)
    rw [norm_split]
    obtain ⟨b0,h0⟩ := hexForm_lower (w 0) (w 1)
    obtain ⟨b1,h1⟩ := hexForm_lower (w 5) (w 7)
    obtain ⟨b2,h2⟩ := hexForm_lower (w 6) (w 8)
    obtain ⟨b3,h3⟩ := hexForm_lower (w 11) (w 13)
    obtain ⟨b4,h4⟩ := hexForm_lower (w 12) (w 14)
    obtain ⟨b5,h5⟩ := hexForm_lower (w 18) (w 19)
    have s0 := sq_nonneg (w 2)
    have s1 := sq_nonneg (w 3)
    have s2 := sq_nonneg (w 9)
    have s3 := sq_nonneg (w 15)
    have s4 := sq_nonneg (w 4)
    have s5 := sq_nonneg (w 10)
    have s6 := sq_nonneg (w 16)
    have s7 := sq_nonneg (w 17)
    fin_cases i
    · linarith [h0 (Or.inl hi)]
    · linarith [h0 (Or.inr hi)]
    · have hp : (0:ℤ) < (w 2)^2 := sq_pos_of_ne_zero hi
      omega
    · have hp : (0:ℤ) < (w 3)^2 := sq_pos_of_ne_zero hi
      omega
    · have hp : (0:ℤ) < (w 4)^2 := sq_pos_of_ne_zero hi
      omega
    · linarith [h1 (Or.inl hi)]
    · linarith [h2 (Or.inl hi)]
    · linarith [h1 (Or.inr hi)]
    · linarith [h2 (Or.inr hi)]
    · have hp : (0:ℤ) < (w 9)^2 := sq_pos_of_ne_zero hi
      omega
    · have hp : (0:ℤ) < (w 10)^2 := sq_pos_of_ne_zero hi
      omega
    · linarith [h3 (Or.inl hi)]
    · linarith [h4 (Or.inl hi)]
    · linarith [h3 (Or.inr hi)]
    · linarith [h4 (Or.inr hi)]
    · have hp : (0:ℤ) < (w 15)^2 := sq_pos_of_ne_zero hi
      omega
    · have hp : (0:ℤ) < (w 16)^2 := sq_pos_of_ne_zero hi
      omega
    · have hp : (0:ℤ) < (w 17)^2 := sq_pos_of_ne_zero hi
      omega
    · linarith [h5 (Or.inl hi)]
    · linarith [h5 (Or.inr hi)]
  · exact ⟨![1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0], by decide +kernel⟩

/-- The first two and the first four coordinate axes have Gram determinants 1 and 3. -/
theorem sublattice_determinants :
    (G.submatrix (fun i : Fin 2 => (i.castLE (by decide +kernel) : Fin 6)) (fun i : Fin 2 => i.castLE (by decide +kernel))).det = 1 ∧
    (G.submatrix (fun i : Fin 4 => (i.castLE (by decide +kernel) : Fin 6)) (fun i : Fin 4 => i.castLE (by decide +kernel))).det = 3 := by
  simp only [Matrix.det_succ_row_zero, Fin.sum_univ_succ]
  decide +kernel

/-- Every concave majorant of the two explicit sublattice degrees strictly exceeds
the attained exterior line degree at rank three. -/
theorem strict_gap (p : Fin 7 → ℝ) (chord : p 2 + p 4 ≤ 2*p 3)
    (rank_two : 0 ≤ p 2) (rank_four : -Real.log 3/2 ≤ p 4) :
    -Real.log 2/2 < p 3 := by linarith [hexagonal_line_gap.2.2]

/-- The two exterior basis vectors 012 and 013 attain the midpoint of the
degree chord between the displayed rank-two and rank-four sublattices. -/
def chordBlock : Matrix (Fin 2) (Fin 2) ℤ :=
  exteriorGram.submatrix (fun i : Fin 2 => (i.castLE (by decide +kernel) : Fin 20))
    (fun i : Fin 2 => i.castLE (by decide +kernel))

theorem rank_two_attains_chord : chordBlock = !![2,1;1,2] ∧ chordBlock.det = 3 ∧
    (-Real.log (chordBlock.det : ℝ)/2)/2 = (0 + (-Real.log 3/2))/2 ∧
    (-Real.log (chordBlock.det : ℝ)/2)/2 = -Real.log 3/4 ∧
    -Real.log 2/2 < (-Real.log (chordBlock.det : ℝ)/2)/2 := by
  have hd : chordBlock.det = 3 := by decide +kernel
  refine ⟨by decide +kernel,hd,?_,?_,?_⟩
  all_goals rw [hd]; push_cast
  · ring
  · ring
  · linarith [hexagonal_line_gap.2.2]


/-- Rows in a two-dimensional block are its difference and sum. Singleton rows are unchanged. -/
def eigenFrame {n : ℕ} (partner : Fin n → Fin n) : Matrix (Fin n) (Fin n) ℤ :=
  fun i j => if i=j then 1 else if partner i=j then (if i<j then -1 else 1) else 0
def rowWeights {n : ℕ} (partner : Fin n → Fin n) (i : Fin n) : ℤ := if partner i=i then 2 else 1

def basePartner : Fin 6 → Fin 6 := ![0,1,3,2,4,5]
def baseEigen : Fin 6 → ℤ := ![1,1,1,3,4,4]
def baseLower : Fin 7 → ℤ := ![1,1,1,1,3,12,48]
def exteriorPartner : Fin 20 → Fin 20 := ![1,0,2,3,4,7,8,5,6,9,10,13,14,11,12,15,16,17,19,18]
def exteriorEigen : Fin 20 → ℤ := ![1,3,4,4,3,4,4,12,12,16,3,4,4,12,12,16,12,12,16,48]

theorem eigenFrame_base :
    let V := eigenFrame basePartner
    let w := rowWeights basePartner
    Vᵀ * diagonal w * V = (2:ℤ) • 1 ∧
    Vᵀ * diagonal (fun i => w i * baseEigen i) * V = (2:ℤ) • G := by decide +kernel

theorem eigenFrame_exterior :
    let V := eigenFrame exteriorPartner
    let w := rowWeights exteriorPartner
    Vᵀ * diagonal w * V = (2:ℤ) • 1 ∧
    Vᵀ * diagonal (fun i => w i * exteriorEigen i) * V = (2:ℤ) • exteriorGram := by decide +kernel

theorem base_frame_bound {r : Fin 7} (X : Matrix (Fin 6) (Fin r.val) ℤ) (hx : 0 < (Xᵀ*X).det) :
    baseLower r ≤ (Xᵀ*G*X).det := by
  have spec : ∀ (i : Fin 7) (s : Finset (Fin 6)), s.card = i.val → baseLower i ≤ ∏ j ∈ s, baseEigen j :=
    by decide +kernel
  have h := integral_gram_lower G (eigenFrame basePartner) _ baseEigen
    (show ∀ i, 0 ≤ rowWeights basePartner i by decide +kernel)
    eigenFrame_base.1 eigenFrame_base.2 (baseLower r) (spec r) X
  exact (le_mul_of_one_le_right ((show ∀ i, 0 ≤ baseLower i by decide +kernel) r) (by omega)).trans h

theorem exterior_frame_bound {r : ℕ} (X : Matrix (Fin 20) (Fin r) ℤ) (hx : 0 < (Xᵀ*X).det) :
    (3:ℤ)^(r-1) ≤ (Xᵀ*exteriorGram*X).det := by
  have spec (s : Finset (Fin 20)) (hs : s.card=r) : (3:ℤ)^(r-1) ≤ ∏ j ∈ s, exteriorEigen j := by
    let t := s.erase 0
    have card : r-1 ≤ t.card := by
      by_cases h : (0 : Fin 20) ∈ s <;> simp [t,h,hs,Finset.card_erase_of_mem]
    have low : (3:ℤ)^t.card ≤ ∏ j ∈ t, exteriorEigen j := by
      rw [← Finset.prod_const]
      apply Finset.prod_le_prod₀ (fun _ _ => by norm_num)
      intro j hj
      exact (show ∀ i : Fin 20, i ≠ 0 → 3 ≤ exteriorEigen i by decide +kernel) j (Finset.mem_erase.mp hj).1
    exact (pow_le_pow_right₀ (by norm_num : (1:ℤ) ≤ 3) card).trans (low.trans
      (Finset.prod_le_prod_of_subset_of_one_le₀ (Finset.erase_subset _ _)
        (fun i _ => (show ∀ i, 0 ≤ exteriorEigen i by decide +kernel) i)
        (fun i _ _ => (show ∀ i, 1 ≤ exteriorEigen i by decide +kernel) i)))
  have h := integral_gram_lower exteriorGram (eigenFrame exteriorPartner) _ exteriorEigen
    (show ∀ i, 0 ≤ rowWeights exteriorPartner i by decide +kernel)
    eigenFrame_exterior.1 eigenFrame_exterior.2 _ spec X
  exact (le_mul_of_one_le_right (by positivity) (by omega)).trans h

def frameTrivector (X : Matrix (Fin 6) (Fin 3) ℤ) (i : Fin 20) := (X.submatrix (triples i) id).det

theorem frame_three_norm (X : Matrix (Fin 6) (Fin 3) ℤ) : (Xᵀ*G*X).det = normSq (frameTrivector X) := by
  classical
  let s : Subsets 3 3 := Set.powersetCard.ofFinEmbEquiv (OrderIso.refl (Fin 3)).toOrderEmbedding
  have full : ((orderedRows s) : Fin 3 → Fin 3) = id := congrArg DFunLike.coe
    (Set.powersetCard.ofFinEmbEquiv.symm_apply_apply (OrderIso.refl (Fin 3)).toOrderEmbedding)
  have fact := congrFun (congrFun (compound_mul 3 Xᵀ (G*X)) s) s
  rw [compound_mul 3 G X] at fact
  change ((Xᵀ*(G*X)).submatrix (orderedRows s) (orderedRows s)).det = _ at fact
  rw [full,Matrix.submatrix_id_id,← Matrix.mul_assoc] at fact
  rw [fact,normSq,Matrix.mul_apply,dotProduct]
  rw [← Equiv.sum_comp tripleEquiv]
  apply Finset.sum_congr rfl
  intro a _
  have e (i : Fin 20) : ((orderedRows (tripleEquiv i)) : Fin 3 → Fin 6) = triples i :=
    congrArg DFunLike.coe (sortedTriple i)
  have left : compound 3 Xᵀ s (tripleEquiv a) = frameTrivector X a := by
    simp only [compound,full,e,frameTrivector]
    exact Matrix.det_transpose _
  rw [left]
  congr 1
  rw [Matrix.mul_apply,Matrix.mulVec,dotProduct,← Equiv.sum_comp tripleEquiv]
  apply Finset.sum_congr rfl
  intro b _
  simp only [compound,full,e,frameTrivector,wedge₃,Matrix.det_fin_three,det₃]

theorem frame_three_lower (X : Matrix (Fin 6) (Fin 3) ℤ) (hx : 0 < (Xᵀ * X).det) :
    2 ≤ (Xᵀ*G*X).det := by
  have pos := base_frame_bound (r := 3) X hx
  rw [frame_three_norm] at pos ⊢
  apply line_minimum.1
  intro h
  rw [h] at pos
  norm_num [baseLower,normSq] at pos


def axisFrame (n r : ℕ) : Matrix (Fin n) (Fin r) ℤ := fun i j => if i.val=j.val then 1 else 0
noncomputable def frameDegree {n r : ℕ} (H : Matrix (Fin n) (Fin n) ℤ) (X : Matrix (Fin n) (Fin r) ℤ) : ℝ :=
  -Real.log ((Xᵀ*H*X).det : ℝ)/2

noncomputable def baseChord (r : Fin 7) : ℝ := 0 - Real.log 3/4 * rankLoss 2 r
def MajorizesG (p : Fin 7 → ℝ) := p 0 = 0 ∧ RankConcave p ∧ ∀ (r : Fin 7)
  (X : Matrix (Fin 6) (Fin r.val) ℤ), 0 < (Xᵀ*X).det → frameDegree G X ≤ p r

theorem base_chord_majorizes : MajorizesG baseChord := by
  have l : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
  refine ⟨by norm_num [baseChord,rankLoss],penalty_concave (fun _ => 0) (by intro _ _ _ _ _; norm_num)
    2 (by positivity),?_⟩
  intro r X hx
  let d := (Xᵀ*G*X).det
  have lo := base_frame_bound X hx
  change baseLower r ≤ d at lo
  have num : ∀ (g : Fin 7) (t : ℤ), baseLower g ≤ t → (g=3 → 2 ≤ t) →
      1 ≤ t ∧ (3:ℤ)^(g.val-2) ≤ t^2 := by
    intro g t
    fin_cases g <;> norm_num [baseLower] <;> intro h <;>
      first | exact ⟨h,h.trans (le_abs_self _)⟩ |
              exact ⟨by omega,by nlinarith [sq_nonneg (t-1),sq_nonneg (t-3),sq_nonneg (t-12),sq_nonneg (t-48)]⟩ |
              intro k; exact ⟨by omega,by nlinarith [sq_nonneg (t-2)]⟩
  have low := num r d lo (by rintro rfl; exact frame_three_lower X hx)
  have h : (3:ℝ)^(r.val-2) ≤ (d:ℝ)^2 := by exact_mod_cast low.2
  have logs := Real.log_le_log (by positivity) h
  rw [Real.log_pow,Real.log_pow] at logs
  have loss : rankLoss 2 r = ((r.val-2:ℕ):ℝ) := by
    by_cases le : 2 ≤ r.val
    · have hreal : (2:ℝ) ≤ r.val := by exact_mod_cast le
      simp [rankLoss,Nat.cast_sub le,hreal]
    · have le' : (r.val:ℝ) ≤ 2 := by exact_mod_cast (show r.val ≤ 2 by omega)
      simp [rankLoss,max_eq_left (sub_nonpos.mpr le'),Nat.sub_eq_zero_of_le (by omega : r.val ≤ 2)]
  change -Real.log (d:ℝ)/2 ≤ 0-Real.log 3/4 * rankLoss 2 r
  rw [loss]; push_cast at logs; linarith

/-- The rank-three polygon is the infimum of all admissible concave majorants at rank three. -/
noncomputable def polygonThree : ℝ := sInf {z : ℝ | ∃ p, MajorizesG p ∧ p 3 = z}

theorem polygon_three_eq : polygonThree = -Real.log 3/4 := by
  apply IsLeast.csInf_eq
  constructor
  · exact ⟨baseChord,base_chord_majorizes,by norm_num [baseChord,rankLoss]; ring⟩
  · rintro _ ⟨p,⟨_,hc,hp⟩,rfl⟩
    have a := hp 2 (axisFrame 6 2) (by decide +kernel)
    have b := hp 4 (axisFrame 6 4) (by decide +kernel)
    have d₂ : ((axisFrame 6 2)ᵀ*G*axisFrame 6 2).det = 1 := by decide +kernel
    have d₄ : ((axisFrame 6 4)ᵀ*G*axisFrame 6 4).det = 3 := by
      simp only [Matrix.det_succ_row_zero,Fin.sum_univ_succ]; decide +kernel
    simp only [frameDegree,d₂,d₄,Int.cast_one,Real.log_one,neg_zero,zero_div,Int.cast_ofNat] at a b
    linarith [hc 2 3 4 rfl rfl]

def exteriorSlopeSet : Set ℝ := {s | ∃ (r : ℕ) (X : Matrix (Fin 20) (Fin r) ℤ),
  0 < r ∧ 0 < (Xᵀ*X).det ∧ s = frameDegree exteriorGram X / r}

theorem exterior_slope_max : IsGreatest exteriorSlopeSet (-Real.log 3/4) := by
  constructor
  · refine ⟨2,axisFrame 20 2,by decide +kernel,by decide +kernel,?_⟩
    have h : ((axisFrame 20 2)ᵀ*exteriorGram*axisFrame 20 2).det = 3 := by decide +kernel
    rw [frameDegree,h]; push_cast; ring
  · rintro _ ⟨r,X,hr,hx,rfl⟩
    have low := exterior_frame_bound X hx
    let d := (Xᵀ*exteriorGram*X).det
    change (3:ℤ)^(r-1) ≤ d at low
    change (-Real.log (d:ℝ)/2)/r ≤ _
    by_cases e : r=1
    · subst r
      let w := fun i => X i 0
      have eq : d = normSq w := by
        rw [normSq,exterior_gram_eq,Matrix.dotProduct_mulVec]
        simp [d,w,Matrix.mul_apply,Matrix.vecMul,dotProduct]
      have nz : w ≠ 0 := by
        intro hz
        have hX : X = 0 := by ext i j; fin_cases j; exact congrFun hz i
        simp [hX] at hx
      have h : (2:ℝ) ≤ d := by exact_mod_cast (eq ▸ line_minimum.1 w nz : 2 ≤ d)
      have logs := Real.log_le_log (by norm_num) h
      norm_num only [Nat.cast_one,div_one]
      linarith [hexagonal_line_gap.2.2]
    · have le : (3:ℝ)^(r-1) ≤ d := by exact_mod_cast low
      have logs := Real.log_le_log (by positivity) le
      rw [Real.log_pow,Nat.cast_sub (by omega : 1 ≤ r),Nat.cast_one] at logs
      have hr' : (2:ℝ) ≤ r := by exact_mod_cast (show 2 ≤ r by omega)
      apply (div_le_iff₀ (show (0:ℝ) < r by positivity)).mpr
      nlinarith [mul_nonneg (sub_nonneg.mpr hr') (Real.log_nonneg (by norm_num : (1:ℝ) ≤ 3))]

theorem maximal_exterior_slope_eq_polygon : sSup exteriorSlopeSet = polygonThree ∧
    -Real.log 2/2 < sSup exteriorSlopeSet := by
  rw [exterior_slope_max.csSup_eq,polygon_three_eq]
  exact ⟨rfl,hexagonal_line_gap.2.2⟩

end ExteriorCounterexample
end DeGalaxify
