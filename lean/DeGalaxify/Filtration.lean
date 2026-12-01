module
public import DeGalaxify.ArakelovPlucker
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

@[expose] public section
namespace DeGalaxify

variable {δ : ℕ}

/-- At a strict corner, the candidate of that rank attains the actual hull value. -/
theorem corner_touches {S : Set (Ranks δ)} {d p : Ranks δ → ℝ} (h : PolygonHull S d p)
    {i g j : Ranks δ} (hl : i.val+1=g.val) (hr : g.val+1=j.val)
    (corner : p i + p j < 2*p g) : g ∈ S ∧ d g = p g := by
  classical
  have mem := corner_mem h hl hr corner
  refine ⟨mem, le_antisymm (h.majorizes g mem) ?_⟩
  let mid := max (d g) ((p i+p j)/2)
  let q := fun k => if k = g then mid else p k
  have hm : mid ≤ p g := max_le (h.majorizes g mem) (by linarith)
  have leq k : q k ≤ p k := by by_cases e : k = g <;> simp_all [q]
  have conc : RankConcave q := by
    intro a b c hab hbc
    by_cases e : b = g
    · subst b
      have ea : a = i := Fin.ext (by omega)
      have ec : c = j := Fin.ext (by omega)
      subst a; subst c
      have hmid : (p i + p j)/2 ≤ q g := by simp [q, mid]
      linarith [leq i, leq j]
    · have hb : q b = p b := by simp [q,e]
      linarith [leq a, leq c, h.concave a b c hab hbc]
  have bound := h.least q conc (fun k hk => by
    by_cases e : k = g
    · subst k; simp [q, mid]
    · simpa [q,e] using h.majorizes k hk) g
  simp [q] at bound
  rcases le_max_iff.mp bound with l | l
  · exact l
  · linarith

def rankAt (δ n : ℕ) : Ranks δ := ⟨min n δ, by omega⟩

theorem rankAt_val {δ n : ℕ} (hn : n ≤ δ) : (rankAt δ n).val = n := min_eq_left hn

theorem rank_step_mono (p : Ranks δ → ℝ) (hc : RankConcave p) {a b : ℕ}
    (hab : a ≤ b) (hb : b+1 ≤ δ) :
    p (rankAt δ (b+1)) - p (rankAt δ b) ≤ p (rankAt δ (a+1)) - p (rankAt δ a) := by
  induction b, hab using Nat.le_induction with
  | base => rfl
  | succ b _ ih =>
    have c := hc (rankAt δ b) (rankAt δ (b+1)) (rankAt δ (b+2))
      (by rw [rankAt_val (by omega), rankAt_val (by omega)]) (by rw [rankAt_val (by omega), rankAt_val (by omega)])
    linarith [ih (by omega)]

theorem concave_opposite (p : Ranks δ → ℝ) (hc : RankConcave p) {g c : ℕ}
    (pos : 1 ≤ c) (left : c ≤ g) (right : g+c ≤ δ) :
    p (rankAt δ (g-c)) + p (rankAt δ (g+c)) ≤
    p (rankAt δ (g-1)) + p (rankAt δ (g+1)) := by
  induction c, pos using Nat.le_induction with
  | base => rfl
  | succ c hc' ih =>
    have t := rank_step_mono p hc (a := g-(c+1)) (b := g+c) (by omega) (by omega)
    rw [show g-(c+1)+1 = g-c by omega] at t
    rw [← Nat.add_assoc] at right ⊢
    linarith [ih (by omega) (by omega)]

section Terms
variable {F V : Type*} [Field F] [AddCommGroup V] [Module F V] [FiniteDimensional F V]
local notation "Sub" => Submodule F V
local notation "dim" => Module.finrank F

/-- Rational spans model saturated submodules. The degree of the saturated sum and
intersection satisfies the usual supermodular inequality. -/
theorem high_degree_unique (p : Ranks δ → ℝ) (concave : RankConcave p)
    (degree : Sub → ℝ) (ambient : dim V = δ)
    (upper : ∀ X : Sub, degree X ≤ p (rankAt δ (dim X)))
    (supermodular : ∀ X Y : Sub, degree X + degree Y ≤ degree (X ⊓ Y) + degree (X ⊔ Y))
    (X W : Sub) {g : ℕ} (hX : dim X = g) (hW : dim W = g)
    (large : p (rankAt δ (g-1)) + p (rankAt δ (g+1)) < degree X + degree W) : X = W := by
  by_contra ne
  let a := dim ↥(X ⊓ W)
  let b := dim ↥(X ⊔ W)
  have ha : a ≤ g := hX ▸ Submodule.finrank_mono (show X ⊓ W ≤ X from inf_le_left)
  have lt : a < g := by
    by_contra! he
    have e₁ := Submodule.eq_of_le_of_finrank_le (show X ⊓ W ≤ X from inf_le_left) (by simpa [hX] using he)
    have e₂ := Submodule.eq_of_le_of_finrank_le (show X ⊓ W ≤ W from inf_le_right) (by simpa [hW] using he)
    exact ne (e₁.symm.trans e₂)
  have total : b+a=g+g := by simpa only [b,a,hX,hW] using Submodule.finrank_sup_add_finrank_inf_eq X W
  have hb : b ≤ δ := ambient ▸ (X ⊔ W).finrank_le
  have shrink := concave_opposite p concave (g := g) (c := g-a) (by omega) (by omega) (by omega)
  rw [show g-(g-a) = a by omega, show g+(g-a) = b by omega] at shrink
  linarith [upper (X ⊓ W), upper (X ⊔ W), supermodular X W]

/-- A degree-preserving linear symmetry fixes each canonical subspace at a strict corner. -/
theorem canonical_term_invariant (p : Ranks δ → ℝ) (concave : RankConcave p)
    (degree : Sub → ℝ) (ambient : dim V = δ)
    (upper : ∀ X : Sub, degree X ≤ p (rankAt δ (dim X)))
    (supermodular : ∀ X Y : Sub, degree X + degree Y ≤ degree (X ⊓ Y) + degree (X ⊔ Y))
    (f : V ≃ₗ[F] V) (isometry : ∀ X : Sub, degree (X.map f.toLinearMap) = degree X)
    (W : Sub) {g : ℕ} (rankW : dim W = g) (height : degree W = p (rankAt δ g))
    (corner : p (rankAt δ (g-1)) + p (rankAt δ (g+1)) < 2*p (rankAt δ g)) :
    W.map f.toLinearMap = W := by
  apply high_degree_unique p concave degree ambient upper supermodular _ W ((f.finrank_map_eq W).trans rankW) rankW
  rw [isometry,height]; linarith

/-- Restriction of the cyclotomic symmetry ζᴺ squares to minus the identity.
The determinant of its restriction forces even rank over every ordered base field. -/
theorem even_rank_of_complex_structure {K E : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    [AddCommGroup E] [Module K E] [FiniteDimensional K E] (W : Submodule K E)
    (J : E →ₗ[K] E) (stable : ∀ x ∈ W, J x ∈ W) (square : ∀ x, J (J x) = -x) :
    Even (Module.finrank K W) := by
  let A : W →ₗ[K] W := J.restrict stable
  have ha : A * A = (-1:K) • (LinearMap.id : W →ₗ[K] W) := by
    ext x
    change J (J ↑x) = (-1:K) • (x:E)
    simp [square]
  have d := congrArg LinearMap.det ha
  rw [map_mul, LinearMap.det_smul,LinearMap.det_id,mul_one] at d
  by_contra he
  rw [(Nat.not_even_iff_odd.mp he).neg_one_pow] at d
  nlinarith [mul_self_nonneg (LinearMap.det A)]

/-- Recovery of the actual saturated term from a certified modification. The
jump is the difference of the two adjacent slopes in the modified lattice. -/
theorem ramified_filtration_isolation
    (degree : Sub → ℝ) (ambient : dim V = δ) (pU pW d : Ranks δ → ℝ)
    (candidates : Set Sub) (S : Set (Ranks δ)) (W : Sub) {i g j : Ranks δ}
    (hl : i.val+1=g.val) (hr : g.val+1=j.val) (hW : dim W = g.val) (attains : degree W = pU g)
    (hu : RankConcave pU) (hw : PolygonHull S d pW)
    (upper : ∀ X : Sub, degree X ≤ pU (rankAt δ (dim X)))
    (supermodular : ∀ X Y : Sub, degree X + degree Y ≤ degree (X ⊓ Y) + degree (X ⊔ Y))
    (realized : ∀ k ∈ S, ∃ X ∈ candidates, dim X = k.val ∧ degree X = d k)
    {η varpi : ℝ} (bounds : ∀ k, pW k ≤ pU k ∧ pU k ≤ pW k + η)
    (jump : varpi < 2*pU g - pU i - pU j) (accuracy : 2*η < varpi) : W ∈ candidates := by
  have hc := (vertex_isolation hw bounds hl hr (lt_trans accuracy jump)).1
  obtain ⟨mem, height⟩ := corner_touches hw hl hr (by linarith [(bounds i).1,(bounds j).1])
  obtain ⟨X, hx, rx, dx⟩ := realized g mem
  have ei : rankAt δ (g.val-1) = i := Fin.ext (by rw [rankAt_val (by omega)]; omega)
  have ej : rankAt δ (g.val+1) = j := Fin.ext (by rw [rankAt_val (by omega)]; omega)
  have e := high_degree_unique pU hu degree ambient upper supermodular X W rx hW (by
    rw [ei,ej,dx,height,attains]; linarith [(bounds g).1])
  exact e ▸ hx
def rankLoss (g k : Ranks δ) : ℝ := max 0 ((k.val:ℝ) - (g.val:ℝ))

theorem penalty_concave (p : Ranks δ → ℝ) (hp : RankConcave p) (g : Ranks δ) {τ : ℝ} (ht : 0 ≤ τ) :
    RankConcave (fun k => p k - τ*rankLoss g k) := by
  intro a b c hl hr
  have hl' : (a.val:ℝ)+1 = b.val := by exact_mod_cast hl
  have hr' : (b.val:ℝ)+1 = c.val := by exact_mod_cast hr
  have cvx : 2 * rankLoss g b ≤ rankLoss g a + rankLoss g c := by
    unfold rankLoss
    rcases le_total (b.val:ℝ) (g.val:ℝ) with l|l
    · rw [max_eq_left (by linarith : (b.val:ℝ)-g.val ≤ 0)]
      linarith [le_max_left (0:ℝ) ((a.val:ℝ)-g.val),le_max_left (0:ℝ) ((c.val:ℝ)-g.val)]
    · rw [max_eq_right (by linarith : (0:ℝ) ≤ b.val-g.val)]
      linarith [le_max_right (0:ℝ) ((a.val:ℝ)-g.val),le_max_right (0:ℝ) ((c.val:ℝ)-g.val)]
  dsimp only
  nlinarith [hp a b c hl hr, mul_le_mul_of_nonneg_left cvx ht]

/-- Determination of a filtration term from the index formula in the elementary
modification. The integer e(X) is the dimension of the part of the reduced
submodule lying in the selected residue subspace. -/
theorem ramified_prime_filtration_recovery
    (deg degM : Sub → ℝ) (ambient : dim V = δ) (p pM pW dM dW : Ranks δ → ℝ)
    (candidates : Set Sub) (S : Set (Ranks δ)) (W : Sub) {i g j : Ranks δ}
    (hl : i.val+1=g.val) (hr : g.val+1=j.val) (hW : dim W = g.val) (attains : deg W = p g)
    (hp : RankConcave p) (corner : p i + p j < 2*p g)
    (upper : ∀ X : Sub, deg X ≤ p (rankAt δ (dim X)))
    (modHull : PolygonHull Set.univ dM pM) (hw : PolygonHull S dW pW)
    (best : ∀ k, ∃ X : Sub, dim X = k.val ∧ degM X = dM k)
    (allDeg : ∀ X : Sub, degM X ≤ dM (rankAt δ (dim X)))
    (supermodular : ∀ X Y : Sub, degM X + degM Y ≤ degM (X ⊓ Y) + degM (X ⊔ Y))
    (realized : ∀ k ∈ S, ∃ X ∈ candidates, dim X = k.val ∧ degM X = dW k)
    (e : Sub → ℕ) (cap : ∀ X, e X ≤ dim X ∧ e X ≤ g.val) (retained : e W = dim W)
    {η τ : ℝ} (hτ : 0 ≤ τ) (accuracy : 2*η < τ)
    (index : ∀ X : Sub, degM X = deg X - τ*((dim X:ℝ) - (e X:ℝ)))
    (bounds : ∀ k, pW k ≤ pM k ∧ pM k ≤ pW k + η) : W ∈ candidates := by
  have atRank (k : Ranks δ) : rankAt δ k.val = k := Fin.ext (rankAt_val (by omega))
  have barrier : ∀ k, pM k ≤ p k - τ*rankLoss g k := by
    apply modHull.least _ (penalty_concave p hp g hτ)
    intro k _
    obtain ⟨X,rx,dx⟩ := best k
    have up := upper X
    rw [rx,atRank] at up
    have c1 : (e X:ℝ) ≤ (k.val:ℝ) := by exact_mod_cast (rx ▸ (cap X).1)
    have c2 : (e X:ℝ) ≤ (g.val:ℝ) := by exact_mod_cast (cap X).2
    have loss : rankLoss g k ≤ (k.val:ℝ) - e X := max_le (by linarith) (by linarith)
    rw [← dx, index,rx]
    linarith [mul_le_mul_of_nonneg_left loss hτ]
  have height : degM W = p g := by rw [index, retained, sub_self, mul_zero, sub_zero, attains]
  have upM (X : Sub) := (allDeg X).trans (modHull.majorizes _ trivial)
  have peak : degM W = pM g := by
    have bot := upM W
    rw [hW,atRank] at bot
    simpa [rankLoss,← height] using le_antisymm bot (by simpa [rankLoss,height] using barrier g)
  apply ramified_filtration_isolation degM ambient pM pW dW candidates S W hl hr hW peak
    modHull.concave hw upM supermodular realized bounds (varpi := τ) _ accuracy
  have leig : i.val ≤ g.val := by omega
  have li : rankLoss g i = 0 := max_eq_left (sub_nonpos.mpr (by exact_mod_cast leig))
  have rj : rankLoss g j = 1 := by
    have e' : (g.val:ℝ)+1 = j.val := by exact_mod_cast hr
    unfold rankLoss; rw [show (j.val:ℝ) - g.val = 1 by linarith]; norm_num
  have bi := barrier i
  have bj := barrier j
  rw [li,mul_zero,sub_zero] at bi
  rw [rj,mul_one] at bj
  linarith

end Terms
end DeGalaxify
