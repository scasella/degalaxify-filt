module
public import Mathlib.RingTheory.Ideal.Operations
public import Mathlib.Data.ZMod.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section
namespace DeGalaxify
variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

/-- The inverse image under multiplication is an integral submodule of the parent. -/
theorem ramified_principal_div (π : R) (W : Submodule R M) (degree : Submodule R M → ℝ)
    (contained : W ≤ LinearMap.range (LinearMap.lsmul R M π))
    {Δ : ℝ} (positive : 0 < Δ)
    (shift : degree (W.comap (LinearMap.lsmul R M π)) = degree W + Δ) :
    (W.comap (LinearMap.lsmul R M π)).map (LinearMap.lsmul R M π) = W ∧
    degree W < degree (W.comap (LinearMap.lsmul R M π)) := by
  exact ⟨by rw [Submodule.map_comap_eq,inf_eq_right.mpr contained],by linarith⟩

/-- Two rows encode two elements of a rank-two module. Their determinant vanishes on an R-line. -/
def sameLine (a b : R × R) := a.1*b.2 = a.2*b.1

structure RamifiedParameter (R : Type*) [CommRing R] where
  π : R
  residue : R →+* ZMod 2
  divides : ∀ x, residue x = 0 ↔ ∃ z, x = π*z
  cancel : Function.Injective (π * ·)

namespace RamifiedParameter
variable (s : RamifiedParameter R)
def primitive (a : R × R) : Prop := s.residue a.1 ≠ 0 ∨ s.residue a.2 ≠ 0
def scale (b : R × R) : R × R := (s.π*b.1,s.π*b.2)

theorem forward_cover (a b : R × R) (hp : s.primitive a) (hl : sameLine a b) :
    ∃ c, sameLine a c ∧ (b = s.scale c ∨ b = a + s.scale c) := by
  obtain ⟨x,y⟩ := a
  obtain ⟨u,v⟩ := b
  change s.residue x ≠ 0 ∨ s.residue y ≠ 0 at hp
  change x*v = y*u at hl
  have moddet : s.residue x * s.residue v = s.residue y * s.residue u := by
    simpa using congrArg s.residue hl
  have split : ∀ i j k l : ZMod 2, (i ≠ 0 ∨ j ≠ 0) → i*l=j*k →
      (k=0 ∧ l=0) ∨ (k=i ∧ l=j) := by decide +kernel
  rcases split _ _ _ _ hp moddet with h|h
  · obtain ⟨u',hu⟩ := (s.divides u).mp h.1
    obtain ⟨v',hv⟩ := (s.divides v).mp h.2
    refine ⟨(u',v'),s.cancel ?_,Or.inl (Prod.ext hu hv)⟩
    change s.π*(x*v') = s.π*(y*u')
    rw [hu,hv] at hl
    linear_combination hl
  · obtain ⟨u',hu⟩ := (s.divides (u-x)).mp (by simp [h.1])
    obtain ⟨v',hv⟩ := (s.divides (v-y)).mp (by simp [h.2])
    refine ⟨(u',v'),s.cancel ?_,Or.inr (Prod.ext (by change u=x+s.π*u'; linear_combination hu)
      (by change v=y+s.π*v'; linear_combination hv))⟩
    change s.π*(x*v') = s.π*(y*u')
    linear_combination hl + y*hu - x*hv

/-- The first coefficient remains primitive along each forward branch. -/
inductive PAdicCertTree : ((R × R) → (R × R) → Prop) → Prop where
  | leaf {P} (bound : ∀ a b, P a b) : PAdicCertTree P
  | fork {P} (straight : PAdicCertTree (fun a b => P a (s.scale b)))
      (diagonal : PAdicCertTree (fun a b => P a (a + s.scale b))) : PAdicCertTree P

theorem forward_tree_soundness {P : (R × R) → (R × R) → Prop} (t : s.PAdicCertTree P)
    (a b : R × R) (primitive : s.primitive a) (parallel : sameLine a b) : P a b := by
  induction t generalizing a b with
  | leaf bound => exact bound a b
  | fork _ _ left right =>
    obtain ⟨c,h,hb|hb⟩ := s.forward_cover a b primitive parallel
    · exact hb ▸ left a c primitive h
    · exact hb ▸ right a c primitive h

end RamifiedParameter

/-- Coverage at the root and every subsequent branch for arbitrary integral collinear columns. -/
theorem padic_tree_soundness (s : RamifiedParameter R) {P : (R × R) → (R × R) → Prop}
    (first : s.PAdicCertTree (fun a b => P a (s.scale b)))
    (second : s.PAdicCertTree (fun a b => P (s.scale b) a))
    (diagonal : s.PAdicCertTree (fun a b => P a (a+s.scale b)))
    (a b : R × R) (prim : s.primitive a ∨ s.primitive b) (parallel : sameLine a b) : P a b := by
  classical
  by_cases ha : s.primitive a
  · obtain ⟨c,h,hb|hb⟩ := s.forward_cover a b ha parallel
    · exact hb ▸ s.forward_tree_soundness first a c ha h
    · exact hb ▸ s.forward_tree_soundness diagonal a c ha h
  · have hb := prim.resolve_left ha
    have rev : sameLine b a := by unfold sameLine at *; rw [mul_comm b.1, mul_comm b.2,parallel]
    obtain ⟨c,h,eq|eq⟩ := s.forward_cover b a hb rev
    · exact eq ▸ s.forward_tree_soundness second b c hb h
    · have hp : s.residue s.π = 0 := (s.divides _).mpr ⟨1,by simp⟩
      apply False.elim (ha ?_)
      rw [eq]
      simpa [RamifiedParameter.primitive,RamifiedParameter.scale,hp] using hb

end DeGalaxify
