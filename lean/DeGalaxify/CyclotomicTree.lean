module
public import DeGalaxify.PAdic
public import DeGalaxify.QuadraticCertificates

@[expose] public section
open Matrix Finset
open scoped BigOperators ComplexOrder
namespace DeGalaxify
abbrev O₂ := QuadraticAlgebra ℤ 2 0
def thetaInt : O₂ := ⟨0,1⟩
abbrev R₈ := QuadraticAlgebra O₂ (-1) thetaInt
def uniformizer : R₈ := ⟨1,-1⟩

def incO : O₂ →+* E₂ where
  toFun x := ⟨(x.re : ℚ),(x.im : ℚ)⟩
  map_one' := rfl
  map_zero' := rfl
  map_add' x y := by ext <;> simp
  map_mul' x y := by ext <;> simp

theorem norm_incO (x : O₂) : (incO x).norm = (x.norm : ℚ) := by
  simp [incO,QuadraticAlgebra.norm_def]

def res₈ : R₈ →+* ZMod 2 where
  toFun x := (x.re.re : ZMod 2) + x.im.re
  map_one' := by decide +kernel
  map_zero' := by decide +kernel
  map_add' x y := by simp; ring
  map_mul' x y := by
    simp [thetaInt]
    ring_nf
    simp [show (2 : ZMod 2) = 0 by decide +kernel]

theorem uniformizer_re (z : R₈) : (uniformizer*z).re = z.re + z.im := by
  change 1*z.re + (-1)*(-1)*z.im = _; ring

theorem uniformizer_im (z : R₈) : (uniformizer*z).im = z.im-z.re-thetaInt*z.im := by
  change 1*z.im + (-1)*z.re + thetaInt*(-1)*z.im = _; ring

theorem uniformizer_mul (a b c d : ℤ) :
    uniformizer * (⟨⟨a,b⟩,⟨c,d⟩⟩ : R₈) = ⟨⟨a+c,b+d⟩,⟨c-a-2*d,d-b-c⟩⟩ := by
  apply QuadraticAlgebra.ext <;> first | rw [uniformizer_re] | rw [uniformizer_im]
  all_goals apply QuadraticAlgebra.ext <;> simp [thetaInt]

def param₈ : RamifiedParameter R₈ where
  π := uniformizer
  residue := res₈
  divides x := by
    obtain ⟨⟨a,b⟩,⟨c,d⟩⟩ := x
    constructor
    · intro h
      change (a : ZMod 2) + c = 0 at h
      rw [← Int.cast_add, ZMod.intCast_zmod_eq_zero_iff_dvd] at h
      obtain ⟨k,hk⟩ := h
      -- If z = u+vζ, then (1-ζ)z = (u+v) + ((1-θ)v-u)ζ.
      -- Division by 2-θ sends (a+c)+(b+d)θ to (a+c+b+d)+(k+b+d)θ.
      refine ⟨⟨⟨a-(a+c+b+d), b-(k+b+d)⟩,⟨a+c+b+d,k+b+d⟩⟩,?_⟩
      rw [uniformizer_mul]
      ext <;> dsimp <;> omega
    · rintro ⟨z,hz⟩
      rw [hz,map_mul,show res₈ uniformizer = 0 by decide +kernel,zero_mul]
  cancel := by
    rintro ⟨⟨a,b⟩,⟨c,d⟩⟩ ⟨⟨u,v⟩,⟨w,z⟩⟩ eq
    dsimp only at eq
    rw [uniformizer_mul,uniformizer_mul] at eq
    have e₁ := congrArg (fun t : R₈ => t.re.re) eq
    have e₂ := congrArg (fun t : R₈ => t.re.im) eq
    have e₃ := congrArg (fun t : R₈ => t.im.re) eq
    have e₄ := congrArg (fun t : R₈ => t.im.im) eq
    dsimp at e₁ e₂ e₃ e₄
    ext <;> dsimp <;> omega

/-- The depth-two generator differs from the real prime by the unit −ζ. -/
theorem uniformizer_square_ideal :
    (Ideal.span {uniformizer} : Ideal R₈)^2 = Ideal.span {(⟨2-thetaInt,0⟩ : R₈)} := by
  have unit : IsUnit (⟨0,-1⟩ : R₈) := isUnit_iff_exists_inv.mpr
    ⟨⟨-thetaInt,1⟩,by decide +kernel⟩
  rw [Ideal.span_singleton_pow,show uniformizer^2 = (⟨0,-1⟩ : R₈) * ⟨2-thetaInt,0⟩ by decide +kernel,
    Ideal.span_singleton_mul_left_unit unit]

abbrev SecondResidue := QuadraticAlgebra (ZMod 2) 0 0

/-- The two coefficients of the reduction in the basis (1, 1−ζ). -/
def residueSquare : R₈ →+* SecondResidue where
  toFun x := ⟨(x.re.re : ZMod 2) + x.im.re, x.im.re⟩
  map_one' := by decide +kernel
  map_zero' := by decide +kernel
  map_add' x y := by ext <;> simp; ring
  map_mul' x y := by
    ext <;> simp [thetaInt] <;> ring_nf <;> simp [show (2 : ZMod 2) = 0 by decide +kernel]

theorem real_prime_div (x : O₂) : (x.re : ZMod 2) = 0 ↔ ∃ y, x=(2-thetaInt)*y := by
  rw [ZMod.intCast_zmod_eq_zero_iff_dvd]
  obtain ⟨a,b⟩ := x
  constructor
  · rintro ⟨k,hk⟩
    change a = 2*k at hk
    subst a
    refine ⟨⟨b+2*k,b+k⟩,?_⟩
    apply QuadraticAlgebra.ext
    · change 2*k = 2*(b+2*k)+2*(-1)*(b+k)
      ring
    · change b = 2*(b+k)+(-1)*(b+2*k)+0*(-1)*(b+k)
      ring
  · rintro ⟨⟨c,d⟩,h⟩
    refine ⟨c-d,?_⟩
    have e := congrArg QuadraticAlgebra.re h
    change a = 2*c+2*(-1)*d at e
    change a = 2*(c-d)
    linarith

theorem residueSquare_ker : RingHom.ker residueSquare = (Ideal.span {uniformizer}:Ideal R₈)^2 := by
  rw [uniformizer_square_ideal]
  ext x
  rw [RingHom.mem_ker,Ideal.mem_span_singleton]
  constructor
  · intro h
    have h₁ := congrArg QuadraticAlgebra.re h
    have h₂ := congrArg QuadraticAlgebra.im h
    change (x.re.re:ZMod 2) + x.im.re = 0 at h₁
    change (x.im.re:ZMod 2) = 0 at h₂
    rw [h₂,add_zero] at h₁
    obtain ⟨u,hu⟩ := (real_prime_div x.re).mp h₁
    obtain ⟨v,hv⟩ := (real_prime_div x.im).mp h₂
    refine ⟨⟨u,v⟩,?_⟩
    apply QuadraticAlgebra.ext
    · change x.re = (2-thetaInt)*u + (-1)*0*v
      simpa using hu
    · change x.im = (2-thetaInt)*v + 0*u + thetaInt*0*v
      simpa using hv
  · rintro ⟨y,rfl⟩
    change residueSquare (⟨2-thetaInt,0⟩ * y) = 0
    rw [map_mul,show residueSquare ⟨2-thetaInt,0⟩=0 by decide +kernel,zero_mul]

theorem residueSquare_surjective : Function.Surjective residueSquare := by
  rintro ⟨a,b⟩
  refine ⟨⟨⟨((a.val:ℤ)-(b.val:ℤ)),0⟩,⟨(b.val:ℤ),0⟩⟩,?_⟩
  fin_cases a <;> fin_cases b <;> decide +kernel

noncomputable def secondResidueEquiv : R₈ ⧸ (Ideal.span {uniformizer} : Ideal R₈)^2 ≃+* SecondResidue := by
  rw [← residueSquare_ker]
  exact residueSquare.quotientKerEquivOfSurjective residueSquare_surjective

theorem secondResidue_isUnit_iff (x : SecondResidue) : IsUnit x ↔ x.re = 1 := by
  obtain ⟨a,b⟩ := x
  constructor
  · intro h
    obtain ⟨y,hy⟩ := isUnit_iff_exists_inv.mp h
    have e := congrArg QuadraticAlgebra.re hy
    change a*y.re + 0*b*y.im = 1 at e
    change a = 1
    by_cases az : a = 0
    · simp [az] at e
    · exact (show ∀ t : ZMod 2, t ≠ 0 → t = 1 by decide +kernel) a az
  · intro h
    change a = 1 at h
    subst a
    exact isUnit_iff_exists_inv.mpr ⟨⟨1,b⟩,by fin_cases b <;> decide +kernel⟩

def secondLines : Fin 6 → SecondResidue × SecondResidue :=
  let e : SecondResidue := ⟨0,1⟩
  ![(1,0), (1,e), (0,1), (e,1), (1,1), (1,1+e)]

/-- Six representatives of the primitive pairs modulo units, in the order of the tree. -/
theorem six_second_lines (x y : SecondResidue) (hp : x.re=1 ∨ y.re=1) :
    ∃! i : Fin 6, ∃ b : ZMod 2, x=(⟨1,b⟩:SecondResidue)*(secondLines i).1 ∧
      y=(⟨1,b⟩:SecondResidue)*(secondLines i).2 := by
  obtain ⟨a,b⟩ := x
  obtain ⟨c,d⟩ := y
  revert hp
  revert a b c d
  unfold ExistsUnique
  decide +kernel

/-- A maximizing line is primitive whenever division preserves lines and raises degree. -/
theorem ramified_maximizer_primitive {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (π : R) (line : Submodule R M → Prop) (degree : Submodule R M → ℝ) (W : Submodule R M)
    (hw : line W) {Δ : ℝ} (positive : 0 < Δ)
    (division : ∀ V, line V → V ≤ LinearMap.range (LinearMap.lsmul R M π) →
      line (V.comap (LinearMap.lsmul R M π)) ∧ degree (V.comap (LinearMap.lsmul R M π)) = degree V + Δ)
    (maximum : ∀ V, line V → degree V ≤ degree W) : ¬ W ≤ LinearMap.range (LinearMap.lsmul R M π) := by
  intro contained
  obtain ⟨valid,shift⟩ := division W hw contained
  exact (ramified_principal_div π W degree contained positive shift).2.not_ge (maximum _ valid)


abbrev Frame₂ (S : Type*) := Matrix (Fin 4) (Fin 2) S
def intFrame (a b : R₈ × R₈) : Frame₂ O₂ :=
  !![a.1.re,a.2.re; a.1.im,a.2.im; b.1.re,b.2.re; b.1.im,b.2.im]
def lineVolume (H : Matrix (Fin 4) (Fin 4) O₂) (X : Frame₂ O₂) : ℤ :=
  ((Xᵀ * H * X).det).norm

def pairIndices : Fin 6 → Fin 2 → Fin 4 := ![![0,1],![0,2],![0,3],![1,2],![1,3],![2,3]]
def minors₂ {S : Type*} [CommRing S] (X : Frame₂ S) (i : Fin 6) : S :=
  X (pairIndices i 0) 0 * X (pairIndices i 1) 1 - X (pairIndices i 0) 1 * X (pairIndices i 1) 0
def compound₂ {S : Type*} [CommRing S] (H : Matrix (Fin 4) (Fin 4) S) : Matrix (Fin 6) (Fin 6) S :=
  fun i j => (H.submatrix (pairIndices i) (pairIndices j)).det
def formValue {S : Type*} [CommRing S] {r : ℕ} (H : Matrix (Fin r) (Fin r) S) (p : Fin r → S) :=
  p ⬝ᵥ H *ᵥ p

theorem compound₂_gram {S : Type*} [CommRing S] (H : Matrix (Fin 4) (Fin 4) S) (X : Frame₂ S) :
    formValue (compound₂ H) (minors₂ X) = (Xᵀ*H*X).det := by
  simp [formValue,compound₂,minors₂,Matrix.det_fin_two,Matrix.mul_apply,Matrix.mulVec,
    dotProduct, Fin.sum_univ_succ,pairIndices]
  ring

theorem map_formValue {S T : Type*} [CommRing S] [CommRing T] {r : ℕ} (e : S →+* T)
    (H : Matrix (Fin r) (Fin r) S) (p : Fin r → S) :
    e (formValue H p) = formValue (H.map e) (e ∘ p) := by
  simp [formValue,Matrix.mulVec,dotProduct]

/-- The leaf inequality uses the integer norm of the evaluated positive integral form. -/
theorem integral_leaf_bound (H : Matrix (Fin 4) (Fin 4) O₂) (φ : Matrix (Fin 6) (Fin 6) O₂)
    (γ : E₂) (B : ℤ) (γpos : ∀ v, 0 < embedding₂ v γ)
    (pd : ∀ v, (atPlace (φ.map incO) v).PosDef)
    (psd : ∀ v, (embedding₂ v γ • atPlace ((compound₂ H).map incO) v -
      atPlace (φ.map incO) v).PosSemidef) (budget : γ.norm * B ≤ 1)
    (X : Frame₂ O₂) (pos : 0 < lineVolume H X) : B ≤ lineVolume H X := by
  let p := minors₂ X
  let e (v : Fin 2) := (embedding₂ v).toRingHom.comp incO
  let t := formValue (compound₂ H) p
  let u := formValue φ p
  have tvol : t.norm = lineVolume H X := by rw [lineVolume,← compound₂_gram]
  have prod (x : O₂) : ∏ v : Fin 2, e v x = (x.norm : ℝ) := by
    change (∏ v : Fin 2, embedding₂ v (incO x)) = _
    rw [norm₂_product,norm_incO]; norm_cast
  have tp : 0 < ∏ v : Fin 2, e v t := by rw [prod,tvol]; exact_mod_cast pos
  have atVal (v : Fin 2) (F : Matrix (Fin 6) (Fin 6) O₂) :
      e v (formValue F p) = quad (atPlace (F.map incO) v) (e v ∘ p) := by
    rw [map_formValue]; rfl
  have pp (v : Fin 2) : e v ∘ p ≠ 0 := by
    intro hz
    have zero : e v t = 0 := by change e v (formValue _ _) = 0; rw [atVal,hz]; simp [quad]
    exact tp.ne' (Finset.prod_eq_zero (mem_univ v) zero)
  have up (v : Fin 2) : 0 < e v u := by
    rw [show u = formValue φ p from rfl,atVal]
    simpa [quad] using (pd v).dotProduct_mulVec_pos (pp v)
  have one : 1 ≤ u.norm := by
    have h : 0 < (u.norm : ℝ) := (prod u) ▸ (Finset.prod_pos fun i _ => up i)
    exact_mod_cast (show (1:ℤ) ≤ u.norm by exact Int.add_one_le_iff.mpr (by exact_mod_cast h))
  have le (v : Fin 2) : e v u ≤ embedding₂ v γ * e v t := by
    rw [show u = formValue φ p from rfl,show t = formValue (compound₂ H) p from rfl,atVal,atVal]
    have h := (psd v).dotProduct_mulVec_nonneg (e v ∘ p)
    simpa [quad,Matrix.sub_mulVec,Matrix.smul_mulVec,dotProduct_sub,dotProduct_smul,
      sub_nonneg] using h
  have mul := Finset.prod_le_prod₀ (s := univ) (fun i _ => (up i).le) (fun i _ => le i)
  rw [Finset.prod_mul_distrib,prod,prod,norm₂_product,tvol] at mul
  have gp : 0 < (γ.norm : ℝ) := (norm₂_product γ) ▸ (Finset.prod_pos fun i _ => γpos i)
  have bud : (γ.norm : ℝ) * B ≤ 1 := by exact_mod_cast budget
  have lo : (1:ℝ) ≤ u.norm := by exact_mod_cast one
  exact_mod_cast (le_of_mul_le_mul_left (bud.trans (lo.trans mul)) gp)



def branchStep (digit : Fin 3) : Matrix (Fin 4) (Fin 4) O₂ :=
  ![!![1,0,0,0; 0,1,0,0; 0,0,1,1; 0,0,-1,1-thetaInt],
    !![0,0,1,1; 0,0,-1,1-thetaInt; 1,0,0,0; 0,1,0,0],
    !![1,0,0,0; 0,1,0,0; 1,0,1,1; 0,1,-1,1-thetaInt]] digit

def scaleBoth : Matrix (Fin 4) (Fin 4) O₂ :=
  !![1,1,0,0; -1,1-thetaInt,0,0; 0,0,1,1; 0,0,-1,1-thetaInt]

theorem frame_steps (a b : R₈ × R₈) :
    intFrame a (param₈.scale b) = branchStep 0 * intFrame a b ∧
    intFrame (param₈.scale b) a = branchStep 1 * intFrame a b ∧
    intFrame a (a+param₈.scale b) = branchStep 2 * intFrame a b ∧
    intFrame (param₈.scale a) (param₈.scale b) = scaleBoth * intFrame a b := by
  refine ⟨?_,?_,?_,?_⟩ <;> ext i j : 1 <;> fin_cases i <;> fin_cases j <;>
    simp [intFrame,branchStep,scaleBoth,RamifiedParameter.scale,show param₈.π = uniformizer from rfl,
      Matrix.mul_apply,Fin.sum_univ_succ,uniformizer] <;> ring

def pullGram (H A : Matrix (Fin 4) (Fin 4) O₂) := Aᵀ * H * A

theorem volume_pull (H A : Matrix (Fin 4) (Fin 4) O₂) (X : Frame₂ O₂) :
    lineVolume H (A*X) = lineVolume (pullGram H A) X := by
  simp only [pullGram,lineVolume,Matrix.transpose_mul,Matrix.mul_assoc]

def degreeBound (B : ℤ) (H : Matrix (Fin 4) (Fin 4) O₂) (a b : R₈ × R₈) :=
  0 < lineVolume H (intFrame a b) → B ≤ lineVolume H (intFrame a b)

theorem bound_steps (B : ℤ) (H : Matrix (Fin 4) (Fin 4) O₂) (a b : R₈ × R₈) :
    (degreeBound B H a (param₈.scale b) ↔ degreeBound B (pullGram H (branchStep 0)) a b) ∧
    (degreeBound B H (param₈.scale b) a ↔ degreeBound B (pullGram H (branchStep 1)) a b) ∧
    (degreeBound B H a (a+param₈.scale b) ↔ degreeBound B (pullGram H (branchStep 2)) a b) := by
  obtain ⟨h₀,h₁,h₂,_⟩ := frame_steps a b
  simp only [degreeBound,h₀,h₁,h₂,volume_pull,and_self]

theorem volume_scale_both (H : Matrix (Fin 4) (Fin 4) O₂)
    (similitude : pullGram H scaleBoth = (2-thetaInt) • H) (a b : R₈ × R₈) :
    lineVolume H (intFrame (param₈.scale a) (param₈.scale b)) = 4*lineVolume H (intFrame a b) := by
  rw [(frame_steps a b).2.2.2,volume_pull,similitude]
  simp only [lineVolume,Matrix.mul_smul,Matrix.smul_mul,Matrix.det_smul,Fintype.card_fin,
    map_mul,map_pow,show QuadraticAlgebra.norm (2-thetaInt) = 2 by decide +kernel]
  ring

/-- Common divisibility at the root strictly decreases the positive integer Gram norm. -/
theorem primitive_descent (H : Matrix (Fin 4) (Fin 4) O₂) (B : ℤ)
    (similitude : pullGram H scaleBoth = (2-thetaInt) • H)
    (prim : ∀ a b, param₈.primitive a ∨ param₈.primitive b → sameLine a b → degreeBound B H a b)
    (a b : R₈ × R₈) (hl : sameLine a b) : degreeBound B H a b := by
  intro hpos
  generalize h : (lineVolume H (intFrame a b)).natAbs = k
  induction k using Nat.strong_induction_on generalizing a b with
  | ind k ih =>
    by_cases hp : param₈.primitive a ∨ param₈.primitive b
    · exact prim a b hp hl hpos
    · have divide (x : R₈ × R₈) (hx : ¬param₈.primitive x) : ∃ c, x = param₈.scale c := by
        simp only [RamifiedParameter.primitive,not_or,not_not] at hx
        obtain ⟨u,hu⟩ := (param₈.divides _).mp hx.1
        obtain ⟨v,hv⟩ := (param₈.divides _).mp hx.2
        exact ⟨(u,v),Prod.ext hu hv⟩
      obtain ⟨a',ha⟩ := divide a (fun h => hp (Or.inl h))
      obtain ⟨b',hb⟩ := divide b (fun h => hp (Or.inr h))
      subst a; subst b
      have parallel : sameLine a' b' := by
        apply param₈.cancel; apply param₈.cancel
        change param₈.π*(param₈.π*(a'.1*b'.2)) = param₈.π*(param₈.π*(a'.2*b'.1))
        change (param₈.π*a'.1)*(param₈.π*b'.2) = (param₈.π*a'.2)*(param₈.π*b'.1) at hl
        linear_combination hl
      rw [volume_scale_both H similitude] at hpos h ⊢
      have pos : 0 < lineVolume H (intFrame a' b') := by omega
      have lt : (lineVolume H (intFrame a' b')).natAbs < k := by omega
      have small := ih _ lt a' b' parallel pos rfl
      omega

/-- Gram pullback transfers every integral two-column frame through an integral inverse. -/
theorem transport_leaf (raw reduced U Ui : Matrix (Fin 4) (Fin 4) O₂)
    (inverse : U*Ui=1) (metric : pullGram raw U = reduced) (B : ℤ)
    (bound : ∀ X, 0 < lineVolume reduced X → B ≤ lineVolume reduced X) (X : Frame₂ O₂) :
    0 < lineVolume raw X → B ≤ lineVolume raw X := by
  have idX : U*(Ui*X) = X := by rw [← Matrix.mul_assoc,inverse,Matrix.one_mul]
  simpa only [← metric,← volume_pull,idX] using bound (Ui*X)

def ntruGram (h : R₈) (q : ℤ) : Matrix (Fin 4) (Fin 4) O₂ :=
  pullGram !![2,thetaInt,0,0; thetaInt,2,0,0; 0,0,2,thetaInt; 0,0,thetaInt,2]
    !![1,0,0,0; 0,1,0,0; h.re,-h.im,q,0; h.im,h.re+thetaInt*h.im,0,q]

end DeGalaxify
