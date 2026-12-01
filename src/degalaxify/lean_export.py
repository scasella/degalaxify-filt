"""Ramified-prime modifications and rational witnesses for the Lean checker."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from .arakelov_plucker import (
    _sparse_plucker_metadata, build_plucker_form_sparse, synthesize_field_plucker_cert,
)
from .lattice import (
    FreeONLattice, from_cyclotomic_module, m_tr_matrix, r_mul_poly, r_mul_zeta,
    z_basis_from_cyclotomic_module,
)
from .nist_rank_two import fast_exact_pd_ring, fast_exact_psd_ring, fast_exact_tp_elem
from .ring import (
    RingElem, _bareiss_det_int, _exact_solve_int, ring_mat_add, ring_mat_is_integral,
    ring_mat_is_symmetric, ring_mat_scale, ring_mat_sub,
)
from .weyl import WeylModule

RVector = list[list[int]]
RBasis = list[RVector]
FieldMatrix = list[list[RingElem]]


def _lincomb(a: RVector, b: RVector, q: list[int]) -> RVector:
    """Return a + qb in the power basis."""
    return [[x + y for x, y in zip(u, r_mul_poly(q, v))] for u, v in zip(a, b)]


def _sqnorm(a: RVector) -> int:
    return sum(x*x for p in a for x in p)


def _reduce_pair(basis: RBasis, coords: RBasis) -> tuple[RBasis, RBasis]:
    """Exact size reduction by swaps and elementary shears in GL₂(R)."""
    a, b = basis
    ca, cb = coords
    n = len(a[0])
    while True:
        if _sqnorm(a) > _sqnorm(b):
            a, b, ca, cb = b, a, cb, ca
        orbit = z_basis_from_cyclotomic_module(n, [a])
        columns = list(zip(*orbit))
        target = [x for p in b for x in p]
        gram = [[sum(x*y for x, y in zip(u, v)) for v in columns] for u in columns]
        rhs = [sum(x*y for x, y in zip(u, target)) for u in columns]
        nums, den = _exact_solve_int(gram, rhs)
        shift = [-round(Fraction(x, den)) for x in nums]
        candidate = _lincomb(b, a, shift)
        if _sqnorm(candidate) >= _sqnorm(b):
            return [a, b], [ca, cb]
        b, cb = candidate, _lincomb(cb, ca, shift)


@dataclass
class RamifiedModification:
    line: tuple[int, int]
    coordinates: RBasis
    basis: RBasis
    lattice: FreeONLattice


def ramified_modifications(n: int, basis: RBasis) -> list[RamifiedModification]:
    """Lift the three lines, reduce in R-coordinates, and check the integer indices."""
    if n < 2 or n & (n-1) or len(basis) != 2 or not basis[0] or len(basis[0]) != len(basis[1]):
        raise ValueError('expected two independent R-vectors of the same ambient dimension')
    if any(len(p) != n or any(type(x) is not int for x in p) for b in basis for p in b):
        raise ValueError('expected degree-n power-basis integer polynomials')
    one, zero = [1] + [0]*(n-1), [0]*n
    pi = [1, -1] + [0]*(n-2)
    e0, e1 = [one, zero], [zero, one]
    results = []
    for line, complement in [((1, 0), 1), ((0, 1), 0), ((1, 1), 1)]:
        first = [one if bit else zero for bit in line]
        second = [r_mul_poly(pi, p) for p in (e0, e1)[complement]]
        def lift(c: RVector) -> RVector:
            return _lincomb([r_mul_poly(c[0], p) for p in basis[0]], basis[1], c[1])
        reduced, coords = _reduce_pair([lift(first), lift(second)], [first, second])
        # Every coefficient vector reduces to f(1) mod 2. Inclusion and index 2
        # identify the preimage even after any number of GL₂(R) basis changes.
        residues = [tuple(sum(p) % 2 for p in c) for c in coords]
        z = z_basis_from_cyclotomic_module(n, coords)
        if any(v not in ((0, 0), line) for v in residues) or abs(_bareiss_det_int(z)) != 2:
            raise ArithmeticError('incorrect ramified-prime preimage')
        # ζ permutes each block of n columns, sending the last to minus the first.
        cols = list(zip(*z))
        for col, vec in enumerate(cols):
            shifted = tuple(r_mul_zeta(vec[:n]) + r_mul_zeta(vec[n:]))
            block, power = divmod(col, n)
            nxt = cols[block*n + (power+1) % n]
            if shifted != (tuple(-v for v in nxt) if power == n-1 else nxt):
                raise ArithmeticError('zeta action failed the signed permutation check')
        if reduced != [lift(c) for c in coords]:
            raise ArithmeticError('R-linear change of basis failed reconstruction')
        results.append(RamifiedModification(line, coords, reduced, from_cyclotomic_module(n, reduced)))
    return results


@dataclass
class ExactWitness:
    wm: WeylModule
    phi: FieldMatrix
    qform: FieldMatrix
    gamma: RingElem
    r_parent: Fraction

    @property
    def norm_bound(self) -> Fraction:
        return self.gamma.norm() ** self.wm.delta * self.r_parent ** (self.wm.m * self.wm.g)

    def residual(self) -> FieldMatrix:
        return ring_mat_sub(ring_mat_add(ring_mat_scale(self.gamma, self.wm.metric), self.qform), self.phi)


def _witness(wm: WeylModule, r_parent: Fraction, *, ramified: bool, block_candidates: bool = False) -> ExactWitness:
    # The caller supplies the node coordinates. The synthesizer pulls its Weyl
    # reduction back to that basis before returning the exact forms.
    proposed = synthesize_field_plucker_cert(wm, precondition_u=not ramified, fast_mode=ramified,
                                            block_candidates=block_candidates)
    ok, polys, _ = _sparse_plucker_metadata(wm.delta, wm.g, wm.m)
    if not ok:
        raise ArithmeticError('invalid Plücker basis')
    candidates = []
    if proposed.verified and proposed.gamma_exact is not None and proposed.phi_g is not None:
        qform = build_plucker_form_sparse(wm.ring, polys, proposed.betas_exact, wm.rank)
        candidates.append(ExactWitness(wm, proposed.phi_g, qform, proposed.gamma_exact, r_parent))
    # Include the primitive integral multiple of T. A zero residual can certify
    # equality at a semistability boundary that a positive rounding margin misses.
    den = math.lcm(*(v.den for row in wm.metric for v in row))
    gamma = wm.ring.from_int(den)
    phi = ring_mat_scale(gamma, wm.metric)
    prime = wm.ring.prime_generator()
    while True:
        divided = [[v / prime for v in row] for row in phi]
        if not ring_mat_is_integral(divided):
            break
        gamma, phi = gamma / prime, divided
    zeros = [[wm.ring.zero() for _ in row] for row in phi]
    candidates.append(ExactWitness(wm, phi, zeros, gamma, r_parent))
    witness = min(candidates, key=lambda w: w.gamma.norm())
    if not (ring_mat_is_symmetric(witness.phi) and ring_mat_is_integral(witness.phi)
            and fast_exact_pd_ring(witness.phi) and fast_exact_tp_elem(witness.gamma)
            and fast_exact_psd_ring(witness.residual())):
        raise ArithmeticError('invalid field certificate')
    return witness


def certify_ramified(n: int, basis: RBasis, m: int) -> list[tuple[RamifiedModification, ExactWitness]]:
    if m < 1:
        raise ValueError('m must be positive')
    parent = from_cyclotomic_module(n, basis)
    return [(mod, _witness(WeylModule(mod.lattice, 2, m), parent.r_value(), ramified=True))
            for mod in ramified_modifications(n, basis)]


def integer_congruence(z: list[list[int]], *, strict: bool) -> list[list[int]]:
    """Produce lower-triangular integer rows by exact Gram–Schmidt, including zero pivots."""
    d = len(z)
    if any(len(row) != d for row in z) or any(z[i][j] != z[j][i] for i,j in combinations(range(d), 2)):
        raise ValueError('expected a square symmetric integer matrix')
    identity = [[int(i == j) for j in range(d)] for i in range(d)]
    def dominates(i):
        rad = sum(abs(z[i][j]) for j in range(d) if j != i)
        return rad < z[i][i] if strict else rad <= z[i][i]
    if all(dominates(i) for i in range(d)):
        return identity
    rows, duals, pivots = [], [], []
    for i in range(d):
        v = list(map(Fraction, identity[i]))
        for w, dual, pivot in zip(rows, duals, pivots):
            cross = dual[i]
            if pivot == 0 and cross:
                raise ValueError('nonzero pairing with a null vector')
            if cross:
                c = Fraction(cross, pivot)
                v = [a - c*b for a,b in zip(v,w)]
        scale = math.lcm(*(x.denominator for x in v))
        w = [int(scale*x) for x in v]
        dual = [sum(a*b for a,b in zip(w,col)) for col in zip(*z)]
        pivot = sum(a*b for a,b in zip(w,dual))
        if pivot < 0 or (strict and pivot == 0):
            raise ValueError('matrix failed the requested positivity check')
        rows.append(w)
        duals.append(dual)
        pivots.append(pivot)
    return rows


def _rat(x: Fraction | int) -> str:
    f = Fraction(x)
    return str(f.numerator) if f.denominator == 1 else f'({f.numerator} / {f.denominator})'


def _field(x: RingElem) -> str:
    if x.N != 2:
        raise ValueError('the Lean quadratic-field exporter requires N = 2')
    a, b = x.coeffs()
    return f'⟨{_rat(a)}, {_rat(b)}⟩'


def _matrix(values, fmt) -> str:
    return '![' + ',\n    '.join('![' + ', '.join(map(fmt,row)) + ']' for row in values) + ']'


def _emit_trace(label: str, term: str, f: FieldMatrix, strict: bool) -> str:
    z, den = m_tr_matrix(f)
    d = len(z)
    m = integer_congruence(z, strict=strict)
    prop, theorem = ('PosDef','fast_exact_pd_sound') if strict else ('PosSemidef','fast_exact_psd_sound')
    return f'''def {label}Z : Matrix (Fin {d}) (Fin {d}) ℤ :=
  {_matrix(z,str)}

def {label}M : Matrix (Fin {d}) (Fin {d}) ℤ :=
  {_matrix(m,str)}

theorem {label}_trace : (realRat (rationalTrace {term})).{prop} := by
  apply {theorem} (D := {den}) (Z := {label}Z) (M := {label}M)
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
'''


def _emit_instance(name: str, w: ExactWitness, parent: FreeONLattice, basis_map: FieldMatrix) -> str:
    wm = w.wm
    if w.norm_bound > 1:
        raise ValueError(f'{name} exceeds the parent semistability bound')
    terms = [f'namespace {name}\n']
    for label, matrix in [('parentH',parent.metric),('basisMap',basis_map),('H',wm.lattice.metric),
                          ('T',wm.metric),('phi',w.phi),('Q',w.qform)]:
        terms.append(f'def {label} : EMatrix {len(matrix)} :=\n  {_matrix(matrix,_field)}\n')
    terms.append(f'def gamma : E₂ := {_field(w.gamma)}\n')
    terms.append(f"""theorem modification_gram : basisMapᵀ * parentH * basisMap = H := by decide +kernel

theorem parent_norm : parentH.det.norm = {_rat(w.r_parent)} := by
  simp only [Matrix.det_succ_row_zero, Fin.sum_univ_succ]
  decide +kernel
""")
    if name != 'hexagonal_A2':
        bits = name.rsplit('_', 1)[1]
        residue = ('(residue₂ (basisMap 0 j), residue₂ (basisMap 1 j))' if wm.delta == 2 else
                   '(residue₂ (basisMap 0 j) + residue₂ (basisMap 1 j), residue₂ (basisMap 2 j) + residue₂ (basisMap 3 j))')
        terms.append(f"""theorem integral_basis : ∀ i j, (basisMap i j).re.den = 1 ∧ (basisMap i j).im.den = 1 := by decide +kernel

theorem basis_norm : basisMap.det.norm = 2 := by
  simp only [Matrix.det_succ_row_zero, Fin.sum_univ_succ]
  decide +kernel

def residueColumn (j : Fin {wm.delta}) : ResiduePair := {residue}

theorem residue_image : (∀ j, residueColumn j = 0 ∨ residueColumn j = ({bits[0]}, {bits[1]})) ∧
    ∃ j, residueColumn j = ({bits[0]}, {bits[1]}) := by decide +kernel
""")
        if wm.delta == 4:
            terms.append("""theorem zeta_linear : basisMap * zeta₄ = zeta₄ * basisMap := by decide +kernel

theorem zeta_isometry : zeta₄ᵀ * H * zeta₄ = H := by decide +kernel
""")
    terms.append(_emit_trace('phi', 'phi', w.phi, True))
    terms.append(_emit_trace('residual', '(fieldResidual T Q phi gamma)', w.residual(), False))
    terms.extend([f'''noncomputable def certificate : FieldPluckerCert 2 {wm.rank} :=
  fromQuadratic T Q phi gamma (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) phi_trace residual_trace

theorem domination (v : Fin 2) :
    (embedding₂ v gamma • atPlace T v + atPlace Q v - atPlace phi v).PosSemidef :=
  certificate.dominates v

theorem integral_form : ∀ i j, (phi i j).re.den = 1 ∧ (phi i j).im.den = 1 := by decide +kernel

theorem norm_bound : gamma.norm ^ {wm.delta} * ({_rat(w.r_parent)} : ℚ) ^ {wm.m*wm.g} ≤ 1 := by decide +kernel

theorem parent_bound : gamma.norm ^ {wm.delta} * parentH.det.norm ^ {wm.m*wm.g} ≤ 1 := by
  rw [parent_norm]
  exact norm_bound
'''])
    # The flag vector is polynomial, so this check quantifies over all real frames.
    coords = []
    for tableau in wm.template.tableaux:
        minors = []
        for subset in tableau:
            if wm.g == 1:
                minors.append(f'x {subset[0]} 0')
            elif wm.g == 2:
                a,b = subset
                minors.append(f'(x {a} 0 * x {b} 1 - x {b} 0 * x {a} 1)')
            else:
                raise ValueError('unsupported flag shape')
        coords.append(' * '.join(minors))
    ring_step = '' if all(x.is_zero() for row in w.qform for x in row) else '\n  ring'
    terms.append(f'''noncomputable def flag (x : Matrix (Fin {wm.delta}) (Fin {wm.g}) ℝ) : Fin {wm.rank} → ℝ :=
  ![{', '.join(coords)}]

theorem plucker_vanishes (v : Fin 2) (x : Matrix (Fin {wm.delta}) (Fin {wm.g}) ℝ) :
    quad (atPlace Q v) (flag x) = 0 := by
  rw [quad_sum]
  simp only [atPlace, Matrix.map_apply, embedding₂_apply]
  norm_num [Fin.sum_univ_succ, Q, flag]{ring_step}
''')
    def at_real(v):
        a, b = v.coeffs()
        return f'(({_rat(a)} : ℚ) : ℝ) + (({_rat(b)} : ℚ) : ℝ) * root₂ v'
    for label, values in [('T', wm.metric), ('H', wm.lattice.metric)]:
        terms.append(f"""noncomputable def {label}Real (v : Fin 2) : Matrix (Fin {len(values)}) (Fin {len(values)}) ℝ :=
  {_matrix(values,at_real)}

theorem {label}_entries (v : Fin 2) : atPlace {label} v = {label}Real v := by
  ext i j
  rw [atPlace, Matrix.map_apply, embedding₂_apply]
  fin_cases i <;> fin_cases j <;> rfl
""")
    det_g = "Matrix.det_fin_one" if wm.g == 1 else "Matrix.det_fin_two"
    metric_finish = {
        1: ' <;> norm_num <;> ring',
        2: '',
        3: ' <;> norm_num [show Real.sqrt 2 ^ 3 = 2 * Real.sqrt 2 by rw [pow_succ, Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)]] <;> ring',
    }[wm.m]
    terms.append(f"""theorem flag_metric (v : Fin 2) (x : Matrix (Fin {wm.delta}) (Fin {wm.g}) ℝ) :
    quad (atPlace T v) (flag x) = (xᵀ * atPlace H v * x).det ^ {wm.m} := by
  rw [T_entries, H_entries, quad_sum, {det_g}]
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  fin_cases v <;> norm_num [Fin.sum_univ_succ, TReal, HReal, flag, root₂] <;> ring_nf{metric_finish}
""")
    if name == 'hexagonal_A2':
        terms.append(f'theorem gap_ratio : gamma.norm ^ 2 * (9 : ℚ)^2 = {_rat(w.norm_bound)} := by decide +kernel\n')
        terms.append('''theorem gap_lt : Real.log ((gamma.norm ^ 2 * 9^2 : ℚ) : ℝ) / 16 < -(719/10000 : ℝ) := by
  let x : ℚ := 73229/2000000
  let b : ℚ := gamma.norm^2 * 9^2
  have hb : 0 < b := by decide +kernel
  have ht : b * (1+x)^32 < 1 := by decide +kernel
  have hh : (b:ℝ) * (1+(x:ℝ))^32 < 1 := by exact_mod_cast ht
  have hx : 0 ≤ (x:ℝ) := by norm_num [x]
  have hp : 0 < (b:ℝ) := by exact_mod_cast hb
  have h1 : 0 < 1+(x:ℝ) := by linarith
  have h2 := Real.log_lt_log (mul_pos hp (pow_pos h1 32)) hh
  rw [Real.log_mul hp.ne' (pow_pos h1 32).ne', Real.log_pow, Real.log_one] at h2
  have low := Real.le_log_one_add_of_nonneg hx
  have hs : (16:ℝ)*(719/10000) < 32*(2*(x:ℝ)/((x:ℝ)+2)) := by norm_num [x]
  change Real.log (b:ℝ) / 16 < _
  norm_num only [Nat.cast_ofNat] at h2
  linarith
''')
    terms.append(f'end {name}\n')
    return '\n'.join(terms)


def reference_witnesses():
    from .crypto_instances import r_coords_to_on_vec
    from .rank_two import generate_rank_two_instance
    from .ring import RealCyclotomicRing
    ring = RealCyclotomicRing.get(2)
    a2 = FreeONLattice(ring, [[ring.from_int(2),ring.one()], [ring.one(),ring.from_int(2)]])
    identity = [[ring.from_int(int(i == j)) for j in range(2)] for i in range(2)]
    yield 'hexagonal_A2', _witness(WeylModule(a2,1,2),a2.r_value(),ramified=False), a2, identity
    # Phase 3's generic family seed 1 maps to generator seed 500+37*2+1.
    ring, h, _ = generate_rank_two_instance(2,r=64,E_kappa=Fraction(4),regime='semistable',seed=575)
    generic = FreeONLattice(ring,h)
    for g, subspace, basis_map, u in generic.p_modifications():
        line = ''.join(map(str,subspace[0]))
        yield 'generic_semistable_'+line, _witness(WeylModule(u,g,3),generic.r_value(),ramified=False), generic, basis_map
    one, zero = [1,0,0,0], [0]*4
    for label, basis in [('R_oplus_R',[[one,zero],[zero,one]]),
                         ('NTRU_h16_q257',[[one,[16,0,0,0]],[zero,[257,0,0,0]]])]:
        parent = from_cyclotomic_module(4,basis)
        for mod, w in certify_ramified(4,basis,1):
            cols = [r_coords_to_on_vec(4, vec) for c in mod.coordinates
                    for vec in (c, [r_mul_zeta(p) for p in c])]
            yield label+'_'+''.join(map(str,mod.line)), w, parent, list(map(list, zip(*cols)))


def _seed910_tree_source() -> str:
    from .crypto_instances import generate_ntru_random, r_coords_to_on_vec
    from .padic_tree import certify_tree
    from .ring import ring_mat_inv, ring_mat_mul
    inst = generate_ntru_random(4,257,910)
    parent = inst.lattice
    leaves = certify_tree(4,inst.basis_R)
    if any(not node.cleared for node in leaves):
        raise ArithmeticError("seed 910 has an unresolved branch")
    bound = math.isqrt(256*parent.r_value().numerator // parent.r_value().denominator)
    if bound**2 != 256 * parent.r_value():
        raise ArithmeticError("unexpected parent determinant")

    def integral(x):
        if x.den != 1:
            raise ArithmeticError("nonintegral leaf coefficient")
        return f'⟨{x.nums[0]},{x.nums[1]}⟩'

    def idef(label,mat):
        n = len(mat)
        return f'def {label} : Matrix (Fin {n}) (Fin {n}) O₂ :=\n  {_matrix(mat,integral)}\n'

    h = inst.basis_R[0][1]
    poly = ' + '.join(f'({c} : R₈)*z^{j}' for j,c in enumerate(h))
    out = [f"""namespace Seed910
def h : R₈ :=
  let z : R₈ := ⟨0,1⟩
  {poly}

def H := ntruGram h 257
def threshold : ℤ := {bound}
theorem parent_determinant : H.det.norm = threshold^2 := by
  simp only [Matrix.det_succ_row_zero,Fin.sum_univ_succ]
  decide +kernel

theorem similitude : pullGram H scaleBoth = (2-thetaInt) • H := by decide +kernel
"""]
    paths = {}
    for node in leaves:
        w = node.witness
        if any(not x.is_zero() for row in w.qform for x in row):
            raise ArithmeticError("the seed 910 export expects the verified zero Plücker multiplier")
        path = node.path
        name = 'Leaf'+''.join(map(str,path))
        paths[path] = name
        cols = [r_coords_to_on_vec(4,vec) for c in node.raw_coordinates
                for vec in (c,[r_mul_zeta(p) for p in c])]
        raw_map = list(map(list,zip(*cols)))
        raw = parent.change_basis(raw_map)
        u = ring_mat_mul(ring_mat_inv(raw_map),node.basis_map)
        ui = ring_mat_inv(u)
        scaled = ring_mat_scale(2,w.wm.lattice.metric)
        g = w.gamma / 4
        branch_h = 'H'
        for i,digit in enumerate(path):
            step = digit if i == 0 or digit == 0 else 2
            branch_h = f'(pullGram {branch_h} (branchStep {step}))'
        out.extend([f'namespace {name}\n', idef('rawH',ring_mat_scale(2,raw.metric)),
                    idef('reducedH',scaled),idef('U',u),idef('Ui',ui),idef('phiInt',w.phi),
                    f'def gamma : E₂ := {_field(g)}\n',
                    'def T := (compound₂ reducedH).map incO\ndef phi := phiInt.map incO\n',
                    f'theorem path_metric : {branch_h} = rawH := by decide +kernel\n',
                    'theorem inverse : U*Ui = 1 := by decide +kernel\n',
                    'theorem unit_norm : |U.det.norm| = 1 := by\n  simp only [Matrix.det_succ_row_zero,Fin.sum_univ_succ]\n  decide +kernel\n',
                    'theorem preconditioned : pullGram rawH U = reducedH := by decide +kernel\n',
                    _emit_trace('phi','phi',w.phi,True),
                    _emit_trace('residual','(fieldResidual T 0 phi gamma)',w.residual(),False),
                    """noncomputable def certificate : FieldPluckerCert 2 6 :=
  fromQuadratic T 0 phi gamma (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) phi_trace residual_trace

theorem norm_bound : gamma.norm * threshold ≤ 1 := by decide +kernel

theorem bound (a b : R₈ × R₈) : degreeBound threshold rawH a b := by
  apply transport_leaf rawH reducedH U Ui inverse preconditioned threshold _ (intFrame a b)
  apply integral_leaf_bound reducedH phiInt gamma threshold certificate.gamma_pos certificate.phi_pos
  · intro v
    simpa [certificate,fromQuadratic,atPlace,T,phi] using certificate.dominates v
  · exact norm_bound
""", f'end {name}\n'])
    out.append('''theorem every_line (a b : R₈ × R₈) (parallel : sameLine a b) : degreeBound threshold H a b := by
  apply primitive_descent H threshold similitude _ a b parallel
  intro x y hp hl
  apply padic_tree_soundness param₈ (P := degreeBound threshold H) _ _ _ x y hp hl''')
    def proof(path,depth):
        indent = '  '*depth
        if path in paths:
            lines = [indent+'· apply RamifiedParameter.PAdicCertTree.leaf',indent+'  intro u v']
            for i,digit in enumerate(path):
                step = digit if i == 0 or digit == 0 else 2
                proj = ['.1','.2.1','.2.2'][step]
                lines.append(indent+f'  rw [(bound_steps _ _ _ _){proj}]')
            lines.append(indent+f'  rw [{paths[path]}.path_metric]')
            lines.append(indent+f'  exact {paths[path]}.bound u v')
            return '\n'.join(lines)
        if not any(p[:len(path)] == path for p in paths):
            raise ArithmeticError(f"missing branch {path}")
        return '\n'.join([indent+'· apply RamifiedParameter.PAdicCertTree.fork',
                          proof((*path,0),depth+1),proof((*path,1),depth+1)])
    out.extend(proof((i,),1) for i in range(3))
    out.append('''end Seed910

/-- Every integral two-column frame on a cyclotomic line meets the parent slope.
The metric is twice the trace-normalized Gram, so both sides scale by the same factor. -/
theorem NTRU_seed910_semistable (a b : R₈ × R₈) (parallel : sameLine a b)
    (positive : 0 < lineVolume Seed910.H (intFrame a b)) :
    Seed910.H.det.norm ≤ lineVolume Seed910.H (intFrame a b)^2 := by
  have lower := Seed910.every_line a b parallel positive
  rw [Seed910.parent_determinant]
  exact pow_le_pow_left₀ (by decide +kernel : 0 ≤ Seed910.threshold) lower 2
''')
    return '\n'.join(out)


def export_instances(output) -> None:
    from pathlib import Path
    from .hitchin_arakelov import canonical_3form_representatives
    common = '''/-! Generated by `python -m degalaxify.lean_export`. Coordinates are exact in ℚ(√2). -/
@[expose] public section
open Matrix Finset
namespace DeGalaxify.Instances
-- Check each large integer witness before elaborating the next one.
set_option Elab.async false
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192
'''
    reference_defs = '''-- Reference witnesses for A₂, the generic lattice, R ⊕ R, and the structured NTRU lattice.
/-- At the prime above two, √2 goes to zero. Applied to integral coefficients. -/
def residue₂ (a : E₂) : ZMod 2 := a.re.num

theorem residue₂_incO (x : O₂) : residue₂ (incO x) = res₈ ⟨x,0⟩ := by
  simp [residue₂,incO,res₈]

/-- Multiplication by ζ in two copies of the basis (1, ζ), where ζ² = √2 ζ - 1. -/
def zeta₄ : EMatrix 4 :=
  !![0,-1,0,0; 1,⟨0,1⟩,0,0; 0,0,0,-1; 0,0,1,⟨0,1⟩]
'''
    instances = [_emit_instance(*instance) for instance in reference_witnesses()]
    for family, delta, power in [('generic_semistable',2,3), ('R_oplus_R',4,2), ('NTRU_h16_q257',4,2)]:
        clauses = []
        for bits in ('10','01','11'):
            label = family+'_'+bits
            clauses.append(f'((S : Set _) = residueLine ({bits[0]},{bits[1]}) ∧ '
                           f'{label}.gamma.norm^{delta} * {label}.parentH.det.norm^{power} ≤ 1)')
        conditions = ' ∨\n    '.join(clauses)
        instances.append(f"""theorem {family}_covers (S : AddSubgroup ResiduePair) (hn : S ≠ ⊥) (hp : S ≠ ⊤) :
    {conditions} := by
  rcases three_residue_lines S hn hp with h|h|h
  · exact Or.inl ⟨h, {family}_10.parent_bound⟩
  · exact Or.inr (Or.inl ⟨h, {family}_01.parent_bound⟩)
  · exact Or.inr (Or.inr ⟨h, {family}_11.parent_bound⟩)
""")
    examples = canonical_3form_representatives()
    instances.append("namespace StableExamples\n")
    for label, discr in [('hitchin_pos_w0', 1), ('hitchin_neg_wC', -4)]:
        vector = ', '.join(map(str, examples[label]))
        instances.append(f"""def {label} : Fin 20 → ℤ := ![{vector}]

theorem {label}_discriminant : hitchinLambda {label} = {discr} := by decide +kernel

theorem {label}_slope (A : Square 6) (hn : A.det ≠ 0) :
    exteriorDegree (wedge₃ A *ᵥ (fun i => ({label} i : ℝ))) ≤ volumeDegree A/2 - Real.log 2/2 :=
  stable_slope A {label} hn (by rw [{label}_discriminant]; decide +kernel)
""")
    instances.append("end StableExamples\n")
    reference = reference_defs + '\n' + '\n'.join(instances)
    tree = _seed910_tree_source()
    end = '\nend DeGalaxify.Instances\n'
    reference_imports = 'public import DeGalaxify.CyclotomicTree\npublic import DeGalaxify.ExteriorOrbits\n'
    output = Path(output)
    project_module = Path(__file__).resolve().parents[2] / 'lean/DeGalaxify/VerifiedInstances.lean'
    if output.resolve() == project_module:
        # Separate kernel elaboration processes release the reference witnesses
        # before checking the eight new leaves. All declarations remain re-exported.
        output.with_name('ReferenceInstances.lean').write_text(
            'module\n' + reference_imports + '\n' + common + '\n' + reference + end)
        output.write_text('module\npublic import DeGalaxify.ReferenceInstances\n\n' +
                          common + '\n' + tree + end)
    else:
        output.write_text('module\n' + reference_imports + '\n' + common +
                          '\n' + reference + '\n' + tree + end)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path,
                        default=Path(__file__).resolve().parents[2]/'lean/DeGalaxify/VerifiedInstances.lean')
    export_instances(parser.parse_args().output)
