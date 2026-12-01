"""Exact rank-one minima and ramified projective-line certificates for cyclotomic modules."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math

import numpy as np

from .arakelov_hunt import fincke_pohst_exact_q
from .arakelov_plucker import precondition_module_full_unit
from .crypto_instances import r_coords_to_on_vec
from .lattice import (
    from_cyclotomic_module, r_mul_poly, r_mul_zeta, saturate_z_submodule,
    z_basis_from_cyclotomic_module,
)
from .lean_export import ExactWitness, FieldMatrix, RBasis, _lincomb, _reduce_pair, _witness
from .lll_bkz import bkz_reduce_gram, lll_reduce_gram
from .ring import _bareiss_det_int, ring_mat_det, ring_mat_is_integral, ring_mat_mul
from .weyl import WeylModule


@dataclass
class LineMinimum:
    gram_det: int
    saturated_basis: list[list[int]]
    generator: tuple[int, ...]
    parent_gram_det: int
    radius_squared: int
    vectors: int

    @property
    def margin_ratio(self) -> Fraction:
        """The degree gap is log(margin_ratio)/(4N), N = n/2."""
        return Fraction(self.gram_det ** 2, self.parent_gram_det)


def exact_line_minimum(n: int, basis: RBasis) -> LineMinimum:
    """Exhaust all saturated R-lines competitive with an attained determinant.

    Every such line has an integral vector of squared length at most
    floor((gamma_n^n * det_Z(line))^(1/n)). Saturation in the parent coordinates
    recovers the whole intersection with the rational cyclotomic line.
    """
    hermite_power = {4: 4, 8: 256}
    if n not in hermite_power or len(basis) != 2:
        raise ValueError("expected rank two and cyclotomic degree four or eight")
    z = np.array(z_basis_from_cyclotomic_module(n, basis), dtype=object)
    gram = z.T @ z
    transform, reduced = lll_reduce_gram(gram.tolist())
    transform = np.array(transform, dtype=object)
    if abs(_bareiss_det_int(transform.tolist())) != 1 or (transform.T @ gram @ transform).tolist() != reduced:
        raise ArithmeticError("incorrect integral LLL coordinate change")
    seen = set()
    best = None

    def inspect(vector):
        nonlocal best
        u = tuple(map(int, vector))
        if u in seen:
            return
        coords = [list(u[:n]), list(u[n:])]
        orbit = z_basis_from_cyclotomic_module(n, [coords])
        for col in zip(*orbit):
            seen.add(col)
            seen.add(tuple(-x for x in col))
        saturated = saturate_z_submodule(orbit)
        b = np.array(saturated, dtype=object)
        det = _bareiss_det_int((b.T @ gram @ b).tolist())
        if best is None or det < best[0]:
            best = (det, saturated, u)

    for col in transform.T:
        inspect(col)
    # Integer lengths allow us to use the floor, including exact equality.
    rad = hermite_power[n] * best[0]
    for _ in range(n.bit_length() - 1):
        rad = math.isqrt(rad)
    reduced_gram = [list(map(Fraction, row)) for row in reduced]
    vectors = fincke_pohst_exact_q(reduced_gram, Fraction(rad), max_vectors=250_000)
    if len(vectors) == 250_000:
        raise ArithmeticError("incomplete Fincke–Pohst ball")
    for _, v in vectors:
        inspect(transform @ v)
    return LineMinimum(*best, _bareiss_det_int(gram.tolist()), rad, len(vectors))

@dataclass
class NodeCertificate:
    path: tuple[int, ...]
    raw_coordinates: RBasis
    reduced_coordinates: RBasis
    preconditioner: FieldMatrix
    basis_map: FieldMatrix
    witness: ExactWitness

    @property
    def cleared(self):
        return self.witness.norm_bound <= 1


def root_lines(n: int) -> list[RBasis]:
    if n < 2 or n & (n - 1):
        raise ValueError("cyclotomic degree must be a power of two")
    one, zero = [1] + [0] * (n - 1), [0] * n
    pi = [1, -1] + [0] * (n - 2)
    return [[[one, zero], [zero, pi]], [[zero, one], [pi, zero]], [[one, one], [zero, pi]]]


def children(coords: RBasis) -> list[RBasis]:
    """The two forward neighbours in the fixed *parent* coordinates."""
    a, b = coords
    n = len(a[0])
    pi = [1, -1] + [0] * (n - 2)
    scaled = [r_mul_poly(pi, p) for p in b]
    diagonal = [[x + y for x, y in zip(p, q)] for p, q in zip(a, b)]
    return [[a, scaled], [diagonal, scaled]]


def _short_module_basis(lattice):
    """Select four BKZ columns forming an O_N basis, with an exact determinant check."""
    rank, ring = lattice.rank, lattice.ring
    gram, denominator = lattice.z_gram()
    transform, _ = bkz_reduce_gram(gram, denominator, block_size=8, max_tours=2)
    columns = [
        [ring.from_coeffs(col[i*ring.N:(i+1)*ring.N]) for i in range(rank)]
        for col in zip(*transform)
    ]
    columns.extend([[ring.from_int(int(i == j)) for j in range(rank)] for i in range(rank)])
    embedded = np.array([[x.embed() for x in col] for col in columns]).transpose(0, 2, 1)
    choices = np.array(list(combinations(range(len(columns)), rank)))
    matrices = embedded[choices].transpose(0, 2, 3, 1)
    units = np.isclose(np.abs(np.linalg.det(matrices).prod(axis=1)), 1, atol=1e-8)
    bases = matrices[units]
    metrics = bases.swapaxes(-1, -2) @ lattice.embed_metric() @ bases
    values = np.linalg.eigvalsh(metrics)
    # The two smallest eigenvalues give the least eigenvalue of the exterior square.
    scores = np.log(np.maximum(values[:, :, :2], 1e-300)).sum(axis=(1, 2))
    for index in np.argsort(scores)[::-1]:
        basis = list(map(list, zip(*(columns[i] for i in choices[units][index]))))
        if abs(ring_mat_det(basis).norm()) == 1:
            return basis
    raise ArithmeticError("missing identity in the module basis search")


def certify_node(basis, path, coords, parent):
    n = len(basis[0][0])

    def lift(c):
        return _lincomb([r_mul_poly(c[0], p) for p in basis[0]], basis[1], c[1])

    reduced, r_coordinates = _reduce_pair([lift(c) for c in coords], coords)
    raw = from_cyclotomic_module(n, reduced)
    pre = precondition_module_full_unit(raw)
    if not pre.verified_unimodular:
        raise ArithmeticError("nonunimodular real-subfield preconditioner")
    transform = pre.U_trans
    wm = WeylModule(pre.lattice_pre, 2, 1)
    w = _witness(wm, parent.r_value(), ramified=True, block_candidates=True)
    if w.norm_bound > 1 and n == 8:
        alternative = _short_module_basis(pre.lattice_pre)
        candidate = _witness(WeylModule(pre.lattice_pre.change_basis(alternative), 2, 1),
                             parent.r_value(), ramified=True, block_candidates=True)
        if candidate.norm_bound < w.norm_bound:
            w = candidate
            transform = ring_mat_mul(transform, alternative)
    cols = [r_coords_to_on_vec(n, vec) for c in r_coordinates for vec in (c, [r_mul_zeta(p) for p in c])]
    matrix = ring_mat_mul(list(map(list, zip(*cols))), transform)
    if (abs(ring_mat_det(transform).norm()) != 1 or not ring_mat_is_integral(matrix)
            or abs(ring_mat_det(matrix).norm()) != 2 ** len(path)
            or parent.change_basis(matrix).metric != w.wm.lattice.metric):
        raise ArithmeticError("the leaf metric or its index does not match the original parent")
    return NodeCertificate(path, coords, r_coordinates, transform, matrix, w)


def certify_tree(n: int, basis: RBasis, max_depth: int = 6, min_depth: int = 1) -> list[NodeCertificate]:
    """Return the terminal frontier, retaining each failed terminal for inspection."""
    if not 1 <= min_depth <= max_depth:
        raise ValueError("require 1 <= min_depth <= max_depth")
    if len(basis) != 2 or any(len(p) != n for row in basis for p in row):
        raise ValueError("expected a rank-two basis with degree-n power-basis coordinates")
    parent = from_cyclotomic_module(n, basis)

    def visit(path, coords):
        if len(path) >= min_depth:
            node = certify_node(basis, path, coords, parent)
            if node.cleared or len(path) == max_depth:
                yield node
                return
        for digit, child in enumerate(children(coords)):
            yield from visit((*path, digit), child)

    return [node for i, coords in enumerate(root_lines(n)) for node in visit((i,), coords)]
