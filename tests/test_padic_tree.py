from fractions import Fraction

import pytest

from degalaxify.crypto_instances import generate_ntru_random
from degalaxify.lattice import z_basis_from_cyclotomic_module
from degalaxify.padic_tree import certify_tree, children, exact_line_minimum, root_lines
from degalaxify.ring import _bareiss_det_int, ring_mat_det


def test_two_forward_lines_and_backtracking_exclusion():
    # Below depth four, reducing ordinary power-basis coordinates modulo 2
    # suffices to distinguish all six depth-two projective lines.
    from itertools import product
    subspaces = []
    for root in root_lines(4):
        for child in children(root):
            basis = z_basis_from_cyclotomic_module(4,child)
            assert abs(_bareiss_det_int(basis)) == 4
            subspaces.append(frozenset(tuple(sum(a*b for a,b in zip(row,x)) % 2 for row in basis)
                                       for x in product(range(2),repeat=8)))
    assert len(set(subspaces)) == 6
    assert all(len(s) == 64 for s in subspaces)
    assert len(set.union(*(set(s) for s in subspaces))) == 256


@pytest.mark.parametrize("n,q,seed,minimum", [
    (4,257,910,7873367824), (4,257,901,4355868001),
    (4,769,902,11435308096), (8,257,1106,137932761214055277409),
])
def test_exact_cyclotomic_line_minimum(n,q,seed,minimum):
    inst = generate_ntru_random(n,q,seed)
    result = exact_line_minimum(n,inst.basis_R)
    assert result.gram_det == minimum
    assert result.margin_ratio == Fraction(minimum**2,q**(2*n))
    assert (result.margin_ratio < 1) == (seed in (901,902))


def test_seed910_complete_prefix_tree():
    inst = generate_ntru_random(4,257,910)
    leaves = certify_tree(4,inst.basis_R)
    assert len(leaves) == 8
    assert all(node.cleared and abs(ring_mat_det(node.preconditioner).norm()) == 1 for node in leaves)
    assert max(len(node.path) for node in leaves) == 4
    assert sum(Fraction(1,3*2**(len(node.path)-1)) for node in leaves) == 1
    for leaf in leaves:
        assert all(not leaf.path[:len(other.path)] == other.path for other in leaves if leaf is not other)
