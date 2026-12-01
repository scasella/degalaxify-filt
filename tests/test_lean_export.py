from itertools import product

import pytest

from degalaxify.lattice import z_basis_from_cyclotomic_module
from degalaxify.lean_export import certify_ramified, integer_congruence, ramified_modifications
from degalaxify.ring import _bareiss_det_int


def test_ramified_preimages_after_shear():
    n = 4
    basis = [[[1, 0, 0, 0], [0] * n], [[17, 1, -2, 3], [1, 0, 0, 0]]]
    mods = ramified_modifications(n, basis)
    assert {m.line for m in mods} == {(1, 0), (0, 1), (1, 1)}
    for mod in mods:
        columns = z_basis_from_cyclotomic_module(n, mod.coordinates)
        assert abs(_bareiss_det_int(columns)) == 2
        images = {tuple(sum(c) % 2 for c in v) for v in mod.coordinates}
        assert mod.line in images <= {(0, 0), mod.line}
    assert {w.norm_bound for _, w in certify_ramified(n, basis, 1)} == {1}


@pytest.mark.parametrize("z,strict", [
    ([[1, 2, 0], [2, 4, 0], [0, 0, 3]], False),
    ([[2, 3], [3, 5]], True),
])
def test_integer_congruence(z, strict):
    m = integer_congruence(z, strict=strict)
    d = len(z)
    for i in range(d):
        assert m[i][i] > 0 and not any(m[i][i+1:])
        for j in range(d):
            entry = sum(m[i][a]*z[a][b]*m[j][b] for a, b in product(range(d), repeat=2))
            assert (entry > 0 if strict else entry >= 0) if i == j else entry == 0


@pytest.mark.parametrize("z,strict", [
    ([[1, 2], [2, 4]], True), ([[0, 1], [1, 0]], False),
    ([[1, 2], [2, 1]], False), ([[1, 1], [0, 1]], False),
])
def test_invalid_congruence_rejected(z, strict):
    with pytest.raises(ValueError):
        integer_congruence(z, strict=strict)
