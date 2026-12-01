"""Stage 0 Gate: Weyl module dimensions, S^2 Plucker nullspace dimensions, exact decode_W,
Engine B1 low-m certificates, and NTRU / Kannan Ring-LWE instances + Engine B2.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

from degalaxify.certificates import (
    discover_destabilizer_plucker,
    synthesize_polygon_certificate,
)
from degalaxify.crypto_instances import (
    evaluate_euclidean_baseline,
    generate_kannan_ideal_bdd,
    generate_kannan_rlwe,
    generate_ntru_planted,
    generate_ntru_random,
)
from degalaxify.lattice import FreeONLattice, is_totally_pd
from degalaxify.ring import RealCyclotomicRing, RingElem, ring_mat_add, ring_mat_mul, ring_mat_transpose
from degalaxify.weyl import WeylModule, WeylTemplate, weyl_dimension


@pytest.mark.parametrize(
    "delta,g,m,expected_R,expected_s",
    [
        (2, 1, 1, 2, 0),
        (2, 1, 2, 3, 1),
        (2, 1, 3, 4, 3),
        (2, 1, 4, 5, 6),
        (3, 1, 1, 3, 0),
        (3, 1, 2, 6, 6),
        (3, 1, 3, 10, 27),
        (4, 2, 1, 6, 1),
        (4, 2, 2, 20, 105),
        (6, 2, 1, 15, 15),
    ],
)
def test_weyl_and_plucker_dimensions(delta: int, g: int, m: int, expected_R: int, expected_s: int):
    wt = WeylTemplate.get(delta, g, m)
    assert wt.rank == expected_R
    assert weyl_dimension(delta, g, m) == expected_R
    rk_2m = weyl_dimension(delta, g, 2 * m)
    assert expected_s == expected_R * (expected_R + 1) // 2 - rk_2m
    assert len(wt.plucker_basis) == expected_s

    # Verify B_nu vanishes on random full (non-unipotent) GL_delta(Z) flag vectors over O_2
    ring = RealCyclotomicRing.get(2)
    I_d = [[ring.one() if i == j else ring.zero() for j in range(delta)] for i in range(delta)]
    wm = WeylModule(FreeONLattice(ring, I_d), g=g, m=m)
    rng = np.random.default_rng(77 + delta * 13 + g * 5 + m)
    for _ in range(3):
        vecs = [
            [ring.from_coeffs([int(x) for x in rng.integers(-2, 3, size=2)]) for _ in range(delta)]
            for _ in range(g)
        ]
        y = wm.flag_vector_from_on_basis(vecs)
        if not all(e.is_zero() for e in y):
            assert wm.is_flag_vector(y)


@pytest.mark.parametrize(
    "delta,g,m,N",
    [
        (2, 1, 1, 2),
        (2, 1, 2, 2),
        (2, 1, 3, 1),
        (2, 1, 4, 2),
        (3, 1, 2, 2),
        (3, 1, 3, 1),
        (4, 2, 1, 2),
        (4, 2, 2, 2),
        (4, 2, 1, 4),
    ],
)
def test_weyl_metric_determinant_and_decode_W(delta: int, g: int, m: int, N: int):
    ring = RealCyclotomicRing.get(N)
    rng = np.random.default_rng(300 + delta * 31 + g * 7 + m * 3 + N)
    A = [
        [ring.from_coeffs([int(x) for x in rng.integers(-1, 2, size=N)]) for _ in range(delta)]
        for _ in range(delta)
    ]
    I_d = [[ring.one() if i == j else ring.zero() for j in range(delta)] for i in range(delta)]
    h = ring_mat_add(ring_mat_mul(ring_mat_transpose(A), A), I_d)
    U = FreeONLattice(ring, h)
    wm = WeylModule(U, g=g, m=m)

    # Exact metric T must be totally PD and satisfy r_{L_{m,g}(U)}^delta == r_{L_{m,g}(I_delta)}^delta * r_U^(m * g * R)
    assert is_totally_pd(wm.metric)
    wm_std = WeylModule(FreeONLattice(ring, I_d), g=g, m=m)
    assert wm.as_lattice().r_value() ** delta == (wm_std.as_lattice().r_value() ** delta) * (U.r_value() ** (m * g * wm.rank))

    # Test decode_W on both generic chart and non-standard chart (first coordinate zero!)
    for force_zero_first in (False, True):
        vecs = [
            [ring.from_coeffs([int(x) for x in rng.integers(-2, 3, size=N)]) for _ in range(delta)]
            for _ in range(g)
        ]
        if force_zero_first:
            for r_i in range(g):
                vecs[r_i][0] = ring.zero()
                vecs[r_i][delta - 1 - r_i] = ring.one()
        W_expected = U.submodule_from_on_vectors(vecs)
        if W_expected.rank != g:
            continue
        # Multiply flag vector by nontrivial scalar z in O_N
        z = ring.from_int(2) + (ring.theta(1) if N >= 2 else ring.one())
        y = [z * e for e in wm.flag_vector_from_on_basis(vecs)]
        assert wm.is_flag_vector(y)
        W_decoded = wm.decode_W(y)
        assert W_decoded is not None
        assert W_decoded == W_expected

    # Entangled sum of two linearly independent flag vectors should be rejected when dim(S^2) > 0
    if wm.plucker_dim > 0:
        e_basis1 = [[ring.one() if i == j else ring.zero() for j in range(delta)] for i in range(g)]
        e_basis2 = [[ring.one() if (delta - 1 - i) == j else ring.zero() for j in range(delta)] for i in range(g)]
        y_ent = [a + b for a, b in zip(wm.flag_vector_from_on_basis(e_basis1), wm.flag_vector_from_on_basis(e_basis2))]
        assert not wm.is_flag_vector(y_ent)
        assert wm.decode_W(y_ent) is None


def test_ntru_and_kannan_instances_and_engine_b2():
    # 1. Planted NTRU (n=8, q=3329, rho=0.45): LLL, BKZ-10, and Track B (m=1) recover exact planted submodule
    ntru = generate_ntru_planted(n=8, q=3329, target_rho=0.45, seed=7)
    assert ntru.planted_submodule is not None
    assert ntru.actual_rho is not None and abs(ntru.actual_rho - 0.45) < 0.05

    b_lll = evaluate_euclidean_baseline(ntru, method="lll")
    assert b_lll.recovered

    res_m1 = discover_destabilizer_plucker(ntru.lattice, g=2, m=1, max_shaping_rounds=3)
    assert res_m1.found and res_m1.submodule is not None
    assert res_m1.submodule == ntru.planted_submodule

    # 2. Random NTRU lattice (n=4, q=257): Engine B1 certifies polygon at m = 1
    ntru_rand = generate_ntru_random(n=4, q=257, seed=11)
    U_r = ntru_rand.lattice
    subs = [U_r.zero_submodule(), U_r.full_submodule()]
    bundle = synthesize_polygon_certificate(U_r, subs, m=1)
    assert bundle.verified

    # 3. Kannan Ideal-BDD (k=2, n=8) and Kannan Ring-LWE (k=3, n=8)
    bdd = generate_kannan_ideal_bdd(n=8, q_scale=257, error_ratio=0.25, seed=3)
    assert bdd.planted_submodule is not None
    res_bdd = discover_destabilizer_plucker(bdd.lattice, g=2, m=1, max_shaping_rounds=3)
    assert res_bdd.found and res_bdd.submodule == bdd.planted_submodule

    rlwe = generate_kannan_rlwe(n=8, q=3329, error_ratio=0.25, seed=5)
    assert rlwe.planted_submodule is not None
    b_rlwe = evaluate_euclidean_baseline(rlwe, method="lll")
    assert b_rlwe.recovered
    res_rlwe = discover_destabilizer_plucker(rlwe.lattice, g=2, m=1, max_shaping_rounds=3)
    assert res_rlwe.found and res_rlwe.submodule == rlwe.planted_submodule
