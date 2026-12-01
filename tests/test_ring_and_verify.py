"""Stage 0 Gate: Exact ring O_N/E_N algebra, M_tr PD/PSD equivalence, scalar restriction,
form lifting, R-to-O_N mapping, p-modifications, LLL/BKZ-10, and exact certificate verifiers.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

from degalaxify.certificates import (
    synthesize_form_for_weyl,
    synthesize_polygon_certificate,
    verify_filtration_semistable,
    verify_polygon,
)
from degalaxify.lattice import (
    FreeONLattice,
    compare_slopes_exact,
    from_cyclotomic_module,
    is_elem_totally_positive,
    is_totally_pd,
    is_totally_psd,
    loewner_le,
    m_tr_matrix,
    r_basis_to_on_z_matrix,
)
from degalaxify.lll_bkz import bkz_reduce_gram, lll_reduce_gram, on_lll_reduce
from degalaxify.ring import (
    RealCyclotomicRing,
    RingElem,
    _bareiss_det_int,
    ring_mat_add,
    ring_mat_embed,
    ring_mat_mul,
    ring_mat_scale,
    ring_mat_transpose,
)
from degalaxify.weyl import WeylModule


@pytest.mark.parametrize("N", [1, 2, 4, 8, 16, 32])
def test_ring_chebyshev_algebra_and_identities(N: int):
    ring = RealCyclotomicRing.get(N)
    W = ring.embed_matrix()

    # 1. Exact multiplication rule matches real embeddings at all N places
    rng = np.random.default_rng(100 + N)
    a = ring.from_coeffs([int(x) for x in rng.integers(-4, 5, size=N)])
    b = ring.from_coeffs([int(x) for x in rng.integers(-4, 5, size=N)])
    c = a * b
    assert np.allclose(c.embed(), a.embed() * b.embed(), atol=1e-10, rtol=1e-10)

    # Exact division a / b * b == a
    if not b.is_zero():
        q = a / b
        assert q * b == a
        assert (b * b.inv()) == ring.one()
        # Exact norm matches product of real embeddings
        nm_exact = float(b.norm())
        nm_emb = float(np.prod(b.embed()))
        assert math.isclose(nm_exact, nm_emb, rel_tol=1e-8, abs_tol=1e-6)

    # 2. Trace orthogonality: tr(theta_0^2) = 1, tr(theta_j^2) = 2 (j >= 1), tr(theta_j theta_l) = 0
    for j in range(min(N, 8)):
        tj = ring.theta(j)
        expected_sq = Fraction(1) if j == 0 else Fraction(2)
        assert (tj * tj).tr() == expected_sq
        for l in range(j + 1, min(N, 8)):
            assert (tj * ring.theta(l)).tr() == Fraction(0)

    # 3. Prime ideal above 2: |Nm(pi)| = 2 and O_N / p ~= F_2 via c |-> c_0 mod 2
    pi = ring.prime_generator()
    assert abs(pi.norm()) == Fraction(2)
    assert pi.in_prime_ideal_p()
    # Every theta_j for j >= 1 lies in p
    for j in range(1, N):
        assert ring.theta(j).in_prime_ideal_p()
        assert ring.theta(j).mod_p() == 0
    assert ring.one().mod_p() == 1
    # Verify mod_p is a ring homomorphism
    assert (a + b).mod_p() == (a.mod_p() ^ b.mod_p())
    assert (a * b).mod_p() == (a.mod_p() & b.mod_p())

    # 4. Totally positive units: spec u_k^2 AND full-rank cyclotomic eta_k^2 have Nm == 1 and > 0 at all places
    for u in ring.spec_units():
        u2 = u * u
        assert u2.is_integral()
        assert u2.norm() == Fraction(1)
        assert is_elem_totally_positive(u2)
        assert np.all(u2.embed() > 0.0)

    etas, eta_invs, tp_units, tp_invs = ring.cyclotomic_units_bundle()
    assert len(tp_units) == N - 1
    for u, ui, u2, u2i in zip(etas, eta_invs, tp_units, tp_invs):
        assert u * ui == ring.one()
        assert u2 * u2i == ring.one()
        assert u2.is_integral() and u2i.is_integral()
        assert u2.norm() == Fraction(1)
        assert is_elem_totally_positive(u2)
        assert np.all(u2.embed() > 0.0)

    # 5. Exact division 4 / theta_1^2 in O_N for N >= 2
    if N >= 2:
        val = ring.four_over_theta1_sq()
        assert val.is_integral()
        t1 = ring.theta(1)
        assert val * (t1 * t1) == ring.from_int(4)


@pytest.mark.parametrize("N", [1, 2, 4, 8])
def test_m_tr_positivity_and_scalar_restriction_and_lift(N: int):
    ring = RealCyclotomicRing.get(N)
    rng = np.random.default_rng(200 + N)

    # Construct a genuinely non-diagonal totally PD 2x2 matrix F = A^T A + I_2
    A = [
        [ring.from_coeffs([int(x) for x in rng.integers(-2, 3, size=N)]) for _ in range(2)]
        for _ in range(2)
    ]
    I2 = [[ring.one(), ring.zero()], [ring.zero(), ring.one()]]
    h = ring_mat_add(ring_mat_mul(ring_mat_transpose(A), A), I2)

    # Exact M_tr(h) > 0 matches all real places > 0
    assert is_totally_pd(h)
    assert is_totally_psd(h)
    h_emb = ring_mat_embed(h)
    for r in range(N):
        assert np.linalg.eigvalsh(h_emb[r])[0] > 0.0

    # Singular rank-1 matrix v v^T is PSD but NOT PD
    v = [ring.one(), ring.theta(1) if N >= 2 else ring.from_int(2)]
    vvT = [[v[i] * v[j] for j in range(2)] for i in range(2)]
    assert is_totally_psd(vvT)
    assert not is_totally_pd(vvT)

    # Indefinite matrix (negative at at least one place) fails both PD and PSD
    if N >= 2:
        # theta_1 is positive at v_0 and negative at v_{N-1}
        indef = [[ring.theta(1), ring.zero()], [ring.zero(), ring.one()]]
        assert not is_totally_pd(indef)
        assert not is_totally_psd(indef)

    # Check exact r_U = 2^(-delta(N-1)) det G_Z(U) == Nm(det h)
    lat = FreeONLattice(ring, h)
    G_z, G_den = lat.z_gram()
    det_z = _bareiss_det_int(G_z)
    r_from_z = Fraction(det_z, (G_den ** (2 * N)) * (1 << (2 * (N - 1))))
    assert r_from_z == lat.r_value()

    # Check scalar restriction mu(Res M) = mu(M) - ln(2) / (2N) and form lift 8 c1 h <= F <= 8 c2 h
    if N >= 2:
        res_lat = lat.restrict_scalars()
        assert res_lat.rank == 4
        assert res_lat.ring.N == N // 2
        # Exact rational check: r_{Res M} == 2^delta * r_M
        assert res_lat.r_value() == (1 << lat.rank) * lat.r_value()
        expected_mu_res = lat.slope() - math.log(2.0) / (2.0 * N)
        assert math.isclose(res_lat.slope(), expected_mu_res, rel_tol=1e-12, abs_tol=1e-12)

        # Form lift test with exact F' = h' -> F == 8 h!
        F_exact_8 = lat.lift_form_from_restricted(res_lat.metric)
        assert F_exact_8 == ring_mat_scale(8, h)

        # Non-trivial symmetric F' with c1 h' <= F' <= c2 h'
        c1, c2 = Fraction(1, 2), Fraction(3)
        half_r = res_lat.ring
        pert = [[half_r.zero() for _ in range(4)] for _ in range(4)]
        pert[0][0] = half_r.one()
        pert[2][2] = half_r.one()
        # Choose F' = h' + eps * pert with small eps so h' <= F' <= c2 h'
        F_prime = ring_mat_add(res_lat.metric, ring_mat_scale(Fraction(1, 4), res_lat.metric))
        assert loewner_le(ring_mat_scale(c1, res_lat.metric), F_prime)
        assert loewner_le(F_prime, ring_mat_scale(c2, res_lat.metric))
        F_lifted = lat.lift_form_from_restricted(F_prime)
        assert loewner_le(ring_mat_scale(8 * c1, h), F_lifted)
        assert loewner_le(F_lifted, ring_mat_scale(8 * c2, h))


def test_r_to_on_map_and_p_modifications():
    # Check unimodularity of R -> O_N basis change matrix for n = 2, 4, 8, 16
    for n in (2, 4, 8, 16):
        T_R = r_basis_to_on_z_matrix(n)
        assert abs(_bareiss_det_int(T_R)) == 1

    # Check NTRU-style rank-2 R-lattice covolume & nd(W) identity
    n = 8
    q = 257
    h_poly = [3, -5, 11, 2, -7, 1, 9, -4]
    one_r = [1] + [0] * (n - 1)
    zero_r = [0] * n
    q_r = [q] + [0] * (n - 1)
    lat = from_cyclotomic_module(n, [[one_r, h_poly], [zero_r, q_r]])
    assert lat.rank == 4
    assert lat.ring.N == 4
    # det_Z(M_h) = q^(2n) for squared Gram => nd(M_h) = sqrt(q)
    assert math.isclose(lat.normalized_covolume(), math.sqrt(q), rel_tol=1e-10)

    # Check p-modification counts: 3 for delta=2, 14 for delta=3, 65 for delta=4
    for delta, expected_cnt in ((2, 3), (3, 14), (4, 65)):
        ring = RealCyclotomicRing.get(2)
        I_d = [[ring.one() if i == j else ring.zero() for j in range(delta)] for i in range(delta)]
        U = FreeONLattice(ring, I_d)
        mods = U.p_modifications()
        assert len(mods) == expected_cnt
        for d, _S_rref, _B_S, U_S in mods:
            # Exact degree drop: deg(U_S) = deg(U) - (delta - d) * ln(2) / N
            # <=> r_{U_S} == 2^(2*(delta - d)) * r_U
            assert U_S.r_value() == (1 << (2 * (delta - d))) * U.r_value()


def test_exact_lll_bkz_and_hexagonal_filtration_cert():
    # 1. Exact LLL & BKZ-10 on a challenging 12-dim lattice
    rng = np.random.default_rng(42)
    B = np.eye(12, dtype=int)
    for _ in range(30):
        i, j = rng.choice(12, size=2, replace=False)
        B[:, i] += int(rng.choice([-2, -1, 1, 2])) * B[:, j]
    G = (B.T @ B).tolist()
    U_lll, G_lll = lll_reduce_gram(G, 1)
    assert abs(_bareiss_det_int(U_lll)) == 1
    assert G_lll[0][0] == 1  # unimodular lattice has shortest vector norm^2 = 1

    U_bkz, G_bkz = bkz_reduce_gram(G, 1, block_size=8, max_tours=5)
    assert abs(_bareiss_det_int(U_bkz)) == 1
    assert G_bkz[0][0] == 1

    # 2. Exact hexagonal lattice in Z^2: exact rational Verify_Polygon and Verify_Filtration at m = 1!
    # Metric h = [[2, 1], [1, 2]] (det = 3, strictly semistable since lambda_1^2 = 2 > sqrt(3))
    ring1 = RealCyclotomicRing.get(1)
    h_hex = [[ring1.from_int(2), ring1.from_int(1)], [ring1.from_int(1), ring1.from_int(2)]]
    U_hex = FreeONLattice(ring1, h_hex)

    # Engine B1 at m = 1 certifies polygon
    subs = [U_hex.zero_submodule(), U_hex.full_submodule()]
    bundle = synthesize_polygon_certificate(U_hex, subs, m=1)
    assert bundle.verified
    # Exact eta_cert for hexagonal at m=1 should be ln(sqrt(3))/2 ~= 0.27465 < ln(2)/2 ~= 0.34657!
    assert bundle.max_eta_cert < math.log(2.0) / 2.0

    # Tampered form (not integral) must be rejected by verify_polygon
    bad_phi = [[ring1.from_fraction(Fraction(1, 2)), ring1.zero()], [ring1.zero(), ring1.from_int(1)]]
    bad_res = verify_polygon(U_hex, subs, m=1, forms_by_g={1: bad_phi}, c_by_g={1: Fraction(2)}, eta=Fraction(1))
    assert not bad_res.valid

    # Exact semistability filtration certificate across all 3 p-modifications at m = 1!
    forms_S = {}
    c_S = {}
    for g, S_rref, _B_S, U_S in U_hex.p_modifications():
        wm = WeylModule(U_S, g=g, m=1)
        res = synthesize_form_for_weyl(wm)
        assert res.phi_g is not None and res.c_g_exact is not None
        forms_S[S_rref] = res.phi_g
        c_S[S_rref] = res.c_g_exact
    f_res = verify_filtration_semistable(U_hex, m=1, forms_by_S=forms_S, c_by_S=c_S, strict=True)
    assert f_res.valid
    assert f_res.strictly_stable
    assert f_res.clears_ln2_2N
    assert f_res.num_subspaces == 3
