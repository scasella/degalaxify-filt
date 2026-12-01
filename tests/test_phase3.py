"""Phase 3 unit and integration tests for degalaxify-filt v3:
- Breakthrough 1: Field-multiplier Arakelov-Plucker certificates & sparse m=3 straightening
- Breakthrough 2: NIST-scale (n=256) RankTwo_N, full cyclotomic unit balancer, fast_exact_pd
- Breakthrough 3: Hitchin-Pfaffian delta=6 c=3 theorem, exact delta=7 & O_2 polygons, Hunts 3A/3B/3C
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

from degalaxify.arakelov_plucker import (
    build_plucker_form_sparse,
    extract_plucker_betas_fast,
    paper1_cor25_17_exponent,
    synthesize_field_plucker_cert,
    synthesize_filtration_field_semistable,
    synthesize_polygon_field_plucker,
    verify_plucker_basis_fast,
    verify_polygon_field_multiplier,
    witness_compression_stats,
)
from degalaxify.hitchin_arakelov import (
    canonical_3form_representatives,
    classify_3form_orbit_exact,
    exact_nd_min_z_ext,
    exact_polygon_O2,
    hitchin_quartic_invariant,
    o2_divmod,
    o2_extend_primitive_to_sl,
    o2_gcd,
    o2_primitive_vec,
    root_lattice_gram_ext,
    run_hunt_3a_wedge3,
    run_hunt_3b_bost_O2,
    run_hunt_3c_andre_O2,
    verify_hitchin_identities_symbolic,
    verify_hitchin_theorem_delta6,
)
from degalaxify.lattice import FreeONLattice, is_int_symmetric_pd
from degalaxify.nist_rank_two import (
    FullCyclotomicUnitBalancer,
    cyclotomic_unit_xi_and_inv,
    direct_rank_two_nist,
    fast_exact_inv,
    fast_exact_norm,
    fast_exact_pd,
    fast_exact_pd_int,
    fast_exact_pd_ring,
    fast_exact_tp_elem,
    generate_rank_two_instance_fast,
    verify_nist_rank_two_output,
)
from degalaxify.crypto_instances import generate_ntru_random
from degalaxify.rank_two import generate_rank_two_instance
from degalaxify.ring import RealCyclotomicRing, RingElem, ring_mat_det
from degalaxify.weyl import WeylModule, WeylTemplate


# ---------------------------------------------------------------------------
# Breakthrough 2: Galois Tower Norm/Inv, fast_exact_pd, Cyclotomic Units, NIST RankTwo_N
# ---------------------------------------------------------------------------

def test_fast_exact_norm_and_inv_galois_tower():
    rng = np.random.default_rng(3001)
    for N in (1, 2, 4, 8, 16, 32):
        ring = RealCyclotomicRing.get(N)
        nums_a = tuple(int(x) for x in rng.integers(-2, 3, size=N))
        nums_a = (nums_a[0] + 5,) + nums_a[1:]  # strictly positive / nonzero
        a = RingElem(ring, nums_a, 3)
        nm_fast = fast_exact_norm(a)
        nm_ref = a.norm()
        assert nm_fast == nm_ref
        inv_a = fast_exact_inv(a)
        assert (a * inv_a) == ring.one()
        assert fast_exact_norm(inv_a) == Fraction(1, 1) / nm_fast

    # High-degree NIST rings N = 64, 128: exact inverse + multiplicativity
    for N in (64, 128):
        ring = RealCyclotomicRing.get(N)
        a = RingElem(ring, (7,) + tuple(1 if i < 3 else 0 for i in range(1, N)), 2)
        b = RingElem(ring, (5,) + tuple(-1 if i in (1, 4) else 0 for i in range(1, N)), 3)
        inv_a = fast_exact_inv(a)
        assert (a * inv_a) == ring.one()
        assert fast_exact_norm(a * b) == fast_exact_norm(a) * fast_exact_norm(b)


def test_fast_exact_pd_and_tp_edge_cases():
    # Small exact SPD, singular, indefinite, asymmetric
    assert fast_exact_pd([[2, 1], [1, 2]]) is True
    assert fast_exact_pd([[2, 2], [2, 2]]) is False
    assert fast_exact_pd([[1, 2], [2, 1]]) is False
    assert fast_exact_pd([[2, 1], [0, 2]]) is False
    assert fast_exact_pd([[Fraction(1, 3), Fraction(1, 7)], [Fraction(1, 7), Fraction(1, 3)]]) is True

    # Near-boundary rational PD and barely-indefinite matrix
    eps_pos = Fraction(1, 10**9)
    assert fast_exact_pd([[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1) + eps_pos]]) is True
    assert fast_exact_pd([[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1) - eps_pos]]) is False

    # Larger d = 128 well-conditioned SPD integer matrix (triggers fast 24-bit integer Gershgorin path)
    rng = np.random.default_rng(3002)
    B = rng.integers(-3, 4, size=(128, 128), dtype=np.int64)
    A = (B @ B.T + 20 * np.eye(128, dtype=np.int64)).tolist()
    assert fast_exact_pd_int(A) is True
    # Corrupt one eigenvalue to negative
    A_bad = [row[:] for row in A]
    A_bad[0][0] = -1
    assert fast_exact_pd_int(A_bad) is False

    # Totally positive element check
    ring4 = RealCyclotomicRing.get(4)
    assert fast_exact_tp_elem(ring4.from_int(3) + ring4.theta(1)) is True
    assert fast_exact_tp_elem(ring4.from_int(1) + ring4.theta(1)) is False  # < 0 at some place
    assert fast_exact_tp_elem(ring4.zero()) is False


def test_full_cyclotomic_unit_balancer_all_N():
    rng = np.random.default_rng(3003)
    for N in (2, 4, 8, 16, 32, 64, 128):
        ring = RealCyclotomicRing.get(N)
        # Spot-check exact closed-form inverses and unit norm
        check_ks = list(range(1, min(N, 8))) + ([N - 1] if N > 8 else [])
        for k in check_ks:
            xi, xi_inv = cyclotomic_unit_xi_and_inv(ring, k)
            assert xi.is_integral() and xi_inv.is_integral()
            assert (xi * xi_inv) == ring.one()
            assert abs(fast_exact_norm(xi)) == Fraction(1)

        bal = FullCyclotomicUnitBalancer.get(N)
        assert bal.log_rank == N - 1

        # Balance a strongly skewed positive profile across places and verify strict spread reduction
        skew = np.exp(np.linspace(-5.0, 5.0, N))
        u, u_inv = bal.balance_unit(skew)
        assert u.is_integral() and u_inv.is_integral()
        assert (u * u_inv) == ring.one()
        vals_before = np.log(skew)
        vals_after = np.log(skew * (u.embed() ** 2))
        assert float(np.ptp(vals_after)) < float(np.ptp(vals_before))

        # Monotonicity (never worsens spread) on arbitrary random profile
        skew_r = np.exp(rng.uniform(-3.0, 3.0, size=N))
        ur, ur_inv = bal.balance_unit(skew_r)
        assert (ur * ur_inv) == ring.one()
        assert float(np.ptp(np.log(skew_r * (ur.embed() ** 2)))) <= float(np.ptp(np.log(skew_r))) + 1e-11


def test_direct_rank_two_nist_planted_and_semistable():
    E_kappa = Fraction(4)
    # N in {8, 16, 32} both regimes + N = 64 semistable + N = 128 planted (NIST n=256!)
    cases = [
        (8, 256, "planted", 11),
        (8, 256, "semistable", 12),
        (16, 4096, "semistable", 13),
        (32, 256, "planted", 14),
        (32, 4096, "semistable", 15),
        (64, 256, "semistable", 16),
        (128, 256, "planted", 17),
    ]
    for N, r, regime, seed in cases:
        ring, G, _ = generate_rank_two_instance_fast(N, r=r, E_kappa=E_kappa, regime=regime, seed=seed)
        res = direct_rank_two_nist(ring, G, E_kappa=E_kappa)
        assert res.verified_scalar is True, f"Scalar verify failed for N={N}, {regime}"
        assert res.verified_field is True, f"Field verify failed for N={N}, {regime}"
        vs, vf = verify_nist_rank_two_output(ring, G, E_kappa, res)
        assert vs is True and vf is True
        if regime == "planted":
            assert res.kind == "submodule"
            assert res.submodule_vec_on is not None
        if res.kind == "form":
            assert res.alpha_emp is not None and res.alpha_arakelov is not None
            assert res.alpha_arakelov <= float(res.alpha_emp) + 1e-9

    # Tampering check: corrupting gamma must fail verify_nist_rank_two_output
    ring, G, _ = generate_rank_two_instance_fast(8, r=16, E_kappa=E_kappa, regime="semistable", seed=21)
    res = direct_rank_two_nist(ring, G, E_kappa=E_kappa)
    assert res.kind == "form" and res.gamma_exact is not None
    res_bad = type(res)(**{**res.__dict__, "gamma_exact": res.gamma_exact * Fraction(1, 100)})
    _, vf_bad = verify_nist_rank_two_output(ring, G, E_kappa, res_bad)
    assert vf_bad is False


# ---------------------------------------------------------------------------
# Breakthrough 1: Field-Multiplier Arakelov-Plucker Certificates & m=3 Straightening
# ---------------------------------------------------------------------------

def test_sparse_plucker_m3_exact_flag_vanishing():
    tmpl = WeylTemplate.get(4, 2, 3)
    assert tmpl.rank == 50
    assert len(tmpl.plucker_basis) == 939

    ring2 = RealCyclotomicRing.get(2)
    I4 = [[ring2.one() if i == j else ring2.zero() for j in range(4)] for i in range(4)]
    U = FreeONLattice(ring2, I4, verify=True)
    wm = WeylModule(U, 2, 3)
    assert verify_plucker_basis_fast(wm) is True

    # Round-trip sparse Plucker extraction over E_2
    rng = np.random.default_rng(3010)
    betas_true = [ring2.zero() for _ in range(len(tmpl.plucker_basis))]
    for idx in (0, 17, 250, 777, 938):
        betas_true[idx] = RingElem(ring2, (int(rng.integers(-5, 6)), int(rng.integers(-5, 6))), 4)
    from degalaxify.arakelov_plucker import _sparse_plucker_metadata
    ok_sp, sparse_B, _ = _sparse_plucker_metadata(4, 2, 3)
    assert ok_sp is True
    Q = build_plucker_form_sparse(ring2, sparse_B, betas_true, tmpl.rank)
    betas_rec = extract_plucker_betas_fast(wm, Q)
    assert len(betas_rec) == len(betas_true)
    assert all(a == b for a, b in zip(betas_rec, betas_true))


def test_field_multiplier_cert_and_tampering_rejection():
    # 1. Rank-2 semistable lattice over O_2 at m=2
    ring2, G2, _ = generate_rank_two_instance_fast(N=2, r=16, regime="semistable", seed=101)
    U2 = FreeONLattice(ring2, G2, verify=True)
    subs2 = [U2.zero_submodule(), U2.full_submodule()]
    bundle2 = synthesize_polygon_field_plucker(U2, subs2, m=2, precondition_u=True)
    assert bundle2.verified is True
    assert bundle2.max_eta_field < 0.25

    # Exact verification passes with slack eta and rejects impossibly tight eta
    eta_pass = Fraction(int(math.ceil(max(bundle2.max_eta_field, 0.0) * 1000)) + 2, 1000)
    vr_ok = verify_polygon_field_multiplier(
        U2, subs2, 2, bundle2.forms_by_g, bundle2.betas_by_g, bundle2.gamma_by_g, eta_pass
    )
    assert vr_ok.valid is True and vr_ok.plucker_verified is True

    vr_tight = verify_polygon_field_multiplier(
        U2, subs2, 2, bundle2.forms_by_g, bundle2.betas_by_g, bundle2.gamma_by_g, Fraction(-1, 1)
    )
    assert vr_tight.valid is False

    # Tamper phi_g to non-integral -> must reject
    phi_bad = [row[:] for row in bundle2.forms_by_g[1]]
    phi_bad[0][0] = phi_bad[0][0] * Fraction(1, 2)
    vr_nonint = verify_polygon_field_multiplier(
        U2, subs2, 2, {1: phi_bad}, bundle2.betas_by_g, bundle2.gamma_by_g, eta_pass
    )
    assert vr_nonint.valid is False

    # Tamper gamma_g to negative -> must reject
    gamma_bad = bundle2.gamma_by_g[1] * Fraction(-1, 1)
    vr_badg = verify_polygon_field_multiplier(
        U2, subs2, 2, bundle2.forms_by_g, bundle2.betas_by_g, {1: gamma_bad}, eta_pass
    )
    assert vr_badg.valid is False

    # Tamper beta on NTRU n=4 m=1 (has s=1 Plucker relation) -> must reject
    ntru = generate_ntru_random(n=4, q=257, seed=910)
    subs4 = [ntru.lattice.zero_submodule(), ntru.lattice.full_submodule()]
    bundle4 = synthesize_polygon_field_plucker(ntru.lattice, subs4, m=1, g_list=[2], precondition_u=True)
    assert bundle4.verified is True
    assert bundle4.max_eta_field < 0.35
    betas_tampered = {2: [bundle4.betas_by_g[2][0] + ntru.lattice.ring.from_int(10_000)]}
    vr_badb = verify_polygon_field_multiplier(
        ntru.lattice, subs4, 1, bundle4.forms_by_g, betas_tampered, bundle4.gamma_by_g, Fraction(5, 1)
    )
    assert vr_badb.valid is False


def test_rank2_filtration_3_subspaces_and_ntru_65_subspaces():
    # Rank-2 N=2 m=2: 3/3 exact Verify_Filtration on generic semistable O_2-lattice!
    ring2, G2, _ = generate_rank_two_instance(2, r=64, E_kappa=Fraction(4), regime="semistable", seed=575)
    U2 = FreeONLattice(ring2, G2, verify=True)
    fv2, _ = synthesize_filtration_field_semistable(U2, m=2, fast_mode=True)
    assert fv2.num_subspaces == 3
    assert fv2.valid is True
    assert fv2.subspaces_clearing == 3

    # Exact Paper 1 Cor 25.17 compression math for NTRU n=4 (delta=4, g=2, N=2)
    assert paper1_cor25_17_exponent(4, 2) == 1864
    comp = witness_compression_stats(4, 2, 2, m_actual=1)
    assert comp["R_paper"] > 10**11
    assert comp["entry_compression_ratio"] > 10**22

    # Orthogonal R (+) R control (n=4, N=2, delta=4): exact 65/65 Verify_Filtration at m=1!
    h_half_t1 = ring2.theta(1) * Fraction(1, 2)
    o, z = ring2.one(), ring2.zero()
    H_RR = [
        [o, h_half_t1, z, z],
        [h_half_t1, o, z, z],
        [z, z, o, h_half_t1],
        [z, z, h_half_t1, o],
    ]
    U_RR = FreeONLattice(ring2, H_RR, verify=True)
    fv_RR, _ = synthesize_filtration_field_semistable(U_RR, m=1, fast_mode=True)
    assert fv_RR.num_subspaces == 65
    assert fv_RR.valid is True
    assert fv_RR.subspaces_clearing == 65

    # Genuine strictly stable NTRU n=4 (seed=910) at m=1: clears >= 45/65 subspaces!
    ntru = generate_ntru_random(n=4, q=257, seed=910)
    fv_ntru, _ = synthesize_filtration_field_semistable(ntru.lattice, m=1, fast_mode=True)
    assert fv_ntru.num_subspaces == 65
    assert fv_ntru.subspaces_clearing >= 45


def test_ntru_n4_m3_field_plucker():
    # Exact sparse m=3 (R=50, RN=100, s=939) field-multiplier certificate on NTRU n=4!
    ntru = generate_ntru_random(n=4, q=257, seed=910)
    wm = WeylModule(ntru.lattice, 2, 3)
    res = synthesize_field_plucker_cert(wm, precondition_u=True, fast_mode=True)
    assert res.verified is True
    assert res.gamma_exact is not None and res.norm_gamma_exact is not None
    assert len(res.betas_exact) == 939
    assert res.eta_field < 0.35


# ---------------------------------------------------------------------------
# Breakthrough 3: Hitchin-Pfaffian delta=6 c=3, Exact delta=7 & O_2 Polygons, Hunts
# ---------------------------------------------------------------------------

def test_hitchin_quartic_symbolic_and_orbits():
    sym = verify_hitchin_identities_symbolic(num_random=40)
    assert sym["symbolic_20var_trace_zero"] is True
    assert sym["symbolic_10var_K2_eq_lambda_I6"] is True
    assert sym["random_100_all_exact_ok"] is True
    assert sym["lambda_mod4_observed"] == [0, 1]

    reps = canonical_3form_representatives()
    expected = {
        "decomposable": ("decomposable", 3, 0),
        "rank5": ("rank5", 5, 0),
        "nilpotent": ("nilpotent", 6, 0),
        "hitchin_pos_w0": ("hitchin_pos", 6, 1),
        "hitchin_neg_wC": ("hitchin_neg", 6, -4),
    }
    for name, (orb, srk, lam) in expected.items():
        info = classify_3form_orbit_exact(reps[name])
        assert info["orbit"] == orb
        assert info["support_rank"] == srk
        assert info["lambda"] == lam
        assert info["identities_ok"] is True


def test_hitchin_theorem_delta6_exact():
    res = verify_hitchin_theorem_delta6(num_starts=6, seed=301)
    assert res["theorem_verified"] is True
    assert res["exact_violations_of_half_ln2"] == 0
    assert abs(res["max_nondecomp_gap_exact"] - (-0.5 * math.log(2.0))) < 1e-12
    assert abs(res["max_gap_by_orbit"]["nilpotent"] - (-0.5 * math.log(3.0))) < 1e-12


def test_exact_nd_min_z_ext_delta7():
    def _to_q(G_f: np.ndarray) -> list[list[Fraction]]:
        return [[Fraction(float(G_f[i, j])).limit_denominator(1000) for j in range(7)] for i in range(7)]

    p_E7 = exact_nd_min_z_ext(_to_q(root_lattice_gram_ext("E7")))
    p_E7s = exact_nd_min_z_ext(_to_q(root_lattice_gram_ext("E7*")))
    assert p_E7.det_G == Fraction(2)
    assert p_E7.is_semistable is True
    assert p_E7.min_det_by_rank[1] == Fraction(2)
    assert p_E7.min_det_by_rank[2] == Fraction(3)
    assert p_E7.min_det_by_rank[3] == Fraction(4)
    # Exact Hodge duality: min_det_g(E7*) == min_det_{7-g}(E7) / det(E7)
    for g in range(8):
        assert p_E7s.min_det_by_rank[g] == p_E7.min_det_by_rank[7 - g] / p_E7.det_G

    p_A7 = exact_nd_min_z_ext(_to_q(root_lattice_gram_ext("A7")))
    assert p_A7.is_semistable is True
    assert [p_A7.min_det_by_rank[g] for g in range(8)] == [Fraction(1), Fraction(2), Fraction(3), Fraction(4), Fraction(5), Fraction(6), Fraction(7), Fraction(8)]


def test_o2_pid_euclidean_and_exact_polygon():
    ring2 = RealCyclotomicRing.get(2)
    a = RingElem(ring2, (11, -7), 1)
    b = RingElem(ring2, (3, 2), 1)
    q, r = o2_divmod(a, b)
    assert q.is_integral() and r.is_integral()
    assert a == q * b + r
    assert abs(fast_exact_norm(r)) < abs(fast_exact_norm(b))

    g = o2_gcd(a, b)
    assert g.is_integral() and not g.is_zero()
    _, ra = o2_divmod(a, g)
    _, rb = o2_divmod(b, g)
    assert ra.is_zero() and rb.is_zero()

    vec = [RingElem(ring2, (6, 4), 1), RingElem(ring2, (2, 2), 1), RingElem(ring2, (4, -2), 1)]
    prim = o2_primitive_vec(vec)
    P = o2_extend_primitive_to_sl(prim)
    assert len(P) == 3 and len(P[0]) == 3
    # P[:, 0] spans exact same O_2-line as prim (i.e., prim == unit * P[:, 0] with |Nm(unit)| == 1)
    idx_nz = next(i for i in range(3) if not P[i][0].is_zero())
    unit_u = prim[idx_nz] * fast_exact_inv(P[idx_nz][0])
    assert unit_u.is_integral() and abs(fast_exact_norm(unit_u)) == Fraction(1)
    for i in range(3):
        assert prim[i] == P[i][0] * unit_u
    det_P = ring_mat_det(P)
    assert abs(fast_exact_norm(det_P)) == Fraction(1)

    # Exact O_2 polygon + exact Hodge duality on a non-trivial anti-aligned delta=3 O_2-lattice!
    H = [
        [RingElem(ring2, (3, 1), 1), RingElem(ring2, (1, 0), 1), RingElem(ring2, (0, 1), 1)],
        [RingElem(ring2, (1, 0), 1), RingElem(ring2, (3, -1), 1), RingElem(ring2, (1, 0), 1)],
        [RingElem(ring2, (0, 1), 1), RingElem(ring2, (1, 0), 1), RingElem(ring2, (4, 0), 1)],
    ]
    assert fast_exact_pd_ring(H) is True
    U = FreeONLattice(ring2, H, verify=True)
    poly = exact_polygon_O2(U)
    from degalaxify.ring import ring_mat_inv
    U_dual = FreeONLattice(ring2, ring_mat_inv(H), verify=True)
    poly_dual = exact_polygon_O2(U_dual)
    for g_rk in range(4):
        assert poly_dual.min_r_by_rank[g_rk] == poly.min_r_by_rank[3 - g_rk] / poly.r_U


def test_hunts_3a_3b_3c_smoke_exact():
    h3a = run_hunt_3a_wedge3(starts_d6=3, starts_d7=2, seed=310)
    assert h3a["exact_counterexamples_found"] == 0
    assert h3a["d6_max_gap_all"] <= 1e-12
    assert h3a["d7_max_gap_all"] <= 1e-12

    h3b = run_hunt_3b_bost_O2(num_starts=3, seed=320)
    assert h3b["exact_counterexamples_found"] == 0
    assert h3b["max_gap_all"] <= 1e-12

    h3c = run_hunt_3c_andre_O2(num_starts=3, seed=330)
    assert h3c["exact_counterexamples_found"] == 0
    assert h3c["max_gap_all"] <= 1e-12
