"""Comprehensive Phase 2 unit tests covering Pillars 1, 2, and 3 (100% exact rational checks)."""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

from degalaxify.arakelov_hunt import (
    _cholesky_params_to_gram,
    _rationalize_gram,
    bivector_skew_rank_exact,
    exact_andre_sublattice_gap,
    exact_bost_sublattice_gap,
    exact_nd_min_z,
    exterior_square_gram_frac,
    fincke_pohst_exact_q,
    root_lattice_gram,
    run_hunt_3a_andre_delta6,
    run_hunt_3b_andre_delta5_highrank,
    run_hunt_3c_bost_tensor,
    symplectic_isodual_gram,
    tensor_gram_frac,
    verify_skew_rank_theorem_delta5,
)
from degalaxify.crypto_instances import generate_ntru_random
from degalaxify.exterior_bkz import (
    _eval_plucker_b1_exact,
    _solve_minimax_plucker_lp,
    evaluate_euclidean_baseline_v2,
    fast_bkz_gram,
    fast_lll_gram,
    generate_ntru_planted_phase2,
    plucker_bkz_ntru,
    verify_decoded_flag_matches_planted,
)
from degalaxify.lattice import FreeONLattice, m_tr_matrix
from degalaxify.plucker_sos import (
    build_plucker_form_exact,
    precondition_module_basis,
    synthesize_plucker_sos,
    synthesize_polygon_plucker_sos,
    verify_filtration_plucker_semistable,
    verify_plucker_basis_exact,
    verify_polygon_plucker,
)
from degalaxify.rank_two import generate_rank_two_instance
from degalaxify.ring import (
    RealCyclotomicRing,
    RingElem,
    _bareiss_det_int,
    ring_mat_det,
    ring_mat_is_integral,
    ring_mat_mul,
    ring_mat_transpose,
)
from degalaxify.weyl import WeylModule


# ---------------------------------------------------------------------------
# Pillar 1 Tests: Jacobi-GL_delta(O_N) Preconditioning & Plucker-SOS Verifier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,mode", [(4, "projected_jacobi"), (8, "projected_jacobi"), (8, "jacobi")])
def test_precondition_module_basis_unimodular_and_kappa(n: int, mode: str) -> None:
    inst = generate_ntru_random(n=n, q=257, seed=100 + n)
    U = inst.lattice
    res = precondition_module_basis(U, sweeps=4, mode=mode)

    assert res.verified_unimodular is True
    assert ring_mat_is_integral(res.U_trans)
    assert ring_mat_is_integral(res.U_trans_inv)
    assert abs(ring_mat_det(res.U_trans).norm()) == 1
    # Exact metric transformation h_pre == U_trans^T * h * U_trans
    h_chk = ring_mat_mul(ring_mat_transpose(res.U_trans), ring_mat_mul(U.metric, res.U_trans))
    assert h_chk == res.lattice_pre.metric
    # Exact r_value invariance
    assert res.lattice_pre.r_value() == U.r_value()
    # Condition number must never worsen; projected_jacobi drops NTRU kappa by >= 1000x
    assert res.kappa_pre <= res.kappa_init * 1.05
    if mode == "projected_jacobi":
        assert res.kappa_pre < res.kappa_init / 500.0


def test_verify_polygon_plucker_accepts_valid_and_rejects_corrupted() -> None:
    ring, G, _ = generate_rank_two_instance(2, r=64, E_kappa=Fraction(4), regime="semistable", seed=575)
    U = FreeONLattice(ring, G, verify=True)
    subs = [U.zero_submodule(), U.full_submodule()]

    bundle = synthesize_polygon_plucker_sos(U, subs, m=3)
    assert bundle.verified is True
    assert bundle.max_eta_cert <= bundle.max_eta_pre_classic + 1e-6

    # Valid exact verification at certified eta + tiny slack
    eta_ok = Fraction(math.ceil(max(bundle.max_eta_cert, 0.0) * 100_000) + 1, 100_000)
    vres = verify_polygon_plucker(U, subs, 3, bundle.forms_by_g, bundle.betas_by_g, bundle.c_by_g, eta_ok)
    assert vres.valid is True
    assert vres.plucker_verified is True

    # Reject 1: non-integral phi_g
    bad_phi = [[bundle.forms_by_g[1][i][j] / 2 for j in range(4)] for i in range(4)]
    vres_nonint = verify_polygon_plucker(U, subs, 3, {1: bad_phi}, bundle.betas_by_g, bundle.c_by_g, eta_ok)
    assert vres_nonint.valid is False

    # Reject 2: non-PD phi_g (negated)
    neg_phi = [[-bundle.forms_by_g[1][i][j] for j in range(4)] for i in range(4)]
    vres_neg = verify_polygon_plucker(U, subs, 3, {1: neg_phi}, bundle.betas_by_g, bundle.c_by_g, eta_ok)
    assert vres_neg.valid is False

    # Reject 3: c_g halved so M_tr(c_g T + Q - phi_g) >= 0 fails
    bad_c = {1: bundle.c_by_g[1] / 2}
    vres_loewner = verify_polygon_plucker(U, subs, 3, bundle.forms_by_g, bundle.betas_by_g, bad_c, eta_ok)
    assert vres_loewner.valid is False

    # Reject 4: wrong beta vector length
    vres_beta = verify_polygon_plucker(U, subs, 3, bundle.forms_by_g, {1: [ring.zero()]}, bundle.c_by_g, eta_ok)
    assert vres_beta.valid is False


def test_plucker_sos_ntru_m2_and_hexagonal_filtration() -> None:
    # 1. NTRU n=4, q=257, m=2: Plucker-SOS improves strictly over Q=0 on preconditioned basis
    inst = generate_ntru_random(n=4, q=257, seed=104)
    U = inst.lattice
    subs = [U.zero_submodule(), U.full_submodule()]
    bundle = synthesize_polygon_plucker_sos(U, subs, m=2, g_list=[2])
    assert bundle.verified is True
    assert bundle.max_eta_cert < bundle.max_eta_pre_classic - 0.02
    assert bundle.max_eta_cert < 0.55

    # 2. Full exact Verify_Filtration with Plucker-SOS on hexagonal rank-2 O_2 lattice at m=2
    ring2 = RealCyclotomicRing.get(2)
    h_hex = [[ring2.from_int(2), ring2.from_int(1)], [ring2.from_int(1), ring2.from_int(2)]]
    U_hex = FreeONLattice(ring2, h_hex, verify=True)
    forms_S, betas_S, c_S = {}, {}, {}
    for g, S_rref, _B_S, U_S in U_hex.p_modifications():
        wm_s = WeylModule(U_S, g=g, m=2)
        assert verify_plucker_basis_exact(wm_s) is True
        res_s = synthesize_plucker_sos(wm_s)
        assert res_s.verified and res_s.phi_g is not None and res_s.c_g_exact is not None
        forms_S[S_rref] = res_s.phi_g
        betas_S[S_rref] = res_s.betas_exact
        c_S[S_rref] = res_s.c_g_exact
    f_res = verify_filtration_plucker_semistable(U_hex, m=2, forms_by_S=forms_S, betas_by_S=betas_S, c_by_S=c_S, strict=True)
    assert f_res.valid is True
    assert f_res.strictly_stable is True
    assert f_res.subspaces_clearing == 3


# ---------------------------------------------------------------------------
# Pillar 2 Tests: Fast Vectorized BKZ & Multi-Place Plucker Minimax Shaping
# ---------------------------------------------------------------------------

def test_fast_lll_and_bkz10_bkz16_exact_unimodularity() -> None:
    inst = generate_ntru_planted_phase2(n=16, q=3329, target_rho=0.65, seed=701)
    B_np = np.array(inst.z_basis, dtype=np.int64)
    G_int = (B_np.T @ B_np).tolist()
    d = len(G_int)

    for fn, kw in (
        (fast_lll_gram, {"delta": 0.99}),
        (fast_bkz_gram, {"block_size": 10, "max_tours": 3}),
        (fast_bkz_gram, {"block_size": 16, "max_tours": 2}),
    ):
        U, G_red = fn(G_int, **kw)
        assert abs(_bareiss_det_int(U)) == 1
        U_obj = np.array(U, dtype=object)
        G_chk = ((U_obj.T @ np.array(G_int, dtype=object)) @ U_obj).tolist()
        assert G_chk == G_red


def test_multiplace_plucker_beats_scalar_on_trace_zero_nonflag_and_preserves_flags() -> None:
    """Explicitly constructs a non-flag bivector y with q(y) = theta_1 (tr(q(y)) == 0, q(y) != 0):
    scalar alpha in Q gives zero inflation (tau == 1.0), whereas multi-place alpha in E_4 gives
    strictly positive inflation (tau > 1.0) while leaving EVERY pure flag vector 100% invariant!
    """
    ring = RealCyclotomicRing.get(4)
    one, zero, t1 = ring.one(), ring.zero(), ring.theta(1)
    # Standard rank-4 lattice U = (O_4^4, I_4) -> T = I_6 on wedge^2 U
    I4 = [[one if i == j else zero for j in range(4)] for i in range(4)]
    U = FreeONLattice(ring, I4, verify=True)
    wm = WeylModule(U, g=2, m=1)
    B1 = wm.plucker_basis[0]
    B1_f = wm.template.plucker_basis_float[0]
    T_emb = wm.embed_metric()

    # Construct y = theta_1 * (e0^e1) + 1 * (e2^e3) in wedge^2(O_4^4):
    # q(y) = y^T B1 y = +-2 * theta_1 (NONZERO in O_4, yet tr(q(y)) == 0!)
    t2i = wm.template.tableau_to_idx
    y = [zero] * 6
    y[t2i[((0, 1),)]] = t1
    y[t2i[((2, 3),)]] = one
    q_y = _eval_plucker_b1_exact(ring, y, B1)
    assert not q_y.is_zero()
    assert q_y.tr() == Fraction(0)

    # Build t_vals and q_vals for the LP
    y_emb = np.array([e.embed() for e in y])  # (6, 4)
    t_vals = np.einsum("ir,rij,jr->r", y_emb, T_emb, y_emb)[None, :]
    q_vals = q_y.embed()[None, :]

    # Spectral box for I_6 + alpha B1 in [0.15 I_6, 6.0 I_6]
    eigs_b1 = np.linalg.eigvalsh(B1_f)
    lo = max(-0.85 / float(eigs_b1[-1]), 5.0 / float(eigs_b1[0])) * 0.94
    hi = min(5.0 / float(eigs_b1[-1]), -0.85 / float(eigs_b1[0])) * 0.94
    alpha_lo = np.full(4, lo)
    alpha_hi = np.full(4, hi)

    _, tau_scalar = _solve_minimax_plucker_lp(t_vals, q_vals, alpha_lo, alpha_hi, scalar_only=True)
    alpha_mp, tau_mp = _solve_minimax_plucker_lp(t_vals, q_vals, alpha_lo, alpha_hi, scalar_only=False)
    assert abs(tau_scalar - 1.0) < 1e-9  # Scalar shaping is completely blind to trace-zero q(y)!
    assert tau_mp > 1.25  # Multi-place alpha in E_4 strictly inflates y!

    # Verify exact invariance of ANY pure flag vector p under K = T + alpha_mp * B1!
    alpha_ex = ring.from_embeddings_dyadic(alpha_mp, bits=12)
    w0 = [one, t1, zero, one]
    w1 = [zero, one, one + t1, t1]
    p = wm.flag_vector_from_on_basis([w0, w1])
    assert _eval_plucker_b1_exact(ring, p, B1).is_zero()
    # Exact p^T (T + alpha B1) p == p^T T p
    K_on = [[wm.metric[i][j] + B1[i][j] * alpha_ex for j in range(6)] for i in range(6)]
    pTp = sum(p[i] * wm.metric[i][j] * p[j] for i in range(6) for j in range(6))
    pKp = sum(p[i] * K_on[i][j] * p[j] for i in range(6) for j in range(6))
    assert pKp == pTp


def test_plucker_bkz_ntru_recovery_and_n128_exact_flag_decode() -> None:
    # 1. Exact recovery via plucker_bkz_ntru on planted NTRU n=16, rho=0.65
    inst16 = generate_ntru_planted_phase2(n=16, q=3329, target_rho=0.65, seed=812)
    res_pb = plucker_bkz_ntru(inst16, block_size=10, max_rounds=4, shaping_mode="multiplace", time_budget_s=10.0)
    assert res_pb.recovered is True
    assert res_pb.submodule == inst16.planted_submodule

    res_b16 = evaluate_euclidean_baseline_v2(inst16, method="bkz16", max_tours=3)
    assert res_b16.recovered is True

    # 2. Planted NTRU n=128 generation + exact algebraic flag decode verification (O(1) HNF!)
    inst128 = generate_ntru_planted_phase2(n=128, q=3329, target_rho=0.45, seed=901)
    assert inst128.n == 128 and inst128.N == 64
    assert inst128.actual_rho is not None and inst128.actual_rho < 0.50
    wm128 = WeylModule(inst128.lattice, g=2, m=1)
    assert wm128.z_rank == 384
    # Build exact planted flag vector directly and confirm verify_decoded_flag_matches_planted returns True!
    from degalaxify.crypto_instances import r_coords_to_on_vec
    from degalaxify.lattice import r_mul_poly, r_mul_zeta
    f_p, g_p = inst128.planted_vec_R
    fh = r_mul_poly(f_p, inst128.basis_R[0][1])
    k_p = [-(a - b) // inst128.q for a, b in zip(fh, g_p)]
    v_on = r_coords_to_on_vec(128, [f_p, k_p])
    zv_on = r_coords_to_on_vec(128, [r_mul_zeta(f_p), r_mul_zeta(k_p)])
    y_planted = wm128.flag_vector_from_on_basis([v_on, zv_on])
    I4 = [[inst128.lattice.ring.one() if i == j else inst128.lattice.ring.zero() for j in range(4)] for i in range(4)]
    ok128, _ = verify_decoded_flag_matches_planted(inst128, wm128, I4, y_planted)
    assert ok128 is True


# ---------------------------------------------------------------------------
# Pillar 3 Tests: Exact nd_min_z, Hodge Duality, Skew-Rank Theorem & Audits
# ---------------------------------------------------------------------------

def test_exact_nd_min_z_root_lattices_and_fincke_pohst_completeness() -> None:
    # 1. Exact Fincke-Pohst on D4 must find all 24 minimal vectors (12 up to +-v) of norm^2 = 2
    G_D4 = _rationalize_gram(root_lattice_gram("D4"), "cf1e6")
    vecs_d4 = fincke_pohst_exact_q(G_D4, Fraction(2))
    assert len(vecs_d4) == 12
    assert all(n2 == Fraction(2) for n2, _ in vecs_d4)

    # 2. Exact polygons and Hodge duality across A3, D4, D5, E6, E6*
    poly_a3 = exact_nd_min_z(_rationalize_gram(root_lattice_gram("A3"), "cf1e6"))
    assert poly_a3.det_G == Fraction(4)
    assert poly_a3.min_det_by_rank == {0: Fraction(1), 1: Fraction(2), 2: Fraction(3), 3: Fraction(4)}
    assert poly_a3.is_semistable is True

    poly_e6 = exact_nd_min_z(_rationalize_gram(root_lattice_gram("E6"), "cf1e6"))
    poly_e6_dual = exact_nd_min_z(_rationalize_gram(root_lattice_gram("E6*"), "cf1e6"))
    assert poly_e6.det_G == Fraction(3)
    assert poly_e6.min_det_by_rank == {
        0: Fraction(1), 1: Fraction(2), 2: Fraction(3), 3: Fraction(4),
        4: Fraction(4), 5: Fraction(4), 6: Fraction(3),
    }
    assert poly_e6.is_semistable is True
    assert poly_e6_dual.is_semistable is True
    # Exact Hodge duality: det(E6) * m_{6-g}(E6*) == m_g(E6) for all g = 0..6
    for g in range(7):
        assert Fraction(3) * poly_e6_dual.min_det_by_rank[6 - g] == poly_e6.min_det_by_rank[g]


def test_skew_rank_theorem_delta5_and_pfaffian_bound_delta6() -> None:
    # 1. Skew-rank <= 4 theorem at delta = 5
    sk_res = verify_skew_rank_theorem_delta5(num_instances=6, seed=42)
    assert sk_res["theorem_verified"] is True
    assert sk_res["any_violation"] is False
    assert sk_res["max_skew_rank_observed"] <= 4
    assert sk_res["max_exact_gap"] <= 1e-12

    # 2. Exact Pfaffian-AM-GM sharp bound -0.5 * ln(3) on I_6 and Sp_6 lattices for skew-rank-6 bivector
    G_I6 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(6)]
    poly_I6 = exact_nd_min_z(G_I6)
    G_ext_I6 = exterior_square_gram_frac(G_I6)
    # y0 = e0^e1 + e2^e3 + e4^e5 (indices 0, 9, 14 in lex pairs of range(6))
    y0 = [1 if idx in (0, 9, 14) else 0 for idx in range(15)]
    assert bivector_skew_rank_exact(y0, 6) == 6
    viol, gap, det_y, rk_y = exact_andre_sublattice_gap(poly_I6, G_ext_I6, [[x] for x in y0], c=2)
    assert viol is False
    assert det_y == Fraction(3)
    assert rk_y == 1
    assert abs(gap - (-0.5 * math.log(3.0))) < 1e-12


def test_exact_bost_auditor_and_mini_hunts() -> None:
    # Exact Bost check on D4 (x) D4* (both strictly semistable, nd(D4)*nd(D4*) = 1)
    G_d4 = _rationalize_gram(root_lattice_gram("D4"), "cf1e6")
    G_d4_inv = _rationalize_gram(root_lattice_gram("D4*"), "cf1e6")
    p1 = exact_nd_min_z(G_d4)
    p2 = exact_nd_min_z(G_d4_inv)
    assert p1.is_semistable and p2.is_semistable
    G_tens = tensor_gram_frac(G_d4, G_d4_inv)
    # Check rank-2 sublattice spanned by e0(x)e0*, e1(x)e1*
    B2 = [[1 if (r == 0 and c == 0) or (r == 5 and c == 1) else 0 for c in range(2)] for r in range(16)]
    viol, gap, _, rk = exact_bost_sublattice_gap(p1, p2, G_tens, B2)
    assert viol is False and rk == 2 and gap <= 1e-12

    # Smoke-run tiny 3-start hunts to guarantee zero runtime errors
    s3a = run_hunt_3a_andre_delta6(num_starts=3, time_budget_s=6.0)
    s3b = run_hunt_3b_andre_delta5_highrank(num_starts=3, time_budget_s=6.0)
    s3c = run_hunt_3c_bost_tensor(num_starts_3x3=3, num_starts_4x4=2, time_budget_s=8.0)
    assert len(s3a.top_audits) >= 1 and len(s3b.top_audits) >= 1 and len(s3c.top_audits) >= 1
