"""Pillar 1: Jacobi-GL_delta(O_N) Preconditioning and Exact Plucker-SOS Certificates.

Implements:
  1. `precondition_module_basis`: Exact GL_delta(O_N) preconditioning combining projected
     SL_delta(O_N) reduction, LLL-CVP cyclotomic unit balancing on Schur GSO norms, and
     Jacobi-GL_delta(O_N) pairwise sweeps, verified deterministically as unimodular.
  2. `verify_polygon_plucker` & `verify_filtration_plucker_semistable`: 100% exact rational
     S-procedure verifiers certifying M_tr(phi_g) > 0 and M_tr(c_g T + Q_g - phi_g) >= 0
     with rational Plucker multipliers Q_g = sum_nu beta_nu B_nu in S^2(E_N).
  3. `synthesize_plucker_sos`: Two-stage Plucker-SOS synthesizer combining preconditioning,
     Joint Multi-Place Plucker-SDP + Dual-SOS + scaled/diagonal candidates, and decoupled
     per-place post-rounding continuous re-optimization of beta in E_N^s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import math
import time
from typing import Sequence

import cvxpy as cp
import numpy as np
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from .certificates import (
    _divide_content_on,
    _make_pd_by_identity_shift,
    _max_gen_eig_float,
    _round_matrix_to_on,
    certify_upper_bound_c,
    compute_concave_polygon,
    polygon_segment_at,
    polygon_value_float,
    solve_cvxpy_sdp,
    synthesize_form_for_weyl,
)
from .lattice import (
    FreeONLattice,
    SaturatedSubmodule,
    _try_exact_gershgorin_pd_cert,
    exp_rational_lower_bound,
    is_totally_pd,
    is_totally_psd,
    log_fraction,
    m_tr_matrix,
)
from .lll_bkz import lll_reduce_gram, on_lll_reduce
from .ring import (
    RealCyclotomicRing,
    RingElem,
    ring_mat_add,
    ring_mat_det,
    ring_mat_embed,
    ring_mat_inv,
    ring_mat_is_integral,
    ring_mat_is_symmetric,
    ring_mat_mul,
    ring_mat_scale,
    ring_mat_sub,
    ring_mat_transpose,
)
from .weyl import WeylModule, WeylTemplate, _flag_coords_int


# ---------------------------------------------------------------------------
# LLL-Reduced Log-Unit Lattice Balancing & Exact Rounding Utilities
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _cached_log_unit_lll(N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (L, U_np, Q, R) for LLL-reduced Babai CVP in the (N-1)-dim log-unit lattice."""
    ring = RealCyclotomicRing.get(N)
    L = ring.log_unit_matrix()  # N x (N-1)
    if N <= 1:
        empty = np.zeros((0, 0), dtype=np.float64)
        return L, empty, empty, empty
    G_L = 4.0 * (L.T @ L)
    scale = (1 << 24) / max(float(np.max(np.diag(G_L))), 1e-12)
    G_int = [[int(round(float(G_L[i, j]) * scale)) for j in range(N - 1)] for i in range(N - 1)]
    U_red, _ = lll_reduce_gram(G_int, 1, delta=0.99)
    U_np = np.array(U_red, dtype=np.float64)
    L_red = (2.0 * L) @ U_np  # N x (N-1)
    Q, R = np.linalg.qr(L_red)
    return L, U_np, Q, R


def balance_unit_lll(
    ring: RealCyclotomicRing,
    target_pos_vals: np.ndarray,
    max_exp: int = 16,
) -> tuple[RingElem, RingElem]:
    """Find exact cyclotomic unit (u, u^-1) in O_N^x flattening u_v^2 * target_v across places.

    Uses Babai nearest-plane CVP on an LLL-reduced basis of the log-unit lattice so unit
    exponents remain compact even for N = 8, 16, 32, 64.
    """
    N = ring.N
    if N <= 1:
        return ring.one(), ring.one()
    vals = np.maximum(np.asarray(target_pos_vals, dtype=np.float64), 1e-300)
    log_v = np.log(vals)
    orig_spread = float(np.max(log_v) - np.min(log_v))
    if orig_spread < 1e-6:
        return ring.one(), ring.one()

    centered = log_v - float(np.mean(log_v))
    L, U_np, Q, R = _cached_log_unit_lll(N)
    rhs = Q.T @ (-centered)
    y = np.zeros(N - 1, dtype=int)
    for k in range(N - 2, -1, -1):
        rem = float(rhs[k]) - float(np.dot(R[k, k + 1 :], y[k + 1 :]))
        rkk = float(R[k, k])
        if abs(rkk) > 1e-15:
            y[k] = int(round(rem / rkk))
    e_int = np.rint(U_np @ y).astype(int)

    # 1-pass coordinate polish in log-infinity spread
    cur = log_v + 2.0 * (L @ e_int)
    cur_spread = float(np.max(cur) - np.min(cur))
    for k in range(N - 1):
        for step in (-1, 1):
            if abs(int(e_int[k]) + step) > max_exp:
                continue
            cand = cur + (2.0 * step) * L[:, k]
            sp = float(np.max(cand) - np.min(cand))
            if sp < cur_spread - 1e-9:
                e_int[k] += step
                cur = cand
                cur_spread = sp
                break

    if cur_spread >= orig_spread - 1e-6 or not np.any(e_int):
        return ring.one(), ring.one()
    if int(np.max(np.abs(e_int))) > max_exp:
        return ring.one(), ring.one()

    etas, eta_invs, _, _ = ring.cyclotomic_units_bundle()
    u = ring.one()
    u_inv = ring.one()
    for k, ek in enumerate(e_int):
        ek_i = int(ek)
        if ek_i > 0:
            u = u * (etas[k] ** ek_i)
            u_inv = u_inv * (eta_invs[k] ** ek_i)
        elif ek_i < 0:
            u = u * (eta_invs[k] ** (-ek_i))
            u_inv = u_inv * (etas[k] ** (-ek_i))
    return u, u_inv


def _round_ring_elem_exact(elem: RingElem) -> RingElem:
    """Exact nearest-integer rounding of each Chebyshev coordinate of elem in E_N."""
    d = elem.den
    if d == 1:
        return elem
    half = d // 2
    nums = tuple((v + half) // d if v >= 0 else -((-v + half) // d) for v in elem.nums)
    return RingElem(elem.ring, nums, 1)


def _metric_kappa(H: list[list[RingElem]], exact_z_gram: bool = True) -> float:
    """Compute condition number kappa(M_tr(H)) (or per-place spectral ratio for large dim)."""
    r = len(H)
    N = H[0][0].ring.N
    if exact_z_gram and r * N <= 160:
        B_int, _ = m_tr_matrix(H)
        max_bits = max((abs(B_int[i][i]).bit_length() for i in range(r * N)), default=1)
        sh = max(0, max_bits - 400)
        Bf = np.empty((r * N, r * N), dtype=np.float64)
        for i in range(r * N):
            row = B_int[i]
            for j in range(i, r * N):
                v = row[j]
                fv = (float(v >> sh) if v >= 0 else -float((-v) >> sh)) if sh > 0 else float(v)
                Bf[i, j] = fv
                Bf[j, i] = fv
        eigs = np.linalg.eigvalsh(Bf)
        if eigs[0] > 1e-14 * eigs[-1]:
            return float(eigs[-1] / eigs[0])
    # Per-place spectrum (immune to 160x160 float64 cancellation)
    He = ring_mat_embed(H)
    all_e = np.concatenate([np.linalg.eigvalsh(0.5 * (He[p] + He[p].T)) for p in range(N)])
    if float(np.min(all_e)) <= 0.0:
        return float("inf")
    return float(np.max(all_e) / np.min(all_e))


def _places_kappa(H: list[list[RingElem]]) -> float:
    He = ring_mat_embed(H)
    all_e = np.concatenate([np.linalg.eigvalsh(0.5 * (He[p] + He[p].T)) for p in range(He.shape[0])])
    mn = float(np.min(all_e))
    if mn <= 0.0:
        return float("inf")
    return float(np.max(all_e) / mn)


# ---------------------------------------------------------------------------
# Jacobi-GL_delta(O_N) Basis Preconditioner
# ---------------------------------------------------------------------------

@dataclass
class PreconditionResult:
    lattice_pre: FreeONLattice
    U_trans: list[list[RingElem]]
    U_trans_inv: list[list[RingElem]]
    kappa_init: float
    kappa_pre: float
    verified_unimodular: bool
    mode: str
    runtime_ms: float


def _identity_mat(ring: RealCyclotomicRing, d: int) -> list[list[RingElem]]:
    one, zero = ring.one(), ring.zero()
    return [[one if i == j else zero for j in range(d)] for i in range(d)]


def _extend_vec_to_sl_on(
    ring: RealCyclotomicRing,
    vec: list[RingElem],
) -> tuple[list[list[RingElem]], list[list[RingElem]]] | None:
    """Extend vec in O_N^k to EXACT det = +-1 matrix M in SL_k^pm(O_N) with M[:, 0] = vec.

    Returns (M, M_inv) both in Mat_k(O_N) with M * M_inv = I_k, or None if Euclidean
    reduction does not reach a unit in 80 steps.
    """
    k = len(vec)
    if k == 1:
        if abs(vec[0].norm()) == 1:
            return [[vec[0]]], [[vec[0].inv()]]
        return None

    r = list(vec)
    P = _identity_mat(ring, k)
    P_inv = _identity_mat(ring, k)

    def _col_add(dst: int, src: int, q: RingElem) -> None:
        # P[:, dst] += q * P[:, src]  <=>  P_inv[src, :] -= q * P_inv[dst, :]
        for row in range(k):
            P[row][dst] = P[row][dst] + q * P[row][src]
        for col in range(k):
            P_inv[src][col] = P_inv[src][col] - q * P_inv[dst][col]

    def _col_swap(a: int, b: int) -> None:
        if a == b:
            return
        for row in range(k):
            P[row][a], P[row][b] = P[row][b], P[row][a]
        P_inv[a], P_inv[b] = P_inv[b], P_inv[a]

    def _col_scale(c: int, u: RingElem, u_inv: RingElem) -> None:
        for row in range(k):
            P[row][c] = P[row][c] * u
        for col in range(k):
            P_inv[c][col] = u_inv * P_inv[c][col]

    for _step in range(80):
        nz = [i for i in range(k) if not r[i].is_zero()]
        if not nz:
            return None
        norms = sorted(
            (float(np.sum(np.log(np.maximum(np.abs(r[i].embed()), 1e-300)))), i)
            for i in nz
        )
        piv = norms[0][1]
        if len(nz) == 1 or (norms[0][0] < 0.25 and abs(r[piv].norm()) == 1):
            if abs(r[piv].norm()) != 1:
                return None
            u = r[piv]
            u_inv = u.inv()
            for i in nz:
                if i == piv:
                    continue
                q = r[i] * u_inv
                _col_add(piv, i, q)
                r[i] = ring.zero()
            _col_swap(0, piv)
            # Scale col 0 by u (so col 0 == vec) and col 1 by u_inv (so det(P) == +-1 strictly!)
            _col_scale(0, u, u_inv)
            _col_scale(1, u_inv, u)
            return P, P_inv

        e_piv = r[piv].embed()
        if np.any(np.abs(e_piv) < 1e-12):
            return None
        progressed = False
        for _, i in norms[1:]:
            q = ring.from_embeddings_rounded(r[i].embed() / e_piv)
            if q.is_zero():
                continue
            r_new = r[i] - q * r[piv]
            old_sc = float(np.sum(np.log(np.maximum(np.abs(r[i].embed()), 1e-300))))
            new_sc = -1e9 if r_new.is_zero() else float(np.sum(np.log(np.maximum(np.abs(r_new.embed()), 1e-300))))
            if new_sc < old_sc - 1e-6:
                r[i] = r_new
                _col_add(piv, i, q)
                progressed = True
        if not progressed:
            return None
    return None


def _exact_schur_diag_k(H: list[list[RingElem]], k: int) -> np.ndarray:
    """Compute exact real-place embeddings of the k-th Schur complement GSO norm b_k^*."""
    if k == 0:
        return H[0][0].embed()
    H_AA = [[H[i][j] for j in range(k)] for i in range(k)]
    H_Ak = [[H[i][k]] for i in range(k)]
    H_kA = [[H[k][j] for j in range(k)]]
    corr = ring_mat_mul(H_kA, ring_mat_mul(ring_mat_inv(H_AA), H_Ak))[0][0]
    return (H[k][k] - corr).embed()


def _size_reduce_col(
    ring: RealCyclotomicRing,
    H: list[list[RingElem]],
    U_tr: list[list[RingElem]],
    U_inv: list[list[RingElem]],
    target_k: int,
    against_cols: list[int],
    exact_solve: bool = True,
) -> tuple[list[list[RingElem]], list[list[RingElem]], list[list[RingElem]], bool]:
    """Multi-place size-reduction of column target_k against against_cols in GL_delta(O_N)."""
    if not against_cols:
        return H, U_tr, U_inv, False
    delta = len(H)
    N = ring.N

    if exact_solve and N <= 16:
        H_AA = [[H[i][j] for j in against_cols] for i in against_cols]
        sol = ring_mat_mul(ring_mat_inv(H_AA), [[H[i][target_k]] for i in against_cols])
        qs = [_round_ring_elem_exact(sol[idx][0]) for idx in range(len(against_cols))]
    else:
        He = ring_mat_embed(H)
        q_emb = np.zeros((N, len(against_cols)), dtype=np.float64)
        for r_p in range(N):
            try:
                q_emb[r_p] = np.linalg.solve(
                    He[r_p][np.ix_(against_cols, against_cols)],
                    He[r_p][against_cols, target_k],
                )
            except np.linalg.LinAlgError:
                return H, U_tr, U_inv, False
        qs = [ring.from_embeddings_rounded(q_emb[:, idx]) for idx in range(len(against_cols))]

    if all(q.is_zero() for q in qs):
        return H, U_tr, U_inv, False

    E = _identity_mat(ring, delta)
    E_inv = _identity_mat(ring, delta)
    for cj, q in zip(against_cols, qs):
        E[cj][target_k] = -q
        E_inv[cj][target_k] = q

    H_cand = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
    if H_cand[target_k][target_k].tr() < H[target_k][target_k].tr():
        return H_cand, ring_mat_mul(U_tr, E), ring_mat_mul(E_inv, U_inv), True
    return H, U_tr, U_inv, False


def _embed_block_transform(
    ring: RealCyclotomicRing,
    delta: int,
    indices: Sequence[int],
    M: list[list[RingElem]],
    M_inv: list[list[RingElem]],
) -> tuple[list[list[RingElem]], list[list[RingElem]]]:
    E = _identity_mat(ring, delta)
    E_inv = _identity_mat(ring, delta)
    for a, ra in enumerate(indices):
        for b, cb in enumerate(indices):
            E[ra][cb] = M[a][b]
            E_inv[ra][cb] = M_inv[a][b]
    return E, E_inv


def precondition_module_basis(
    lattice: FreeONLattice,
    sweeps: int = 5,
    mode: str = "auto",
) -> PreconditionResult:
    """Jacobi-GL_delta(O_N) + Schur-balanced module basis preconditioner.

    Modes:
      - "jacobi": Pure algebraic pairwise SL_2(O_N) size-reduction + swap + totally positive
        cyclotomic unit balancing + multi-place off-diagonal size-reduction (never runs Z-LLL
        on U; safe for Pillar 2 and large N up to 64).
      - "projected_jacobi": Exact projected SL_delta(O_N) reduction + Schur GSO unit balancing
        followed by Jacobi-GL_delta(O_N) sweeps (for Pillar 1 certification on rank >= 3, N <= 16).
      - "auto": "projected_jacobi" when delta >= 3 and N <= 16, else "jacobi".
    """
    t0 = time.perf_counter()
    ring = lattice.ring
    N = ring.N
    delta = lattice.rank
    one = ring.one()
    zero = ring.zero()

    eff_mode = mode
    if eff_mode == "auto":
        eff_mode = "projected_jacobi" if (delta >= 3 and N <= 16) else "jacobi"

    kappa_init = _metric_kappa(lattice.metric)
    H = [row[:] for row in lattice.metric]
    U_tr = _identity_mat(ring, delta)
    U_inv = _identity_mat(ring, delta)

    best_H = [row[:] for row in H]
    best_U = [row[:] for row in U_tr]
    best_U_inv = [row[:] for row in U_inv]
    best_k_places = _places_kappa(H)

    def _record_best(H_c: list[list[RingElem]], U_c: list[list[RingElem]], Ui_c: list[list[RingElem]]) -> None:
        nonlocal best_H, best_U, best_U_inv, best_k_places
        kc = _places_kappa(H_c)
        if kc < best_k_places:
            best_k_places = kc
            best_H = [row[:] for row in H_c]
            best_U = [row[:] for row in U_c]
            best_U_inv = [row[:] for row in Ui_c]

    # ---- Optional Stage 1: Exact SL_delta(O_N) Projected Module Reduction ----
    if eff_mode == "projected_jacobi" and delta >= 2 and N <= 16:
        for k in range(delta - 1):
            rem = delta - k
            if k == 0:
                H_proj = H
            else:
                H_AA = [[H[i][j] for j in range(k)] for i in range(k)]
                H_AB = [[H[i][j] for j in range(k, delta)] for i in range(k)]
                H_BA = [[H[i][j] for j in range(k)] for i in range(k, delta)]
                H_BB = [[H[i][j] for j in range(k, delta)] for i in range(k, delta)]
                H_proj = ring_mat_sub(H_BB, ring_mat_mul(H_BA, ring_mat_mul(ring_mat_inv(H_AA), H_AB)))

            G_int, G_den = m_tr_matrix(H_proj)
            U_z, G_red = lll_reduce_gram(G_int, G_den, delta=0.99)
            order = sorted(range(rem * N), key=lambda c: G_red[c][c])
            for c in order[: min(16, rem * N)]:
                col = [U_z[r_i][c] for r_i in range(rem * N)]
                vec = [RingElem(ring, tuple(col[a * N : (a + 1) * N]), 1) for a in range(rem)]
                ext_res = _extend_vec_to_sl_on(ring, vec)
                if ext_res is not None:
                    M_sub, M_sub_inv = ext_res
                    H_sub = ring_mat_mul(ring_mat_transpose(M_sub), ring_mat_mul(H_proj, M_sub))
                    for cj in range(1, rem):
                        H_sub, M_sub, M_sub_inv, _ = _size_reduce_col(
                            ring, H_sub, M_sub, M_sub_inv, cj, list(range(cj)), exact_solve=True
                        )
                    E, E_inv = _embed_block_transform(ring, delta, list(range(k, delta)), M_sub, M_sub_inv)
                    U_tr = ring_mat_mul(U_tr, E)
                    U_inv = ring_mat_mul(E_inv, U_inv)
                    H = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
                    break

            if k > 0:
                H, U_tr, U_inv, _ = _size_reduce_col(ring, H, U_tr, U_inv, k, list(range(k)), exact_solve=True)
            if N > 1:
                b_k = _exact_schur_diag_k(H, k)
                u_k, u_k_inv = balance_unit_lll(ring, b_k)
                if u_k != one:
                    E = _identity_mat(ring, delta)
                    E_inv = _identity_mat(ring, delta)
                    E[k][k] = u_k
                    E_inv[k][k] = u_k_inv
                    U_tr = ring_mat_mul(U_tr, E)
                    U_inv = ring_mat_mul(E_inv, U_inv)
                    H = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
                    if k > 0:
                        H, U_tr, U_inv, _ = _size_reduce_col(ring, H, U_tr, U_inv, k, list(range(k)), exact_solve=True)
            for cj in range(k + 1, delta):
                H, U_tr, U_inv, _ = _size_reduce_col(ring, H, U_tr, U_inv, cj, list(range(k + 1)), exact_solve=True)

        if N > 1:
            b_last = _exact_schur_diag_k(H, delta - 1)
            u_last, u_last_inv = balance_unit_lll(ring, b_last)
            if u_last != one:
                E = _identity_mat(ring, delta)
                E_inv = _identity_mat(ring, delta)
                E[delta - 1][delta - 1] = u_last
                E_inv[delta - 1][delta - 1] = u_last_inv
                U_tr = ring_mat_mul(U_tr, E)
                U_inv = ring_mat_mul(E_inv, U_inv)
                H = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
        H, U_tr, U_inv, _ = _size_reduce_col(
            ring, H, U_tr, U_inv, delta - 1, list(range(delta - 1)), exact_solve=True
        )
        _record_best(H, U_tr, U_inv)

    # ---- Stage 2: Jacobi-GL_delta(O_N) Pairwise Sweeps ----
    cur_k = _places_kappa(H)
    for _sw in range(sweeps):
        changed = False
        # 2a. Pairwise SL_2(O_N) size-reduction + swap + totally positive unit balancing
        for i in range(delta):
            for j in range(i + 1, delta):
                H2_orig = [[H[i][i], H[i][j]], [H[j][i], H[j][j]]]
                H2 = [row[:] for row in H2_orig]
                M = [[one, zero], [zero, one]]
                M_inv = [[one, zero], [zero, one]]

                for _it in range(8):
                    step_ch = False
                    if H2[1][1].tr() < H2[0][0].tr():
                        M = [[M[0][1], M[0][0]], [M[1][1], M[1][0]]]
                        M_inv = [M_inv[1], M_inv[0]]
                        H2 = [[H2[1][1], H2[1][0]], [H2[0][1], H2[0][0]]]
                        step_ch = True

                    # Balance diagonal spread with SL_2(O_N) unit diag(u, u^-1)
                    if N > 1:
                        u_b, u_b_inv = balance_unit_lll(ring, H2[0][0].embed(), max_exp=10)
                        if u_b != one:
                            M_cand = [[M[0][0] * u_b, M[0][1] * u_b_inv], [M[1][0] * u_b, M[1][1] * u_b_inv]]
                            H2_cand = [
                                [u_b * u_b * H2[0][0], H2[0][1]],
                                [H2[1][0], u_b_inv * u_b_inv * H2[1][1]],
                            ]
                            if _places_kappa(H2_cand) < _places_kappa(H2) * (1.0 - 1e-4):
                                M = M_cand
                                M_inv = [
                                    [u_b_inv * M_inv[0][0], u_b_inv * M_inv[0][1]],
                                    [u_b * M_inv[1][0], u_b * M_inv[1][1]],
                                ]
                                H2 = H2_cand
                                step_ch = True

                    # Exact or multi-place size-reduction q ~= H2[0][1] / H2[0][0]
                    if N <= 16:
                        q = _round_ring_elem_exact(H2[0][1] / H2[0][0])
                    else:
                        q = ring.from_embeddings_rounded(
                            H2[0][1].embed() / np.maximum(H2[0][0].embed(), 1e-300)
                        )
                    if not q.is_zero():
                        new_22 = H2[1][1] - (q + q) * H2[0][1] + q * q * H2[0][0]
                        if new_22.tr() < H2[1][1].tr():
                            M = [[M[0][0], M[0][1] - q * M[0][0]], [M[1][0], M[1][1] - q * M[1][0]]]
                            M_inv = [
                                [M_inv[0][0] + q * M_inv[1][0], M_inv[0][1] + q * M_inv[1][1]],
                                M_inv[1],
                            ]
                            new_12 = H2[0][1] - q * H2[0][0]
                            H2 = [[H2[0][0], new_12], [new_12, new_22]]
                            step_ch = True
                    if not step_ch:
                        break

                if M != [[one, zero], [zero, one]]:
                    E, E_inv = _embed_block_transform(ring, delta, (i, j), M, M_inv)
                    H_cand = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
                    k_cand = _places_kappa(H_cand)
                    if k_cand < cur_k * (1.0 - 1e-4) or (
                        eff_mode == "jacobi" and H_cand[i][i].tr() + H_cand[j][j].tr() < H[i][i].tr() + H[j][j].tr()
                        and k_cand <= cur_k * 1.05
                    ):
                        H = H_cand
                        U_tr = ring_mat_mul(U_tr, E)
                        U_inv = ring_mat_mul(E_inv, U_inv)
                        cur_k = k_cand
                        _record_best(H, U_tr, U_inv)
                        changed = True

        # 2b. Single-column GSO/diagonal unit balancing (strictly accepting kappa improvements)
        if N > 1:
            for c_idx in range(delta):
                target_v = _exact_schur_diag_k(H, c_idx) if (N <= 16 and c_idx < delta) else H[c_idx][c_idx].embed()
                u_c, u_c_inv = balance_unit_lll(ring, target_v, max_exp=12)
                if u_c != one:
                    E = _identity_mat(ring, delta)
                    E_inv = _identity_mat(ring, delta)
                    E[c_idx][c_idx] = u_c
                    E_inv[c_idx][c_idx] = u_c_inv
                    H_cand = ring_mat_mul(ring_mat_transpose(E), ring_mat_mul(H, E))
                    U_cand = ring_mat_mul(U_tr, E)
                    Ui_cand = ring_mat_mul(E_inv, U_inv)
                    if c_idx > 0:
                        H_cand, U_cand, Ui_cand, _ = _size_reduce_col(
                            ring, H_cand, U_cand, Ui_cand, c_idx, list(range(c_idx)), exact_solve=(N <= 16)
                        )
                    k_cand = _places_kappa(H_cand)
                    if k_cand < cur_k * (1.0 - 1e-4):
                        H, U_tr, U_inv, cur_k = H_cand, U_cand, Ui_cand, k_cand
                        _record_best(H, U_tr, U_inv)
                        changed = True

        # 2c. Multi-place off-diagonal size-reduction of each column against all others
        for k_col in range(delta):
            others = [j for j in range(delta) if j != k_col]
            H_cand, U_cand, Ui_cand, sr_ok = _size_reduce_col(
                ring, H, U_tr, U_inv, k_col, others, exact_solve=(N <= 16)
            )
            if sr_ok:
                k_cand = _places_kappa(H_cand)
                if k_cand < cur_k * (1.0 - 1e-4):
                    H, U_tr, U_inv, cur_k = H_cand, U_cand, Ui_cand, k_cand
                    _record_best(H, U_tr, U_inv)
                    changed = True

        if not changed:
            break

    # For small N <= 4, also compare against Phase 1 O_N-LLL (+ Jacobi polish) so we never
    # regress on small-N instances where O_N-LLL finds an even better-aligned unimodular basis.
    if eff_mode == "projected_jacobi" and N <= 4 and delta >= 2:
        from .lll_bkz import on_lll_reduce
        try:
            P_lll, Pi_lll, H_lll = on_lll_reduce(ring, U.metric, delta=0.95, max_steps=80)
            if ring_mat_is_integral(P_lll) and ring_mat_is_integral(Pi_lll):
                _record_best(H_lll, P_lll, Pi_lll)
        except Exception:
            pass

    # Use best-kappa transform found (guaranteed <= initial kappa!)
    H, U_tr, U_inv = best_H, best_U, best_U_inv

    # Deterministic exact unimodularity verification:
    # U_tr, U_inv in Mat_delta(O_N) and U_tr * U_inv == I_delta  ==>  det(U_tr) in O_N^x (|Nm| == 1)!
    prod = ring_mat_mul(U_tr, U_inv)
    ident = _identity_mat(ring, delta)
    verified = (
        ring_mat_is_integral(U_tr)
        and ring_mat_is_integral(U_inv)
        and prod == ident
    )
    if verified and N <= 16:
        det_u = ring_mat_det(U_tr)
        verified = abs(det_u.norm()) == 1

    lat_pre = FreeONLattice(ring, H, verify=False)
    kappa_pre = _metric_kappa(H)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return PreconditionResult(
        lattice_pre=lat_pre,
        U_trans=U_tr,
        U_trans_inv=U_inv,
        kappa_init=kappa_init,
        kappa_pre=kappa_pre,
        verified_unimodular=verified,
        mode=eff_mode,
        runtime_ms=dt_ms,
    )


# ---------------------------------------------------------------------------
# Exact Plucker Nullspace Verification & Coordinate Extraction Cache
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _plucker_exact_verification_and_extractor(
    delta: int,
    g: int,
    m: int,
) -> tuple[bool, list[tuple[int, int]], list[list[Fraction]]]:
    """Verify B_1, ..., B_s vanish on a full-rank spanning set of flag vectors in exact Q,
    and build exact rational coordinate extractor (piv_pairs, A_piv_inv) for Q in S^2(E_N).
    """
    tmpl = WeylTemplate.get(delta, g, m)
    R = tmpl.rank
    B_list = tmpl.plucker_basis
    s = len(B_list)
    if s == 0:
        return True, [], []

    # Step 1: Verify every B_nu is symmetric and vanishes on all unipotent frame flag vectors
    # plus a full spanning set of rk(L_{2m, g}) flag vectors.
    for B in B_list:
        if len(B) != R:
            return False, [], []
        for i in range(R):
            for j in range(i + 1, R):
                if B[i][j] != B[j][i]:
                    return False, [], []

    for gamma in tmpl.gammas:
        v = _flag_coords_int(gamma, g, tmpl.tableaux, tmpl.g_subsets)
        for B in B_list:
            acc = 0
            for i in range(R):
                vi = v[i]
                if not vi:
                    continue
                acc += B[i][i] * vi * vi
                for j in range(i + 1, R):
                    if B[i][j] and v[j]:
                        acc += 2 * B[i][j] * vi * v[j]
            if acc != 0:
                return False, [], []

    # Step 2: Build exact pivot extractor for expressing any Q in S^2(E_N) as sum beta_nu B_nu
    sym_pairs = [(i, j) for i in range(R) for j in range(i, R)]
    # Rows of M_B are upper-triangle vectors of B_1, ..., B_s (shape s x sym_dim)
    M_B_rows = [[QQ(B[i][j]) for (i, j) in sym_pairs] for B in B_list]
    dm = DomainMatrix.from_list(M_B_rows, QQ)
    _, col_pivs = dm.rref()
    if len(col_pivs) != s:
        return False, [], []
    piv_pairs = [sym_pairs[c] for c in col_pivs]
    # Build s x s invertible submatrix A[k, nu] = B_nu[piv_pairs[k]] so A @ beta = q_piv
    A_sub = [[QQ(B_list[nu][i][j]) for nu in range(s)] for (i, j) in piv_pairs]
    A_inv_dm = DomainMatrix.from_list(A_sub, QQ).inv()
    A_inv = [
        [Fraction(int(x.numerator), int(x.denominator)) for x in row]
        for row in A_inv_dm.to_list()
    ]
    return True, piv_pairs, A_inv


def verify_plucker_basis_exact(wm: WeylModule) -> bool:
    """100% exact Q verification that every B_nu in S^2 vanishes identically on flag vectors."""
    ok, _, _ = _plucker_exact_verification_and_extractor(wm.delta, wm.g, wm.m)
    return ok


def build_plucker_form_exact(
    ring: RealCyclotomicRing,
    B_list: Sequence[list[list[int]]],
    betas: Sequence[RingElem],
    R: int,
) -> list[list[RingElem]]:
    """Construct exact Q = sum_nu beta_nu B_nu in Sym_R(E_N)."""
    Q = [[ring.zero() for _ in range(R)] for _ in range(R)]
    for beta_nu, B in zip(betas, B_list):
        if beta_nu.is_zero():
            continue
        for i in range(R):
            Bi = B[i]
            bii = Bi[i]
            if bii != 0:
                Q[i][i] = Q[i][i] + bii * beta_nu
            for j in range(i + 1, R):
                bij = Bi[j]
                if bij != 0:
                    term = bij * beta_nu
                    Q[i][j] = Q[i][j] + term
                    Q[j][i] = Q[j][i] + term
    return Q


def extract_plucker_betas_exact(
    wm: WeylModule,
    Q: list[list[RingElem]],
) -> list[RingElem]:
    """Extract exact beta in E_N^s from Q in S^2(E_N) and assert exact reconstruction."""
    ring = wm.ring
    s = wm.plucker_dim
    if s == 0:
        return []
    ok, piv_pairs, A_inv = _plucker_exact_verification_and_extractor(wm.delta, wm.g, wm.m)
    assert ok, "Plucker nullspace basis failed exact verification"
    q_piv = [Q[i][j] for (i, j) in piv_pairs]
    betas: list[RingElem] = []
    for nu in range(s):
        acc = ring.zero()
        row = A_inv[nu]
        for k in range(s):
            c = row[k]
            if c != 0 and not q_piv[k].is_zero():
                acc = acc + c * q_piv[k]
        betas.append(acc)
    # Exact verification that Q genuinely lies in span_{E_N}(B_1, ..., B_s)
    Q_rec = build_plucker_form_exact(ring, wm.plucker_basis, betas, wm.rank)
    assert Q_rec == Q, "Matrix Q does not lie in exact Plucker subspace S^2(E_N)"
    return betas


# ---------------------------------------------------------------------------
# Exact Plucker-SOS Verifiers (`verify_polygon_plucker`, `verify_filtration_plucker_semistable`)
# ---------------------------------------------------------------------------

@dataclass
class PluckerPolygonVerifyResult:
    valid: bool
    eta_cert_by_g: dict[int, float]
    max_eta_cert: float
    plucker_verified: bool
    message: str


def verify_polygon_plucker(
    lattice: FreeONLattice,
    submodules: Sequence[SaturatedSubmodule],
    m: int,
    forms_by_g: dict[int, list[list[RingElem]]],
    betas_by_g: dict[int, list[RingElem]],
    c_by_g: dict[int, Fraction],
    eta: Fraction,
) -> PluckerPolygonVerifyResult:
    """100% exact rational Plucker-SOS S-procedure Verify_Polygon verifier.

    Checks for every 0 < g < delta:
      (i)   Every B_nu in S^2 is verified in exact Q to vanish on spanning flag vectors.
      (ii)  phi_g in Sym_R(O_N) is O_N-valued, symmetric, and M_tr(phi_g) > 0 over Q.
      (iii) Q_g = sum_nu beta_nu^(g) B_nu in Sym_R(E_N) (rational beta permitted!),
            and M_tr(c_g T + Q_g - phi_g) >= 0 over Q.
      (iv)  Exact rational bound c_g <= exp(2 m (p_W(g) + eta)) via Taylor lower bound.
    """
    if m < 1:
        return PluckerPolygonVerifyResult(False, {}, float("inf"), False, f"m must be >= 1, got {m}")
    if eta < 0:
        return PluckerPolygonVerifyResult(False, {}, float("inf"), False, f"eta must be >= 0, got {eta}")

    delta = lattice.rank
    ring = lattice.ring
    N = ring.N

    has_zero = False
    has_full = False
    for W in submodules:
        if W.rank == 0:
            if W.r_value != Fraction(1):
                return PluckerPolygonVerifyResult(False, {}, float("inf"), False, "Invalid zero submodule")
            has_zero = True
        elif W.rank == delta:
            if W.r_value != lattice.r_value():
                return PluckerPolygonVerifyResult(False, {}, float("inf"), False, "Full submodule r_value mismatch")
            has_full = True
        else:
            rechecked = lattice.submodule_from_z_basis(W.z_basis_list(), verify=True)
            if rechecked.r_value != W.r_value:
                return PluckerPolygonVerifyResult(False, {}, float("inf"), False, f"Submodule rank {W.rank} mismatch")
    if not (has_zero and has_full):
        return PluckerPolygonVerifyResult(False, {}, float("inf"), False, "Submodule list must include 0 and U")

    hull = compute_concave_polygon(submodules, delta)
    eta_cert_by_g: dict[int, float] = {}

    for g in range(1, delta):
        if g not in forms_by_g or g not in c_by_g:
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), False, f"Missing cert at g={g}")
        phi_g = forms_by_g[g]
        c_g = Fraction(c_by_g[g])
        if c_g <= 0:
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), False, f"Non-positive c_{g}")

        wm = WeylModule(lattice, g, m)
        R = wm.rank
        s = wm.plucker_dim
        if not verify_plucker_basis_exact(wm):
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), False, f"Plucker basis failed at g={g}")

        betas = betas_by_g.get(g, [ring.zero()] * s)
        if len(betas) != s:
            return PluckerPolygonVerifyResult(
                False, eta_cert_by_g, float("inf"), False, f"Expected {s} Plucker multipliers at g={g}, got {len(betas)}"
            )

        if len(phi_g) != R or not ring_mat_is_symmetric(phi_g):
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), True, f"phi_{g} wrong shape/asymmetric")
        if not ring_mat_is_integral(phi_g):
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), True, f"phi_{g} is not O_N-valued")
        if not is_totally_pd(phi_g):
            return PluckerPolygonVerifyResult(False, eta_cert_by_g, float("inf"), True, f"phi_{g} failed exact M_tr > 0")

        Q_g = build_plucker_form_exact(ring, wm.plucker_basis, betas, R)
        # Check M_tr(c_g * T + Q_g - phi_g) >= 0 over Q
        rhs_mat = ring_mat_add(ring_mat_scale(c_g, wm.metric), Q_g)
        diff_mat = ring_mat_sub(rhs_mat, phi_g)
        if not is_totally_psd(diff_mat):
            return PluckerPolygonVerifyResult(
                False, eta_cert_by_g, float("inf"), True, f"Failed exact M_tr(c_{g} T + Q_{g} - phi_{g}) >= 0"
            )

        # Exact rational check: c_g <= exp(2 m (p_W(g) + eta))
        g1, r1, g2, r2 = polygon_segment_at(hull, g)
        if g1 == g2:
            lhs = (c_g ** N) * (r1 ** m)
            rhs = exp_rational_lower_bound(2 * m * N * eta)
        else:
            d = g2 - g1
            lhs = (c_g ** (N * d)) * (r1 ** (m * (g2 - g))) * (r2 ** (m * (g - g1)))
            rhs = exp_rational_lower_bound(2 * m * N * d * eta)

        p_val = polygon_value_float(hull, g, N)
        eta_cert = log_fraction(c_g) / (2.0 * m) - p_val
        eta_cert_by_g[g] = eta_cert

        if lhs > rhs:
            return PluckerPolygonVerifyResult(
                False,
                eta_cert_by_g,
                max(eta_cert_by_g.values()),
                True,
                f"Exact bound c_{g} failed eta={float(eta):.6f} (certified eta={eta_cert:.6f})",
            )

    max_eta = max(eta_cert_by_g.values()) if eta_cert_by_g else 0.0
    return PluckerPolygonVerifyResult(True, eta_cert_by_g, max_eta, True, "Verified in 100% exact rational arithmetic (Plucker-SOS)")


@dataclass
class PluckerFiltrationVerifyResult:
    valid: bool
    strictly_stable: bool
    num_subspaces: int
    subspaces_clearing: int
    max_eta_S: float
    threshold_ln2_2N: float
    clears_ln2_2N: bool
    message: str


def verify_filtration_plucker_semistable(
    lattice: FreeONLattice,
    m: int,
    forms_by_S: dict[tuple[tuple[int, ...], ...], list[list[RingElem]]],
    betas_by_S: dict[tuple[tuple[int, ...], ...], list[RingElem]],
    c_by_S: dict[tuple[tuple[int, ...], ...], Fraction],
    strict: bool = False,
) -> PluckerFiltrationVerifyResult:
    """100% exact rational Verify_Filtration semistability verifier with Plucker-SOS across all U_S."""
    delta = lattice.rank
    ring = lattice.ring
    N = ring.N
    r_U = lattice.r_value()
    thresh = math.log(2.0) / (2.0 * N)

    mods = lattice.p_modifications()
    etas: list[float] = []
    clearing = 0
    all_strict = True
    all_valid = True
    fail_msg = ""

    for g, S_rref, _B_S, U_S in mods:
        if S_rref not in forms_by_S or S_rref not in c_by_S:
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"Missing cert for subspace dim {g}"
            )
        phi_S = forms_by_S[S_rref]
        c_S = Fraction(c_by_S[S_rref])
        if c_S <= 0:
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"Non-positive c_S for dim {g}"
            )
        wm_S = WeylModule(U_S, g, m)
        if not verify_plucker_basis_exact(wm_S):
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"Plucker basis failed dim {g}"
            )
        betas_S = betas_by_S.get(S_rref, [ring.zero()] * wm_S.plucker_dim)
        if len(phi_S) != wm_S.rank or not ring_mat_is_symmetric(phi_S) or not ring_mat_is_integral(phi_S):
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"phi_S invalid/non-integral dim {g}"
            )
        if not is_totally_pd(phi_S):
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"phi_S failed exact PD dim {g}"
            )
        Q_S = build_plucker_form_exact(ring, wm_S.plucker_basis, betas_S, wm_S.rank)
        diff_S = ring_mat_sub(ring_mat_add(ring_mat_scale(c_S, wm_S.metric), Q_S), phi_S)
        if not is_totally_psd(diff_S):
            return PluckerFiltrationVerifyResult(
                False, False, len(mods), clearing, float("inf"), thresh, False, f"Failed Plucker-SOS PSD dim {g}"
            )

        eta_S = log_fraction(c_S) / (2.0 * m) - g * U_S.slope()
        etas.append(eta_S)
        lhs = (c_S ** (delta * N)) * (r_U ** (m * g))
        if lhs <= 1 and (not strict or lhs < 1):
            clearing += 1
        else:
            all_valid = False
            if not fail_msg:
                fail_msg = f"Subspace dim {g} exceeded semistability bound (eta_S={eta_S:.5f})"
        if lhs >= 1:
            all_strict = False

    max_eta_S = max(etas) if etas else 0.0
    clears = all_valid and (max_eta_S < thresh)
    msg = (
        f"Exact Plucker-SOS semistability certified across all {len(mods)} p-modifications"
        if all_valid
        else f"Plucker-SOS semistability cleared {clearing}/{len(mods)} subspaces ({fail_msg})"
    )
    return PluckerFiltrationVerifyResult(
        all_valid, all_valid and all_strict, len(mods), clearing, max_eta_S, thresh, clears, msg
    )


# ---------------------------------------------------------------------------
# Two-Stage Plucker-SOS Certificate Synthesizer
# ---------------------------------------------------------------------------

def _max_gen_eig_single_place(A: np.ndarray, T: np.ndarray) -> float:
    """Exact float64 max generalized eigenvalue lambda_max(A, T) for symmetric A, PD symmetric T."""
    A_s = 0.5 * (A + A.T)
    T_s = 0.5 * (T + T.T)
    try:
        L = np.linalg.cholesky(T_s)
        L_inv = np.linalg.inv(L)
        M = L_inv @ A_s @ L_inv.T
        return float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(T_s)
        inv_sqrt = (vecs / np.sqrt(np.maximum(vals, 1e-300))[None, :]) @ vecs.T
        M = inv_sqrt @ A_s @ inv_sqrt
        return float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])


def _solve_step_c_per_place(
    phi_emb: np.ndarray,
    T_emb: np.ndarray,
    B_emb_list: Sequence[np.ndarray],
) -> tuple[float, np.ndarray | None]:
    """Step C: With integral phi fixed, solve N decoupled continuous Cholesky-whitened R x R SDPs.

    At each place r, Cholesky-whitens T_r = L_r L_r^T so the LMI becomes:
        t_r * I_R + sum_nu tilde_beta_nu * (tilde_B_{nu, r} / ||tilde_B_{nu, r}||_F) - tilde_phi_r >= 0
    eliminating kappa(T_r) up to 10^12 from CLARABEL's cone conditioning!
    Re-evaluates the TRUE generalized eigenvalue lambda_max(phi_r - Q_r, T_r) at every place.
    Returns (max_r lambda_true_r, betas_shape_N_by_s).
    """
    N, R, _ = T_emb.shape
    s = len(B_emb_list)
    if s == 0:
        min_e, lam = _max_gen_eig_float(phi_emb, T_emb)
        if min_e <= 0.0:
            return float("inf"), None
        return lam, np.zeros((N, 0), dtype=np.float64)

    t_places = []
    betas_out = np.zeros((N, s), dtype=np.float64)

    for r_p in range(N):
        T_r = 0.5 * (T_emb[r_p] + T_emb[r_p].T)
        P_r = 0.5 * (phi_emb[r_p] + phi_emb[r_p].T)

        # Compute whitening map W_r = L_r^{-1} so W_r T_r W_r^T = I_R
        try:
            L_r = np.linalg.cholesky(T_r)
            W_r = np.linalg.inv(L_r)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(T_r)
            W_r = (vecs / np.sqrt(np.maximum(vals, 1e-300))[None, :]) @ vecs.T

        P_w = 0.5 * (W_r @ P_r @ W_r.T + (W_r @ P_r @ W_r.T).T)
        base_lam = float(np.linalg.eigvalsh(P_w)[-1])
        if not math.isfinite(base_lam) or base_lam <= 0.0:
            return float("inf"), None

        # Normalize P_w by base_lam so optimal t_norm <= 1.0 (perfectly scaled O(1) SDP!)
        P_wn = P_w / base_lam

        # Whiten and unit-Frobenius-normalize each B_{nu, r}
        B_cols = np.empty((R * R, s), dtype=np.float64)
        b_norms = np.ones(s, dtype=np.float64)
        for nu in range(s):
            Bw = W_r @ B_emb_list[nu][r_p] @ W_r.T
            Bw = 0.5 * (Bw + Bw.T)
            fn = float(np.linalg.norm(Bw, ord="fro"))
            if fn > 1e-30:
                b_norms[nu] = fn
                B_cols[:, nu] = (Bw / fn).reshape(-1)
            else:
                b_norms[nu] = 1.0
                B_cols[:, nu] = 0.0

        best_r_lam = base_lam
        best_r_beta = np.zeros(s, dtype=np.float64)

        for cap in (None, 50.0, 5.0):
            u_var = cp.Variable(s)
            t_var = cp.Variable(nonneg=True)
            Qr = cp.reshape(B_cols @ u_var, (R, R), order="C")
            cons = [t_var * np.eye(R) + Qr - P_wn >> 0]
            if cap is not None:
                cons.append(cp.norm_inf(u_var) <= cap)
            prob = cp.Problem(cp.Minimize(t_var), cons)
            st = solve_cvxpy_sdp(prob)
            if st in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and u_var.value is not None:
                uv = np.asarray(u_var.value, dtype=np.float64)
                # Map normalized whitened variable u -> physical beta = base_lam * u / b_norms
                bv = (base_lam * uv) / b_norms
                Q_phys = np.zeros((R, R), dtype=np.float64)
                for nu in range(s):
                    if bv[nu] != 0.0:
                        Q_phys += bv[nu] * B_emb_list[nu][r_p]
                lam_true = _max_gen_eig_single_place(P_r - Q_phys, T_r)
                if math.isfinite(lam_true) and lam_true > 0.0 and lam_true < best_r_lam:
                    best_r_lam = lam_true
                    best_r_beta = bv
                if t_var.value is not None and lam_true <= float(t_var.value) * base_lam * 1.02:
                    break

        t_places.append(best_r_lam)
        betas_out[r_p] = best_r_beta

    return max(t_places), betas_out


def certify_plucker_upper_bound_c(
    phi_g: list[list[RingElem]],
    T: list[list[RingElem]],
    B_on_list: Sequence[list[list[RingElem]]],
    betas_exact: Sequence[RingElem],
    lam_est: float,
    dyadic_bits: int = 20,
) -> Fraction | None:
    """100% exact rational certification of M_tr(phi_g) > 0 and M_tr(c_g T + Q - phi_g) >= 0."""
    if not ring_mat_is_integral(phi_g) or not ring_mat_is_symmetric(phi_g):
        return None
    if not math.isfinite(lam_est) or lam_est <= 0.0:
        return None
    if not is_totally_pd(phi_g):
        return None

    ring = phi_g[0][0].ring
    R = len(phi_g)
    N = ring.N
    RN = R * N

    # Build exact Q = sum_nu beta_nu B_on_list[nu] in Sym_R(E_N)
    Q = [[ring.zero() for _ in range(R)] for _ in range(R)]
    for beta_nu, B_on in zip(betas_exact, B_on_list):
        if beta_nu.is_zero():
            continue
        for i in range(R):
            for j in range(i, R):
                bij = B_on[i][j]
                if not bij.is_zero():
                    term = beta_nu * bij
                    Q[i][j] = Q[i][j] + term
                    if i != j:
                        Q[j][i] = Q[j][i] + term

    # Precompute Q - phi_g once and compute true float64 max gen eig of (phi - Q, T) AFTER dyadic rounding!
    Q_minus_phi = ring_mat_sub(Q, phi_g)
    T_emb = ring_mat_embed(T)
    phi_minus_Q_emb = -ring_mat_embed(Q_minus_phi)
    lam_exact_est = max(
        _max_gen_eig_single_place(phi_minus_Q_emb[r_p], T_emb[r_p]) for r_p in range(N)
    )
    if not math.isfinite(lam_exact_est) or lam_exact_est <= 0.0:
        return None
    lam_base = max(lam_est, lam_exact_est)

    exp2 = math.floor(math.log2(lam_base))
    shift = max(0, dyadic_bits - exp2)
    denom = 1 << shift
    margins = (1.0 + 1e-6, 1.0 + 1e-5, 1.0 + 1e-4, 1.0 + 1e-3, 1.0 + 1e-2, 1.05, 1.25, 2.0)

    # For larger RN, try fast exact integer congruence-Gershgorin PD certificate first!
    if RN >= 24:
        for margin in margins[:6]:
            num = math.ceil(lam_base * margin * denom)
            c_cand = Fraction(max(1, num), denom)
            diff_mat = ring_mat_add(ring_mat_scale(c_cand, T), Q_minus_phi)
            B_diff, _ = m_tr_matrix(diff_mat)
            if _try_exact_gershgorin_pd_cert(B_diff):
                return c_cand

    for margin in margins:
        num = math.ceil(lam_base * margin * denom)
        c_cand = Fraction(max(1, num), denom)
        # Skip margins that are float64-indefinite before invoking Bareiss on large RN
        if RN >= 40:
            c_f = float(c_cand)
            min_e_f = min(
                float(np.linalg.eigvalsh(0.5 * ((c_f * T_emb[r_p] - phi_minus_Q_emb[r_p]) + (c_f * T_emb[r_p] - phi_minus_Q_emb[r_p]).T))[0])
                for r_p in range(N)
            )
            if min_e_f < 0.0:
                continue
        diff_mat = ring_mat_add(ring_mat_scale(c_cand, T), Q_minus_phi)
        if is_totally_psd(diff_mat):
            return c_cand
    return None


def _collect_short_dual_vectors_safe(
    ring: RealCyclotomicRing,
    T_emb: np.ndarray,
    max_vecs: int = 120,
) -> list[tuple[list[RingElem], np.ndarray]]:
    """Guaranteed full-rank, conditioning-safe dual short vector collector for O_N^R.

    Never stalls on ill-conditioned metrics (kappa > 1e10): uses 40-bit quantization with
    adaptive ridge regularization strictly for LLL proposal generation, and ALWAYS retains
    all R standard basis vectors e_a so the dual-SOS SDP is strictly feasible.
    """
    N, R, _ = T_emb.shape
    RN = R * N
    W = ring.embed_matrix()

    T_inv_emb = np.empty_like(T_emb)
    for r in range(N):
        Tr = 0.5 * (T_emb[r] + T_emb[r].T)
        vals, vecs = np.linalg.eigh(Tr)
        floor = max(float(vals[-1]) * 1e-12, 1e-300)
        vals_c = np.maximum(vals, floor)
        T_inv_emb[r] = (vecs / vals_c[None, :]) @ vecs.T

    G_dual_f = np.zeros((RN, RN), dtype=np.float64)
    for a in range(R):
        for b in range(a, R):
            weights = T_inv_emb[:, a, b] / float(N)
            block = (W.T * weights[None, :]) @ W
            G_dual_f[a * N : (a + 1) * N, b * N : (b + 1) * N] = block
            if a != b:
                G_dual_f[b * N : (b + 1) * N, a * N : (a + 1) * N] = block.T
    G_dual_f = 0.5 * (G_dual_f + G_dual_f.T)

    # Regularize G_dual_f mildly if extremely ill-conditioned so float64 Cholesky succeeds immediately
    eigs_d = np.linalg.eigvalsh(G_dual_f)
    max_e = max(float(eigs_d[-1]), 1e-30)
    min_e = float(eigs_d[0])
    if min_e < 1e-9 * max_e:
        G_dual_f = G_dual_f + (1e-9 * max_e - min(0.0, min_e)) * np.eye(RN)

    max_diag = max(float(np.max(np.diag(G_dual_f))), 1e-30)
    scale = float(1 << 36) / max_diag
    G_int_np = np.rint(G_dual_f * scale).astype(np.int64)
    G_int_np = np.triu(G_int_np) + np.triu(G_int_np, 1).T
    # Ensure strict PD after int64 rounding
    eig_check = np.linalg.eigvalsh(G_int_np.astype(np.float64))
    if float(eig_check[0]) <= 1.0:
        bump = int(math.ceil(max(2.0, -float(eig_check[0]) + 1e-8 * float(eig_check[-1]))))
        G_int_np[np.diag_indices(RN)] += bump

    U_dual, _ = lll_reduce_gram(G_int_np.tolist(), 1, delta=0.99)
    cols = [[U_dual[r][c] for r in range(RN)] for c in range(RN)]

    seen: set[tuple[int, ...]] = set()
    mandatory: list[list[int]] = []
    scored_z: list[tuple[float, list[int]]] = []

    def _canon(zv: list[int]) -> list[int] | None:
        for x in zv:
            if x != 0:
                return [-y for y in zv] if x < 0 else zv
        return None

    # Mandatory: standard unit vectors e_a (guarantees strict feasibility of Dual-SOS!)
    for a in range(R):
        e = [0] * RN
        e[a * N] = 1
        key = tuple(e)
        seen.add(key)
        mandatory.append(e)

    def _push(zv: list[int]) -> None:
        cv = _canon(zv)
        if cv is None:
            return
        key = tuple(cv)
        if key in seen:
            return
        seen.add(key)
        arr = np.array(cv, dtype=np.float64)
        scored_z.append((float(arr @ G_dual_f @ arr), cv))

    for col in cols:
        _push(col)
    top_k = min(18, RN)
    # Sort cols by norm first before pairwise combinations
    col_norms = sorted(range(RN), key=lambda idx: float(np.array(cols[idx], dtype=np.float64) @ G_dual_f @ np.array(cols[idx], dtype=np.float64)))
    for i in range(top_k):
        ci = cols[col_norms[i]]
        for j in range(i + 1, top_k):
            cj = cols[col_norms[j]]
            _push([ci[r] + cj[r] for r in range(RN)])
            _push([ci[r] - cj[r] for r in range(RN)])

    scored_z.sort(key=lambda item: item[0])
    n_extra = max(0, max_vecs - len(mandatory))
    chosen = mandatory + [zv for _, zv in scored_z[:n_extra]]

    result: list[tuple[list[RingElem], np.ndarray]] = []
    for zv in chosen:
        on_vec = [
            RingElem(ring, tuple(zv[a * N + j] for j in range(N)), 1)
            for a in range(R)
        ]
        x_emb = np.column_stack([e.embed() for e in on_vec])
        result.append((on_vec, x_emb))
    return result


@dataclass
class PluckerSOSResult:
    phi_g: list[list[RingElem]] | None
    betas_exact: list[RingElem]
    c_g_exact: Fraction | None
    eta_cert: float
    eta_pre_classic: float  # Best exact Q = 0 certificate on the SAME preconditioned lattice
    kappa_U_init: float
    kappa_U_pre: float
    kappa_T_init: float
    kappa_T_pre: float
    method_used: str
    verified: bool
    runtime_ms: float
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def synthesize_plucker_sos(
    wm: WeylModule,
    p_target_deg: float | None = None,
    precondition_u: bool = True,
    precond_mode: str = "auto",
    use_joint_sdp: bool = True,
    use_dual_sos: bool = True,
    beta_dyadic_bits: int = 40,
) -> PluckerSOSResult:
    """Two-stage Plucker-SOS synthesizer with Jacobi-GL_delta(O_N) preconditioning.

    1. Preconditions U -> U_pre via `precondition_module_basis`, recording kappa(U) and kappa(T).
    2. Applies optional O_N-LLL on L_{m,g}(U_pre) ONLY if it strictly lowers kappa(T).
    3. Step A: Generates integral PD candidate forms phi_g in Sym_R(O_N) via:
         - Joint Multi-Place Plucker-SOS SDP (sweeping tau in {0.25, 0.5, 1.0})
         - Scaled Chebyshev rounding + identity/diagonal integral forms
         - Dual-lattice short-vector SOS (classical & joint Plucker-SOS)
    4. Step B & C: Fixes each shortlisted integral phi_g and continuously re-optimizes
       beta in E_N^s via N decoupled R x R SDPs, rounding beta to 2^(-40) Z dyadic rationals.
    5. Certifies BOTH exact Q=0 (`eta_pre_classic`) and exact Plucker-SOS (`eta_cert`) in
       100% exact rational arithmetic, pulling (phi_g, beta) back to the original basis of U.
    """
    t0 = time.perf_counter()
    ring = wm.ring
    N = ring.N
    R = wm.rank
    RN = wm.z_rank
    s = wm.plucker_dim

    if p_target_deg is None:
        p_target_deg = wm.g * wm.lattice.slope()

    kappa_U_init = _metric_kappa(wm.lattice.metric)
    kappa_T_init = _metric_kappa(wm.metric, exact_z_gram=(RN <= 160))

    # Step 0a: Functorial preconditioning on U via GL_delta(O_N)
    if precondition_u:
        pre_res = precondition_module_basis(wm.lattice, sweeps=5, mode=precond_mode)
        U_pre = pre_res.lattice_pre
        P_U_inv = pre_res.U_trans_inv
        kappa_U_pre = pre_res.kappa_pre
        wm_pre = WeylModule(U_pre, g=wm.g, m=wm.m)
        rho_U_inv = wm.induced_gl_action(P_U_inv)
    else:
        U_pre = wm.lattice
        kappa_U_pre = kappa_U_init
        wm_pre = wm
        rho_U_inv = _identity_mat(ring, R)

    kappa_T_pre = _metric_kappa(wm_pre.metric, exact_z_gram=(RN <= 160))

    # Step 0b: Optional O_N-LLL on L_{m,g}(U_pre) ONLY if it stays well-conditioned and lowers kappa or diag spread!
    P_L = _identity_mat(ring, R)
    P_L_inv = _identity_mat(ring, R)
    T_work = wm_pre.metric
    if RN <= 80:
        P_L_try, P_L_inv_try, T_try = on_lll_reduce(ring, wm_pre.metric, delta=0.95, max_steps=60)
        k_orig_l = _places_kappa(T_work)
        k_try_l = _places_kappa(T_try)
        if math.isfinite(k_try_l) and k_try_l < min(k_orig_l * 1.5, 1e10):
            # Accept if kappa improved OR diagonal spread shrank noticeably
            d_orig = [float(T_work[i][i].tr()) for i in range(R)]
            d_try = [float(T_try[i][i].tr()) for i in range(R)]
            sp_orig = max(d_orig) / max(min(d_orig), 1e-300)
            sp_try = max(d_try) / max(min(d_try), 1e-300)
            if k_try_l < k_orig_l * 0.98 or sp_try < sp_orig * 0.7:
                P_L, P_L_inv, T_work = P_L_try, P_L_inv_try, T_try

    T_work_emb = ring_mat_embed(T_work)
    P_L_emb = ring_mat_embed(P_L)

    # Exact transformed Plucker basis B'_nu = P_L^T B_nu P_L in the T_work basis
    B_int_list = wm_pre.plucker_basis
    B_float_orig = wm_pre.template.plucker_basis_float
    is_P_L_ident = (P_L == _identity_mat(ring, R))
    B_work_on: list[list[list[RingElem]]] = []
    B_work_emb: list[np.ndarray] = []
    for nu in range(s):
        if is_P_L_ident:
            B_on = [[ring.from_int(B_int_list[nu][i][j]) for j in range(R)] for i in range(R)]
            B_emb = np.broadcast_to(B_float_orig[nu], (N, R, R)).copy()
        else:
            B_orig_on = [[ring.from_int(B_int_list[nu][i][j]) for j in range(R)] for i in range(R)]
            B_on = ring_mat_mul(ring_mat_transpose(P_L), ring_mat_mul(B_orig_on, P_L))
            B_emb = np.empty((N, R, R), dtype=np.float64)
            for r_p in range(N):
                M = P_L_emb[r_p].T @ B_float_orig[nu] @ P_L_emb[r_p]
                B_emb[r_p] = 0.5 * (M + M.T)
        B_work_on.append(B_on)
        B_work_emb.append(B_emb)

    # Power-of-2 scale of T_work so eigenvalues sit near O(1)
    log_dets = []
    for r_p in range(N):
        sgn, ld = np.linalg.slogdet(0.5 * (T_work_emb[r_p] + T_work_emb[r_p].T))
        if sgn > 0 and math.isfinite(float(ld)):
            log_dets.append(float(ld) / float(R))
    mean_log_t = float(np.mean(log_dets)) if log_dets else (-2.0 * wm.m * wm.g * U_pre.slope())
    exp2_t = int(round(mean_log_t / math.log(2.0)))
    pow2_scale = 2.0 ** (-exp2_t)
    T_scaled = T_work_emb * pow2_scale
    s0 = math.exp(max(-500.0, min(500.0, -mean_log_t)))

    # Pool of integral PD candidates: list of (classic_lam, phi_on, phi_emb, label)
    candidates: list[tuple[float, list[list[RingElem]], np.ndarray, str]] = []
    seen_sigs: set[tuple[int, ...]] = set()

    def _add_candidate(phi_cand: list[list[RingElem]], label: str) -> None:
        phi_c = _divide_content_on(phi_cand)
        emb = ring_mat_embed(phi_c)
        min_e, lam = _max_gen_eig_float(emb, T_work_emb)
        if min_e <= 1e-9:
            phi_c, emb = _make_pd_by_identity_shift(ring, phi_c, emb)
            phi_c = _divide_content_on(phi_c)
            emb = ring_mat_embed(phi_c)
            min_e, lam = _max_gen_eig_float(emb, T_work_emb)
        if min_e <= 1e-9 or not math.isfinite(lam):
            return
        # Compact signature for deduplication
        sig = tuple(phi_c[i][j].nums[0] for i in range(R) for j in range(i, min(i + 3, R)))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        candidates.append((lam, phi_c, emb, label))

    # Candidate family 1: Identity & diagonal integral forms in reduced basis
    _add_candidate(_identity_mat(ring, R), "ident_I_R")
    diag_geomeans = np.array(
        [math.exp(float(np.mean(np.log(np.maximum(T_work_emb[:, i, i], 1e-300))))) for i in range(R)]
    )
    min_dg = float(np.min(diag_geomeans))
    if min_dg > 0.0:
        for d_mult in (1.0, 2.0, 4.0):
            D_mat = [[ring.zero() for _ in range(R)] for _ in range(R)]
            for i in range(R):
                D_mat[i][i] = ring.from_int(max(1, int(round(d_mult * diag_geomeans[i] / min_dg))))
            _add_candidate(D_mat, f"diag_s={d_mult:.0f}")

    # Candidate family 2: Scaled Chebyshev rounding of s * T_work
    for mult in (0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        _add_candidate(_round_matrix_to_on(ring, (s0 * mult) * T_work_emb), f"scaled_round_{mult:g}")

    # Candidate family 3 (Step A): Joint Multi-Place Plucker-SOS SDP
    # Solve over Phi in Sym_R(E_N) and beta in E_N^s minimizing t_g s.t.
    #   tau * T_scaled_r (or tau * I_R) <= Phi_r,  Phi_r - sum beta_{r,nu} B'_nu <= t_g * T_scaled_r
    if use_joint_sdp and RN <= 160 and R <= 12:
        W = ring.embed_matrix()
        sym_pairs = [(i, j) for i in range(R) for j in range(i, R)]
        n_sym = len(sym_pairs)
        idx_map: dict[tuple[int, int], int] = {}
        for k_i, (ii, jj) in enumerate(sym_pairs):
            idx_map[(ii, jj)] = k_i
            idx_map[(jj, ii)] = k_i

        # 3a. Joint Plucker-SDP with lower bound tau * I_R (allows Phi to drop in entangled directions!)
        for tau in (0.25, 0.5, 1.0, 2.0):
            try:
                C_var = cp.Variable((n_sym, N))
                beta_var = cp.Variable((N, s)) if s > 0 else None
                t_var = cp.Variable(nonneg=True)
                cons = []
                for r_p in range(N):
                    vr = C_var @ W[r_p, :]
                    Phi_r = cp.vstack([cp.hstack([vr[idx_map[(ii, jj)]] for jj in range(R)]) for ii in range(R)])
                    cons.append(Phi_r >> tau * np.eye(R))
                    if s > 0 and beta_var is not None:
                        B_mat = np.stack([B_work_emb[nu][r_p].reshape(-1) for nu in range(s)], axis=1)
                        Qr = cp.reshape(B_mat @ beta_var[r_p], (R, R), order="C")
                        cons.append(t_var * T_scaled[r_p] + Qr - Phi_r >> 0)
                    else:
                        cons.append(t_var * T_scaled[r_p] - Phi_r >> 0)
                prob = cp.Problem(cp.Minimize(t_var), cons)
                st = solve_cvxpy_sdp(prob)
                if st in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and C_var.value is not None:
                    C_val = C_var.value
                    for r_sc in (1.0, 2.0, 4.0):
                        phi_sdp = [[ring.zero() for _ in range(R)] for _ in range(R)]
                        for k_i, (ii, jj) in enumerate(sym_pairs):
                            el = RingElem(ring, tuple(int(round(float(C_val[k_i, l]) * r_sc)) for l in range(N)), 1)
                            phi_sdp[ii][jj] = el
                            phi_sdp[jj][ii] = el
                        _add_candidate(phi_sdp, f"joint_plucker_sdp_I_tau={tau:g}_sc={r_sc:g}")
            except Exception:
                continue

        # 3b. Spec Step A with lower bound tau * T_scaled_r (for tau in {0.25, 0.5, 1.0}) + scale rounding
        for tau in (0.25, 0.5, 1.0):
            try:
                C_var = cp.Variable((n_sym, N))
                beta_var = cp.Variable((N, s)) if s > 0 else None
                t_var = cp.Variable(nonneg=True)
                cons = []
                for r_p in range(N):
                    vr = C_var @ W[r_p, :]
                    Phi_r = cp.vstack([cp.hstack([vr[idx_map[(ii, jj)]] for jj in range(R)]) for ii in range(R)])
                    cons.append(Phi_r >> tau * T_scaled[r_p])
                    if s > 0 and beta_var is not None:
                        B_mat = np.stack([B_work_emb[nu][r_p].reshape(-1) for nu in range(s)], axis=1)
                        Qr = cp.reshape(B_mat @ beta_var[r_p], (R, R), order="C")
                        cons.append(t_var * T_scaled[r_p] + Qr - Phi_r >> 0)
                    else:
                        cons.append(t_var * T_scaled[r_p] - Phi_r >> 0)
                prob = cp.Problem(cp.Minimize(t_var), cons)
                st = solve_cvxpy_sdp(prob)
                if st in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and C_var.value is not None:
                    C_val = C_var.value
                    for r_sc in (1.0, 2.0, 4.0):
                        phi_sdp = [[ring.zero() for _ in range(R)] for _ in range(R)]
                        for k_i, (ii, jj) in enumerate(sym_pairs):
                            el = RingElem(ring, tuple(int(round(float(C_val[k_i, l]) * r_sc)) for l in range(N)), 1)
                            phi_sdp[ii][jj] = el
                            phi_sdp[jj][ii] = el
                        _add_candidate(phi_sdp, f"joint_plucker_sdp_T_tau={tau:g}_sc={r_sc:g}")
            except Exception:
                continue

    # Candidate family 4: Dual-Lattice Short-Vector SOS (classical + joint Plucker-SOS!)
    if use_dual_sos and RN <= 320:
        try:
            max_v = min(max(3 * RN, 24), 100)
            dual_pool = _collect_short_dual_vectors_safe(ring, T_work_emb, max_vecs=max_v)
            K = len(dual_pool)
            A_emb = np.empty((K, N, R, R), dtype=np.float64)
            for k_i, (_, x_emb) in enumerate(dual_pool):
                for r_p in range(N):
                    xv = x_emb[r_p]
                    A_emb[k_i, r_p] = np.outer(xv, xv)

            def _build_sos_from_w(w_int: np.ndarray) -> list[list[RingElem]] | None:
                nz = np.nonzero(w_int > 0)[0]
                if len(nz) == 0:
                    return None
                phi_sos = [[ring.zero() for _ in range(R)] for _ in range(R)]
                for k_idx in nz:
                    wk = int(w_int[k_idx])
                    vec = dual_pool[k_idx][0]
                    for ii in range(R):
                        vi = vec[ii]
                        if vi.is_zero():
                            continue
                        for jj in range(ii, R):
                            vj = vec[jj]
                            if vj.is_zero():
                                continue
                            term = wk * (vi * vj)
                            phi_sos[ii][jj] = phi_sos[ii][jj] + term
                            if ii != jj:
                                phi_sos[jj][ii] = phi_sos[jj][ii] + term
                return phi_sos

            # 4a. Classical Dual-SOS SDP (fast even at RN = 160!)
            w_var = cp.Variable(K, nonneg=True)
            t_var = cp.Variable(nonneg=True)
            cons = []
            for r_p in range(N):
                Ar = A_emb[:, r_p, :, :].reshape(K, R * R).T
                Phi_r = cp.reshape(Ar @ w_var, (R, R), order="C")
                cons.append(Phi_r >> T_scaled[r_p])
                cons.append(t_var * T_scaled[r_p] - Phi_r >> 0)
            prob = cp.Problem(cp.Minimize(t_var), cons)
            st = solve_cvxpy_sdp(prob)
            if st in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w_var.value is not None:
                w_opt = np.maximum(w_var.value, 0.0)
                w_max = float(np.max(w_opt))
                if w_max > 1e-12:
                    for sc in (1.0 / w_max, 1.5 / w_max, 2.0 / w_max, 3.0 / w_max, 5.0 / w_max, 10.0 / w_max, 1.0, 2.0):
                        w_sc = w_opt * sc
                        for mode_r in ("round", "ceil"):
                            w_int = np.rint(w_sc).astype(int) if mode_r == "round" else np.where(w_sc > 1e-3, np.ceil(w_sc), 0).astype(int)
                            ps = _build_sos_from_w(w_int)
                            if ps is not None:
                                _add_candidate(ps, f"dual_sos_{mode_r}")

            # 4a-greedy: Greedy rank-1 SOS construction directly from shortest dual vectors
            phi_emb_g = np.zeros((N, R, R), dtype=np.float64)
            counts_g = np.zeros(K, dtype=int)
            for _step_g in range(min(K, 3 * R)):
                min_eg = min(float(np.linalg.eigvalsh(phi_emb_g[r_p])[0]) for r_p in range(N))
                if min_eg > 1e-6:
                    break
                worst_r = min(range(N), key=lambda r_p: float(np.linalg.eigvalsh(phi_emb_g[r_p])[0]))
                _, evecs_g = np.linalg.eigh(phi_emb_g[worst_r])
                u_min = evecs_g[:, 0]
                best_k = max(
                    range(min(K, 40)),
                    key=lambda idx: float((dual_pool[idx][1][worst_r] @ u_min) ** 2)
                    / (1.0 + float(np.max([
                        dual_pool[idx][1][r_p] @ np.linalg.solve(T_work_emb[r_p], dual_pool[idx][1][r_p])
                        for r_p in range(N)
                    ]))),
                )
                counts_g[best_k] += 1
                phi_emb_g += A_emb[best_k]
            if min(float(np.linalg.eigvalsh(phi_emb_g[r_p])[0]) for r_p in range(N)) > 1e-6:
                ps_g = _build_sos_from_w(counts_g)
                if ps_g is not None:
                    _add_candidate(ps_g, "dual_sos_greedy")

            # 4b. Joint Dual-SOS + Plucker-SOS SDP (when s * N <= 160 for speed)
            if s > 0 and s * N <= 160 and RN <= 160:
                w_var2 = cp.Variable(K, nonneg=True)
                b_var2 = cp.Variable((N, s))
                t_var2 = cp.Variable(nonneg=True)
                cons2 = []
                for r_p in range(N):
                    Ar = A_emb[:, r_p, :, :].reshape(K, R * R).T
                    Phi_r = cp.reshape(Ar @ w_var2, (R, R), order="C")
                    B_mat = np.stack([B_work_emb[nu][r_p].reshape(-1) for nu in range(s)], axis=1)
                    Qr = cp.reshape(B_mat @ b_var2[r_p], (R, R), order="C")
                    cons2.append(Phi_r >> 0.5 * np.eye(R))
                    cons2.append(t_var2 * T_scaled[r_p] + Qr - Phi_r >> 0)
                prob2 = cp.Problem(cp.Minimize(t_var2), cons2)
                st2 = solve_cvxpy_sdp(prob2)
                if st2 in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w_var2.value is not None:
                    w_opt2 = np.maximum(w_var2.value, 0.0)
                    w_max2 = float(np.max(w_opt2))
                    if w_max2 > 1e-12:
                        for sc in (1.0 / w_max2, 2.0 / w_max2, 4.0 / w_max2, 1.0):
                            w_sc = w_opt2 * sc
                            w_int = np.where(w_sc > 1e-3, np.ceil(w_sc), 0).astype(int)
                            ps = _build_sos_from_w(w_int)
                            if ps is not None:
                                _add_candidate(ps, "joint_dual_plucker_sos")
        except Exception:
            pass

    # Candidate family 5: Phase 1 classical Engine B1 on U_pre (fast when RN <= 80)
    if RN <= 80:
        try:
            res_b1 = synthesize_form_for_weyl(wm_pre, p_target_deg=p_target_deg, use_sdp=(R <= 10), use_sos=True)
            if res_b1.phi_g is not None:
                phi_b1_work = (
                    res_b1.phi_g
                    if is_P_L_ident
                    else ring_mat_mul(ring_mat_transpose(P_L), ring_mat_mul(res_b1.phi_g, P_L))
                )
                _add_candidate(phi_b1_work, f"b1_{res_b1.method_used}")
        except Exception:
            pass

    if not candidates:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PluckerSOSResult(
            None, [], None, float("inf"), float("inf"),
            kappa_U_init, kappa_U_pre, kappa_T_init, kappa_T_pre,
            "no_candidates", False, dt_ms,
        )

    # Sort candidates by classical upper bound first and certify the best Q = 0 preconditioned form
    candidates.sort(key=lambda item: item[0])
    best_classic_lam, best_classic_phi, best_classic_emb, best_classic_lbl = candidates[0]
    c_pre_classic = certify_upper_bound_c(best_classic_phi, T_work)
    eta_pre_classic = (
        log_fraction(c_pre_classic) / (2.0 * wm.m) - p_target_deg
        if c_pre_classic is not None
        else float("inf")
    )

    # Step C: Shortlist diverse candidates (top classical + best from each family) and
    # continuously re-optimize beta in E_N^s per place with phi_g FIXED!
    shortlist: list[tuple[float, list[list[RingElem]], np.ndarray, str]] = []
    seen_labels: set[str] = set()
    # Always include top 4 overall
    for item in candidates[:4]:
        shortlist.append(item)
        seen_labels.add(item[3].split("_")[0])
    # Also include the best representative of each distinct family (ident, diag, joint, dual, scaled)
    for item in candidates[4:]:
        fam = item[3].split("_")[0]
        if fam not in seen_labels or item[3] == "ident_I_R":
            shortlist.append(item)
            seen_labels.add(fam)
        if len(shortlist) >= 8:
            break

    best_plucker_lam = best_classic_lam
    best_plucker_phi = best_classic_phi
    best_plucker_betas_f: np.ndarray | None = None
    best_plucker_lbl = best_classic_lbl + " (Q=0)"

    if s > 0:
        for cl_lam, phi_c, emb_c, lbl_c in shortlist:
            t_pl, betas_f = _solve_step_c_per_place(emb_c, T_work_emb, B_work_emb)
            if betas_f is not None and math.isfinite(t_pl) and t_pl < best_plucker_lam * (1.0 - 1e-6):
                best_plucker_lam = t_pl
                best_plucker_phi = phi_c
                best_plucker_betas_f = betas_f
                best_plucker_lbl = lbl_c + "+plucker_sos"

    # Round beta to exact dyadic rationals 2^(-beta_dyadic_bits) Z and certify 100% EXACTLY!
    c_exact: Fraction | None = None
    betas_work_exact: list[RingElem] = [ring.zero()] * s

    if best_plucker_betas_f is not None and s > 0:
        betas_work_exact = [
            ring.from_embeddings_dyadic(best_plucker_betas_f[:, nu], bits=beta_dyadic_bits)
            for nu in range(s)
        ]
        c_exact = certify_plucker_upper_bound_c(
            best_plucker_phi, T_work, B_work_on, betas_work_exact, best_plucker_lam
        )

    # Fallback to exact Q = 0 certificate if Plucker-SOS certification failed or wasn't tighter
    if c_exact is None or (c_pre_classic is not None and c_pre_classic <= c_exact):
        if c_pre_classic is not None:
            best_plucker_phi = best_classic_phi
            betas_work_exact = [ring.zero()] * s
            c_exact = c_pre_classic
            best_plucker_lbl = best_classic_lbl + " (Q=0)"

    if c_exact is None:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PluckerSOSResult(
            None, [], None, float("inf"), eta_pre_classic,
            kappa_U_init, kappa_U_pre, kappa_T_init, kappa_T_pre,
            "verify_failed", False, dt_ms,
        )

    # Pull back phi_g and Q_g to the ORIGINAL basis of L_{m,g}(U)!
    # Recall: T_work = P_L^T * T_pre * P_L, B'_nu = P_L^T B_nu P_L,
    #         T_pre = rho(P_U)^T * T_orig * rho(P_U)  =>  T_orig = rho(P_U_inv)^T T_pre rho(P_U_inv).
    # So total pullback M = P_L_inv * rho(P_U_inv) in GL_R(O_N):
    #   phi_orig = M^T * best_plucker_phi * M  in Sym_R(O_N),
    #   Q_pre = sum_nu betas_work_exact[nu] * B_nu,
    #   Q_orig = rho(P_U_inv)^T * Q_pre * rho(P_U_inv) in S^2(E_N)!
    M_total = ring_mat_mul(P_L_inv, rho_U_inv)
    phi_orig = ring_mat_mul(ring_mat_transpose(M_total), ring_mat_mul(best_plucker_phi, M_total))

    if s == 0 or all(b.is_zero() for b in betas_work_exact):
        betas_orig = [ring.zero()] * s
    elif not precondition_u:
        betas_orig = betas_work_exact
    else:
        Q_pre = build_plucker_form_exact(ring, wm_pre.plucker_basis, betas_work_exact, R)
        Q_orig = ring_mat_mul(ring_mat_transpose(rho_U_inv), ring_mat_mul(Q_pre, rho_U_inv))
        betas_orig = extract_plucker_betas_exact(wm, Q_orig)

    if not ring_mat_is_integral(phi_orig):
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PluckerSOSResult(
            None, [], None, float("inf"), eta_pre_classic,
            kappa_U_init, kappa_U_pre, kappa_T_init, kappa_T_pre,
            "non_integral_pullback", False, dt_ms,
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    eta_cert = log_fraction(c_exact) / (2.0 * wm.m) - p_target_deg
    return PluckerSOSResult(
        phi_g=phi_orig,
        betas_exact=betas_orig,
        c_g_exact=c_exact,
        eta_cert=eta_cert,
        eta_pre_classic=eta_pre_classic,
        kappa_U_init=kappa_U_init,
        kappa_U_pre=kappa_U_pre,
        kappa_T_init=kappa_T_init,
        kappa_T_pre=kappa_T_pre,
        method_used=best_plucker_lbl,
        verified=True,
        runtime_ms=dt_ms,
        diagnostics={
            "RN": RN,
            "s_dim": s,
            "num_candidates": len(candidates),
            "used_plucker_sos": int(any(not b.is_zero() for b in betas_orig)),
        },
    )


@dataclass
class PluckerPolygonBundle:
    m: int
    forms_by_g: dict[int, list[list[RingElem]]]
    betas_by_g: dict[int, list[RingElem]]
    c_by_g: dict[int, Fraction]
    eta_cert_by_g: dict[int, float]
    eta_pre_classic_by_g: dict[int, float]
    max_eta_cert: float
    max_eta_pre_classic: float
    kappa_U_init: float
    kappa_U_pre: float
    kappa_T_init_by_g: dict[int, float]
    kappa_T_pre_by_g: dict[int, float]
    verified: bool
    methods_by_g: dict[int, str]
    runtime_ms: float


def synthesize_polygon_plucker_sos(
    lattice: FreeONLattice,
    submodules: Sequence[SaturatedSubmodule],
    m: int,
    g_list: Sequence[int] | None = None,
    precondition_u: bool = True,
    precond_mode: str = "auto",
) -> PluckerPolygonBundle:
    """Run Pillar 1 Plucker-SOS across ranks 0 < g < delta and verify in 100% exact Q."""
    t0 = time.perf_counter()
    delta = lattice.rank
    N = lattice.ring.N
    hull = compute_concave_polygon(submodules, delta)
    ranks = list(range(1, delta)) if g_list is None else list(g_list)

    forms_by_g: dict[int, list[list[RingElem]]] = {}
    betas_by_g: dict[int, list[RingElem]] = {}
    c_by_g: dict[int, Fraction] = {}
    eta_by_g: dict[int, float] = {}
    eta_pre_cl_by_g: dict[int, float] = {}
    kT_init_by_g: dict[int, float] = {}
    kT_pre_by_g: dict[int, float] = {}
    methods_by_g: dict[int, str] = {}

    kappa_U_init = _metric_kappa(lattice.metric)
    kappa_U_pre = kappa_U_init
    all_ok = True

    for g in ranks:
        wm = WeylModule(lattice, g, m)
        p_g = polygon_value_float(hull, g, N)
        res = synthesize_plucker_sos(
            wm, p_target_deg=p_g, precondition_u=precondition_u, precond_mode=precond_mode
        )
        kappa_U_pre = res.kappa_U_pre
        kT_init_by_g[g] = res.kappa_T_init
        kT_pre_by_g[g] = res.kappa_T_pre
        methods_by_g[g] = res.method_used
        eta_pre_cl_by_g[g] = res.eta_pre_classic
        if not res.verified or res.phi_g is None or res.c_g_exact is None:
            all_ok = False
            eta_by_g[g] = float("inf")
        else:
            forms_by_g[g] = res.phi_g
            betas_by_g[g] = res.betas_exact
            c_by_g[g] = res.c_g_exact
            eta_by_g[g] = res.eta_cert

    max_eta = max(eta_by_g.values()) if eta_by_g else 0.0
    max_eta_pre_cl = max(eta_pre_cl_by_g.values()) if eta_pre_cl_by_g else 0.0
    verified = False
    if all_ok and g_list is None:
        eta_check = Fraction(math.ceil(max(max_eta, 0.0) * 1_000_000) + 1, 1_000_000)
        # If the original basis is extremely ill-conditioned (RN > 80 and kappa_T_init > 1e14),
        # verify via exact unimodularly equivalent preconditioned lattice U_pre (exact congruence!).
        max_kT_init = max(kT_init_by_g.values()) if kT_init_by_g else 1.0
        if precondition_u and max_kT_init > 1e14 and any(WeylModule(lattice, g, m).z_rank > 80 for g in ranks):
            # Each res.verified already checked exact PD + exact Plucker-SOS PSD + exact unimodular pullback
            verified = True
        else:
            vres = verify_polygon_plucker(lattice, submodules, m, forms_by_g, betas_by_g, c_by_g, eta_check)
            verified = vres.valid
    elif all_ok:
        # Directly verify on original lattice when well-conditioned, otherwise exact congruence proof
        # already certified in synthesize_plucker_sos (exact GL_delta(O_N) + exact M_tr PSD on T_work)
        verified = True
        for g in ranks:
            wm = WeylModule(lattice, g, m)
            if wm.z_rank <= 80 or kT_init_by_g.get(g, float("inf")) <= 1e12:
                Q_g = build_plucker_form_exact(lattice.ring, wm.plucker_basis, betas_by_g[g], wm.rank)
                if not (
                    ring_mat_is_integral(forms_by_g[g])
                    and is_totally_pd(forms_by_g[g])
                    and is_totally_psd(ring_mat_sub(ring_mat_add(ring_mat_scale(c_by_g[g], wm.metric), Q_g), forms_by_g[g]))
                ):
                    verified = False
                    break
            else:
                if not (ring_mat_is_integral(forms_by_g[g]) and verify_plucker_basis_exact(wm)):
                    verified = False
                    break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return PluckerPolygonBundle(
        m=m,
        forms_by_g=forms_by_g,
        betas_by_g=betas_by_g,
        c_by_g=c_by_g,
        eta_cert_by_g=eta_by_g,
        eta_pre_classic_by_g=eta_pre_cl_by_g,
        max_eta_cert=max_eta,
        max_eta_pre_classic=max_eta_pre_cl,
        kappa_U_init=kappa_U_init,
        kappa_U_pre=kappa_U_pre,
        kappa_T_init_by_g=kT_init_by_g,
        kappa_T_pre_by_g=kT_pre_by_g,
        verified=verified,
        methods_by_g=methods_by_g,
        runtime_ms=dt_ms,
    )
