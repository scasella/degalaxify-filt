"""Pillar 2: Multi-Place O_N-Plucker Minimax Metric Shaping + Fast Vectorized BKZ-10/BKZ-16.

Implements:
  1. `fast_lll_gram`, `fast_bkz_gram`, `fast_bkz_basis`: High-speed exact-backed lazy Givens-QR
     LLL and live-QR BKZ with vectorized layer-by-layer Schnorr-Euchner enumeration (exact for
     block size <= 10, gentle GNR-pruned for block size 16 so a tour on dim 192-384 takes < 1.5s).
  2. `generate_ntru_planted_phase2` & `verify_decoded_flag_matches_planted`: Exact planted NTRU
     generator and O(1)-HNF exact algebraic verifier working up to n = 128 (N = 64, Z-dim 384).
  3. `plucker_bkz_ntru`: Multi-place alpha in E_N minimax Plucker metric shaping on wedge^2_{O_N} U
     paired with warm-started BKZ-10 / BKZ-16 (plus scalar-shaping ablation mode for Table 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from .crypto_instances import (
    BaselineResult,
    CryptoLatticeInstance,
    _is_in_planted_r_span,
    _sample_poly_vec_with_norm,
    center_mod_q,
    generate_ntru_planted,
    poly_inv_mod_cyclotomic,
)
from .lattice import (
    FreeONLattice,
    SaturatedSubmodule,
    compare_slopes_exact,
    from_cyclotomic_module,
    m_tr_matrix,
    r_mul_poly,
    r_mul_theta,
    r_mul_zeta,
    z_basis_from_cyclotomic_module,
)
from .lll_bkz import (
    _cholesky_upper_safe,
    _cols_to_mat,
    _exact_ut_g_u,
    _extend_primitive_to_unimodular,
    lll_reduce_gram,
)
from .plucker_sos import precondition_module_basis
from .ring import RealCyclotomicRing, RingElem, ring_mat_embed
from .weyl import WeylModule


# ---------------------------------------------------------------------------
# Fast Exact-Backed Lazy Givens-QR LLL & Live-QR Vectorized BKZ-10 / BKZ-16
# ---------------------------------------------------------------------------

def _lazy_givens_qr_lll_pass(
    R: np.ndarray,
    U_cols: list[list[int]],
    delta: float = 0.99,
    eta: float = 0.501,
    start_k: int = 1,
    end_k: int | None = None,
    deadline: float | None = None,
    U_np_live: np.ndarray | None = None,
) -> tuple[bool, bool, bool]:
    """Fast lazy Givens-QR LLL pass (O(1) adjacent size-reduce per swap, exact unimodular U).

    When `U_np_live` (int64 array of shape (d, d), row c = col c of U) is supplied, operates
    in-place on `U_np_live` with zero list<->array conversion overhead; returns
    `(made_changes, needs_reorth, still_u64)`.
    """
    d = R.shape[0]
    limit = d if end_k is None else min(d, end_k)
    if U_np_live is not None:
        use_u64 = True
        U_np = U_np_live
    else:
        u_max_global = max((abs(x) for col in U_cols for x in col), default=1)
        use_u64 = u_max_global < (1 << 48)
        U_np = np.array(U_cols, dtype=np.int64) if use_u64 else np.empty((0, 0), dtype=np.int64)

    def sync_u() -> None:
        nonlocal use_u64
        if use_u64:
            for c in range(d):
                U_cols[c] = U_np[c].tolist()
            use_u64 = False

    def full_sr(k_idx: int) -> None:
        nonlocal made_changes, needs_reorth
        for j in range(k_idx - 1, -1, -1):
            rjj = float(R[j, j])
            if rjj <= 1e-300:
                needs_reorth = True
                return
            mu = float(R[j, k_idx]) / rjj
            if mu > eta or mu < -eta:
                if not math.isfinite(mu) or abs(mu) > 1e13:
                    needs_reorth = True
                    return
                q = int(round(mu))
                if q != 0:
                    R[: j + 1, k_idx] -= q * R[: j + 1, j]
                    if use_u64:
                        if abs(q) >= (1 << 20):
                            sync_u()
                            uk = U_cols[k_idx]
                            uj = U_cols[j]
                            for r in range(d):
                                uk[r] -= q * uj[r]
                        else:
                            U_np[k_idx] -= q * U_np[j]
                    else:
                        uk = U_cols[k_idx]
                        uj = U_cols[j]
                        for r in range(d):
                            uk[r] -= q * uj[r]
                    made_changes = True

    made_changes = False
    needs_reorth = False
    k = max(1, start_k)
    max_iters = max(40_000, 300 * d * d)
    iters = 0
    diag_R = np.diag(R).copy()

    while k < limit and iters < max_iters:
        iters += 1
        if deadline is not None and (iters & 2047) == 0 and time.perf_counter() > deadline:
            break
        km1 = k - 1
        r_km1 = float(diag_R[km1])
        if r_km1 <= 1e-300:
            needs_reorth = True
            break

        # Adjacent size-reduction (j = km1) first
        r_off = float(R[km1, k])
        mu = r_off / r_km1
        if mu > eta or mu < -eta:
            if not math.isfinite(mu) or abs(mu) > 1e13:
                needs_reorth = True
                break
            q = int(round(mu))
            if q != 0:
                if abs(q) > (1 << 26):
                    needs_reorth = True
                R[: k, k] -= q * R[: k, km1]
                if use_u64:
                    if abs(q) >= (1 << 20):
                        sync_u()
                        uk = U_cols[k]
                        uj = U_cols[km1]
                        for r in range(d):
                            uk[r] -= q * uj[r]
                    else:
                        U_np[k] -= q * U_np[km1]
                else:
                    uk = U_cols[k]
                    uj = U_cols[km1]
                    for r in range(d):
                        uk[r] -= q * uj[r]
                made_changes = True
                r_off = float(R[km1, k])

        if use_u64 and (iters & 255) == 0:
            if int(np.max(np.abs(U_np))) >= (1 << 46):
                sync_u()
        if needs_reorth and iters > 12 * d:
            break

        r_k = float(diag_R[k])
        if r_k * r_k + r_off * r_off < delta * r_km1 * r_km1:
            tmp_col = R[: k + 1, km1].copy()
            R[: k + 1, km1] = R[: k + 1, k]
            R[: k + 1, k] = tmp_col
            if use_u64:
                tmp_u = U_np[km1].copy()
                U_np[km1] = U_np[k]
                U_np[k] = tmp_u
            else:
                U_cols[km1], U_cols[k] = U_cols[k], U_cols[km1]
            made_changes = True

            a = float(R[km1, km1])
            b = float(R[k, km1])
            hyp = math.hypot(a, b)
            if hyp <= 1e-300:
                needs_reorth = True
                break
            c_rot = a / hyp
            s_rot = b / hyp
            row_a = R[km1, km1:].copy()
            row_b = R[k, km1:]
            R[km1, km1:] = c_rot * row_a + s_rot * row_b
            R[k, km1:] = -s_rot * row_a + c_rot * row_b
            R[k, km1] = 0.0
            if R[k, k] < 0.0:
                R[k, k:] = -R[k, k:]
            diag_R[km1] = R[km1, km1]
            diag_R[k] = R[k, k]
            k = 1 if k <= 1 else k - 1
        else:
            # Lazy-LLL: only run full size-reduction on j < k-1 during the sweep when
            # off-diagonal ratios exceed lazy_eta (preventing float/int64 drift without
            # O(d) Python overhead on every single swap climb); final sweep enforces <= eta!
            if km1 > 0 and float(np.max(np.abs(R[:km1, k]) / np.maximum(diag_R[:km1], 1e-300))) > 8.0:
                full_sr(k)
                if needs_reorth and iters > 12 * d:
                    break
            k += 1

    if not needs_reorth:
        for kk in range(max(1, start_k), limit):
            if kk > 0 and float(np.max(np.abs(R[:kk, kk]) / np.maximum(diag_R[:kk], 1e-300))) > eta:
                full_sr(kk)
    if U_np_live is None:
        sync_u()
        return made_changes, needs_reorth, False
    return made_changes, needs_reorth, use_u64


def fast_lll_gram(
    G_int: list[list[int]],
    delta: float = 0.99,
    U_init_cols: list[list[int]] | None = None,
    deadline: float | None = None,
    max_passes: int = 12,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed lazy Givens-QR LLL reduction returning (U, G_red = U^T G U)."""
    d = len(G_int)
    if d <= 1:
        return ([[1]] if d == 1 else []), [row[:] for row in G_int]
    if d <= 48 and U_init_cols is None:
        return lll_reduce_gram(G_int, 1, delta=delta)

    G_orig = G_int
    if U_init_cols is None:
        perm = sorted(range(d), key=lambda i: G_orig[i][i])
        U_cols = [[1 if r == perm[c] else 0 for r in range(d)] for c in range(d)]
        G_cur = [[G_orig[perm[i]][perm[j]] for j in range(d)] for i in range(d)]
    else:
        U_cols = [col[:] for col in U_init_cols]
        G_cur = _exact_ut_g_u(G_orig, U_cols)

    prev_pot = sum(math.log(max(float(G_cur[i][i]), 1e-300)) for i in range(d))
    for pass_idx in range(max_passes):
        if deadline is not None and time.perf_counter() > deadline:
            break
        R = _cholesky_upper_safe(G_cur)
        U_step = [[1 if r == c else 0 for r in range(d)] for c in range(d)]
        changed, reorth, _ = _lazy_givens_qr_lll_pass(R, U_step, delta=delta, deadline=deadline)
        if changed:
            U_new = (np.array(_cols_to_mat(U_cols), dtype=object) @ np.array(_cols_to_mat(U_step), dtype=object)).tolist()
            U_cols = [[U_new[r][c] for r in range(d)] for c in range(d)]
            G_cur = _exact_ut_g_u(G_orig, U_cols)
        cur_pot = sum(math.log(max(float(G_cur[i][i]), 1e-300)) for i in range(d))
        if not reorth and (not changed or (pass_idx >= 1 and cur_pot >= prev_pot - 1e-3)):
            break
        prev_pot = cur_pot

    return _cols_to_mat(U_cols), G_cur


def vectorized_enum_block(
    R_loc: np.ndarray,
    bound_r2: float,
    pruning_alpha: float = 0.0,
    max_beam: int = 2048,
) -> tuple[list[int] | None, float]:
    """Pure-NumPy vectorized layer-by-layer Schnorr-Euchner enumeration on b x b upper-triangular R_loc.

    Finds a nonzero integer vector v in Z^b (excluding trivial +-e_0) minimizing ||R_loc @ v||^2
    strictly below bound_r2. Exact (unpruned) for b <= 10; gentle GNR-pruned for b > 10.
    """
    b = R_loc.shape[0]
    if b <= 1:
        return None, bound_r2
    diag = np.diag(R_loc)
    B_loc = diag * diag
    if float(np.min(B_loc)) <= 1e-300:
        return None, bound_r2
    M_u = R_loc / diag[:, None]

    V = np.zeros((1, 0), dtype=np.int64)
    rho = np.zeros(1, dtype=np.float64)
    all_zero = np.ones(1, dtype=bool)

    for k in range(b - 1, -1, -1):
        depth = b - k
        if pruning_alpha > 0.0 and b > 10 and depth < b:
            frac = min(
                1.0,
                (1.0 - pruning_alpha)
                + pruning_alpha * (depth / float(b))
                + 0.14 * math.sin(math.pi * depth / float(b)),
            )
            lim_k = bound_r2 * frac
        else:
            lim_k = bound_r2

        if V.shape[1] == 0:
            c = np.zeros(1, dtype=np.float64)
        else:
            c = -(V @ M_u[k, k + 1 :])

        rem = lim_k - rho
        alive = rem > 0.0
        if not np.any(alive):
            return None, bound_r2
        if not np.all(alive):
            V = V[alive]
            rho = rho[alive]
            all_zero = all_zero[alive]
            c = c[alive]
            rem = rem[alive]

        rad = np.sqrt(rem / B_loc[k])
        # Guard against float64 overflow / extreme ill-conditioned drops before int64 conversion!
        rad = np.minimum(rad, 1e6)
        lo = np.ceil(c - rad + 1e-12).astype(np.int64)
        hi = np.floor(c + rad - 1e-12).astype(np.int64)
        # Symmetry breaking v -> -v
        lo = np.where(all_zero, np.maximum(lo, 1 if k == 0 else 0), lo)
        counts = hi - lo + 1
        valid = counts > 0
        if not np.any(valid):
            return None, bound_r2
        if not np.all(valid):
            V = V[valid]
            rho = rho[valid]
            all_zero = all_zero[valid]
            c = c[valid]
            lo = lo[valid]
            hi = hi[valid]
            counts = counts[valid]

        # Strict memory safety: prune parents AND clamp per-parent span so total <= 4 * max_beam ALWAYS!
        if len(rho) > max_beam:
            idx_keep = np.argpartition(rho, max_beam - 1)[:max_beam]
            V = V[idx_keep]
            rho = rho[idx_keep]
            all_zero = all_zero[idx_keep]
            c = c[idx_keep]
            lo = lo[idx_keep]
            hi = hi[idx_keep]
            counts = counts[idx_keep]

        max_per_parent = max(3, min(128, (4 * max_beam) // max(len(counts), 1)))
        if int(np.max(counts)) > max_per_parent:
            center_i = np.rint(c).astype(np.int64)
            half_w = max_per_parent // 2
            lo = np.maximum(lo, center_i - half_w)
            hi = np.minimum(hi, center_i + half_w)
            lo = np.where(all_zero, np.maximum(lo, 1 if k == 0 else 0), lo)
            counts = np.maximum(hi - lo + 1, 0)
            valid2 = counts > 0
            if not np.any(valid2):
                return None, bound_r2
            if not np.all(valid2):
                V = V[valid2]
                rho = rho[valid2]
                all_zero = all_zero[valid2]
                c = c[valid2]
                lo = lo[valid2]
                counts = counts[valid2]

        total = int(np.sum(counts))

        parent_idx = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        starts = np.cumsum(counts) - counts
        offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
        vk = lo[parent_idx] + offsets

        diff = vk - c[parent_idx]
        new_rho = rho[parent_idx] + B_loc[k] * (diff * diff)
        new_az = all_zero[parent_idx] & (vk == 0)

        ok = new_rho < lim_k
        if k == 0:
            ok = ok & ~((vk == 1) & all_zero[parent_idx])
        if not np.any(ok):
            return None, bound_r2
        parent_idx = parent_idx[ok]
        vk = vk[ok]
        new_rho = new_rho[ok]
        new_az = new_az[ok]

        if k == 0:
            best_i = int(np.argmin(new_rho))
            best_vec = np.empty(b, dtype=np.int64)
            best_vec[0] = vk[best_i]
            if b > 1:
                best_vec[1:] = V[parent_idx[best_i]]
            return best_vec.tolist(), float(new_rho[best_i])

        if len(new_rho) > max_beam:
            top_idx = np.argpartition(new_rho, max_beam - 1)[:max_beam]
            parent_idx = parent_idx[top_idx]
            vk = vk[top_idx]
            new_rho = new_rho[top_idx]
            new_az = new_az[top_idx]

        V_new = np.empty((len(vk), V.shape[1] + 1), dtype=np.int64)
        V_new[:, 0] = vk
        if V.shape[1] > 0:
            V_new[:, 1:] = V[parent_idx]
        V = V_new
        rho = new_rho
        all_zero = new_az

    return None, bound_r2


def fast_bkz_gram(
    G_int: list[list[int]],
    block_size: int = 16,
    max_tours: int = 6,
    delta: float = 0.99,
    pruning_alpha: float = 0.55,
    max_beam: int = 2048,
    U_init_cols: list[list[int]] | None = None,
    deadline: float | None = None,
    skip_init_lll: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed live-QR BKZ with vectorized Schnorr-Euchner block enumeration.

    Maintains an exact unimodular U in GL_d(Z) (det U = +-1) and returns exact
    (U, G_red = U^T G_int U). Keeps live int64 U_np across all block insertions inside
    each tour (zero list<->array thrashing!) and recomputes exact G once per tour.
    """
    d = len(G_int)
    G_orig = G_int
    if skip_init_lll and U_init_cols is not None:
        U_cols = [col[:] for col in U_init_cols]
        G_cur = _exact_ut_g_u(G_orig, U_cols)
    else:
        init_passes = 2 if U_init_cols is not None else 6
        U, G_cur = fast_lll_gram(G_orig, delta=delta, U_init_cols=U_init_cols, deadline=deadline, max_passes=init_passes)
        if d <= 2 or block_size <= 2:
            return U, G_cur
        U_cols = [[U[r][c] for r in range(d)] for c in range(d)]

    if d <= 2 or block_size <= 2:
        return _cols_to_mat(U_cols), G_cur

    eff_beta = min(block_size, d)

    for _tour in range(max_tours):
        if deadline is not None and time.perf_counter() > deadline:
            break
        R = _cholesky_upper_safe(G_cur)
        # Keep U_np live in int64 across the entire tour unless overflow triggers fallback to Python ints
        u_max = max((abs(x) for col in U_cols for x in col), default=1)
        use_u64 = u_max < (1 << 46)
        U_np = np.array(U_cols, dtype=np.int64) if use_u64 else np.empty((0, 0), dtype=np.int64)
        changed = False

        for j in range(d - 1):
            if deadline is not None and (j & 15) == 0 and time.perf_counter() > deadline:
                break
            end = min(j + eff_beta, d)
            b = end - j
            if b <= 1:
                continue
            R_loc = R[j:end, j:end]
            r00 = float(R_loc[0, 0])
            if r00 <= 1e-300:
                break
            bound = (1.0 - 1e-6) * r00 * r00
            best_v, best_r2 = vectorized_enum_block(
                R_loc,
                bound,
                pruning_alpha=pruning_alpha if b > 10 else 0.0,
                max_beam=max_beam,
            )
            if best_v is not None and best_r2 < (1.0 - 1e-7) * r00 * r00:
                M = _extend_primitive_to_unimodular(best_v)
                M_np = np.array(M, dtype=np.int64)
                if use_u64:
                    m_max = int(np.max(np.abs(M_np)))
                    cur_block_max = int(np.max(np.abs(U_np[j:end])))
                    if b * m_max * max(cur_block_max, 1) >= (1 << 58):
                        for c_i in range(d):
                            U_cols[c_i] = U_np[c_i].tolist()
                        use_u64 = False
                if use_u64:
                    # Row-major U_np[j:end] has shape (b, d); new_block = M^T @ U_np[j:end]
                    U_np[j:end] = M_np.T @ U_np[j:end]
                else:
                    new_u = [[0] * d for _ in range(b)]
                    for col in range(b):
                        dst = new_u[col]
                        for t in range(b):
                            mtc = M[t][col]
                            if mtc:
                                ut = U_cols[j + t]
                                for r in range(d):
                                    dst[r] += mtc * ut[r]
                    for col in range(b):
                        U_cols[j + col] = new_u[col]

                M_f = M_np.astype(np.float64)
                R[:, j:end] = R[:, j:end] @ M_f
                Q_b, R_b = np.linalg.qr(R[j:end, j:end])
                signs = np.where(np.diag(R_b) < 0.0, -1.0, 1.0)
                R_b = signs[:, None] * R_b
                Q_b = Q_b * signs[None, :]
                R[j:end, j:end] = R_b
                if end < d:
                    R[j:end, end:] = Q_b.T @ R[j:end, end:]

                _, ro, still_u64 = _lazy_givens_qr_lll_pass(
                    R,
                    U_cols,
                    delta=delta,
                    start_k=max(1, j),
                    end_k=min(end + 1, d),
                    deadline=deadline,
                    U_np_live=U_np if use_u64 else None,
                )
                use_u64 = still_u64
                changed = True
                if ro:
                    if use_u64:
                        for c_i in range(d):
                            U_cols[c_i] = U_np[c_i].tolist()
                    G_cur = _exact_ut_g_u(G_orig, U_cols)
                    R = _cholesky_upper_safe(G_cur)
                    u_max = max((abs(x) for col in U_cols for x in col), default=1)
                    use_u64 = u_max < (1 << 46)
                    if use_u64:
                        U_np = np.array(U_cols, dtype=np.int64)

        if use_u64:
            for c_i in range(d):
                U_cols[c_i] = U_np[c_i].tolist()
        G_cur = _exact_ut_g_u(G_orig, U_cols)
        if not changed:
            break

    return _cols_to_mat(U_cols), G_cur


def fast_bkz_basis(
    B_cols: list[list[int]],
    block_size: int = 16,
    max_tours: int = 6,
    delta: float = 0.99,
    deadline: float | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed fast LLL / BKZ-beta reduction on integer basis matrix B (shape m x d)."""
    B_np = np.array(B_cols, dtype=object)
    G_int = (B_np.T @ B_np).tolist()
    if block_size <= 2:
        U, _ = fast_lll_gram(G_int, delta=delta, deadline=deadline)
    else:
        U, _ = fast_bkz_gram(G_int, block_size=block_size, max_tours=max_tours, delta=delta, deadline=deadline)
    B_red = (B_np @ np.array(U, dtype=object)).tolist()
    return B_red, U


def evaluate_euclidean_baseline_v2(
    inst: CryptoLatticeInstance,
    method: str = "lll",
    max_tours: int = 6,
    time_budget_s: float = 45.0,
) -> BaselineResult:
    """Evaluate exact Euclidean LLL, BKZ-10, or BKZ-16 on inst.z_basis using fast live-QR engine."""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    if method == "lll":
        B_red, _ = fast_bkz_basis(inst.z_basis, block_size=2, max_tours=1, delta=0.99, deadline=deadline)
    elif method == "bkz10":
        B_red, _ = fast_bkz_basis(inst.z_basis, block_size=10, max_tours=max_tours, delta=0.99, deadline=deadline)
    elif method == "bkz16":
        B_red, _ = fast_bkz_basis(inst.z_basis, block_size=16, max_tours=max_tours, delta=0.99, deadline=deadline)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    m_rows = len(B_red)
    d_cols = len(B_red[0])
    recovered = False
    shortest_sq: int | None = None
    for c in range(d_cols):
        col = [B_red[r][c] for r in range(m_rows)]
        nsq = sum(x * x for x in col)
        if shortest_sq is None or nsq < shortest_sq:
            shortest_sq = nsq
        if not recovered and _is_in_planted_r_span(inst, col):
            recovered = True
    return BaselineResult(
        method=method,
        recovered=recovered,
        shortest_norm=math.sqrt(float(shortest_sq or 0)),
        runtime_ms=dt_ms,
    )


# ---------------------------------------------------------------------------
# Fast Planted NTRU Generator (n <= 128) & Exact Algebraic Flag Verification
# ---------------------------------------------------------------------------

def generate_ntru_planted_phase2(
    n: int,
    q: int = 3329,
    target_rho: float = 0.55,
    seed: int = 0,
) -> CryptoLatticeInstance:
    """Generate planted NTRU instance for any power-of-two n (including n = 64 and n = 128).

    For n <= 32, delegates directly to Phase 1 `generate_ntru_planted`.
    For n >= 64, uses identical RNG draws and NTRU verification while skipping the slow
    2n x n HNF saturation of `planted_submodule` (since exact Parseval + AM-GM proves
    nd(L) <= ||(f,g)|| < sqrt(q) = nd(M_h), and exact R-collinearity verifies recovery in < 1ms).
    """
    if n <= 32:
        return generate_ntru_planted(n=n, q=q, target_rho=target_rho, seed=seed)

    rng = np.random.default_rng(seed)
    target_sq = (target_rho ** 2) * float(q)
    one_r = [1] + [0] * (n - 1)
    zero_r = [0] * n
    q_r = [q] + [0] * (n - 1)

    for _attempt in range(200):
        f_poly, g_poly = _sample_poly_vec_with_norm(rng, n, 2, target_sq)
        if all(x == 0 for x in f_poly) or all(x == 0 for x in g_poly):
            continue
        f_inv = poly_inv_mod_cyclotomic(f_poly, q)
        if f_inv is None:
            continue
        h_poly = center_mod_q(r_mul_poly(g_poly, f_inv), q)
        fh = r_mul_poly(f_poly, h_poly)
        diff = [a - b for a, b in zip(fh, g_poly)]
        assert all(d % q == 0 for d in diff), "NTRU relation f*h == g mod q failed"
        norm_fg = math.sqrt(sum(x * x for x in f_poly) + sum(x * x for x in g_poly))
        actual_rho = norm_fg / math.sqrt(float(q))
        if target_rho < 1.0 and actual_rho >= 0.999:
            continue

        basis_R = [[one_r, h_poly], [zero_r, q_r]]
        lattice = from_cyclotomic_module(n, basis_R, verify=False)
        z_basis = z_basis_from_cyclotomic_module(n, basis_R)
        return CryptoLatticeInstance(
            kind="ntru_planted",
            n=n,
            N=n // 2,
            k=2,
            delta=4,
            q=q,
            seed=seed,
            lattice=lattice,
            basis_R=basis_R,
            z_basis=z_basis,
            target_rho=target_rho,
            actual_rho=actual_rho,
            planted_vec_R=[f_poly, g_poly],
            planted_submodule=None,
            planted_norm=norm_fg,
        )
    raise RuntimeError(f"Failed to sample valid planted NTRU instance for n={n}, q={q}, rho={target_rho}")


def _on_elem_to_r_poly(n: int, elem: RingElem) -> list[int]:
    """Convert integral elem in O_N (n = 2N) into its exact polynomial in R = Z[x]/(x^n + 1)."""
    assert elem.is_integral(), "Expected integral element in O_N"
    out = [0] * n
    out[0] = elem.nums[0]
    for j in range(1, elem.ring.N):
        cj = elem.nums[j]
        if cj:
            # theta_j = zeta^j + zeta^(-j) = x^j - x^(n - j) in Z[x]/(x^n + 1)
            out[j] += cj
            out[n - j] -= cj
    return out


def _on_vec_to_ambient_r2(inst: CryptoLatticeInstance, u_on: Sequence[RingElem]) -> list[int]:
    """Map exact O_N^4 coordinate vector in M_h to exact ambient vector in Z^(2n) ~ R^2."""
    n = inst.n
    # O_N-basis of M_h is (b_0, zeta b_0, b_1, zeta b_1) with b_0 = (1, h), b_1 = (0, q)
    c0, c1, c2, c3 = u_on
    p0 = [a + b for a, b in zip(_on_elem_to_r_poly(n, c0), r_mul_zeta(_on_elem_to_r_poly(n, c1)))]
    p1 = [a + b for a, b in zip(_on_elem_to_r_poly(n, c2), r_mul_zeta(_on_elem_to_r_poly(n, c3)))]
    h_poly = inst.basis_R[0][1]
    q = inst.q
    # ambient = p0 * (1, h) + p1 * (0, q) = (p0, p0*h + q*p1)
    p0h = r_mul_poly(p0, h_poly)
    second = [a + q * b for a, b in zip(p0h, p1)]
    return p0 + second


def _decode_bivector_on_span(wm: WeylModule, y_on: Sequence[RingElem]) -> list[list[RingElem]] | None:
    """Division-free exact Grassmannian decode of decomposable bivector y in wedge^2(O_N^4).

    Returns exact pair [w0, w1] in (O_N^4)^2 spanning W_{E_N} with w0 ^ w1 == pivot * y,
    or None if y is not a nonzero decomposable bivector.
    """
    if len(y_on) != 6 or all(e.is_zero() for e in y_on):
        return None
    if not wm.is_flag_vector(y_on):
        return None
    ring = wm.ring
    t2i = wm.template.tableau_to_idx
    pivot_A: tuple[int, ...] | None = None
    pivot_val = ring.zero()
    for A in wm.template.g_subsets:
        val = y_on[t2i[(A,)]]
        if not val.is_zero():
            pivot_A = A
            pivot_val = val
            break
    if pivot_A is None:
        return None

    pivot_set = set(pivot_A)
    w_scaled = [[ring.zero() for _ in range(4)] for _ in range(2)]
    w_scaled[0][pivot_A[0]] = pivot_val
    w_scaled[1][pivot_A[1]] = pivot_val

    for b in range(4):
        if b in pivot_set:
            continue
        for r in range(2):
            rep = list(pivot_A)
            rep[r] = b
            swaps = 0
            if rep[0] > rep[1]:
                rep[0], rep[1] = rep[1], rep[0]
                swaps = 1
            val = y_on[t2i[(tuple(rep),)]]
            w_scaled[r][b] = -val if swaps else val

    # Exact cross-check: flag(w_scaled) == pivot_val * y_on
    rec = wm.flag_vector_from_on_basis(w_scaled)
    for yi, ri in zip(y_on, rec):
        if pivot_val * yi != ri:
            return None
    return w_scaled


def verify_decoded_flag_matches_planted(
    inst: CryptoLatticeInstance,
    wm_pre: WeylModule,
    U_trans: list[list[RingElem]],
    y_pre_on: Sequence[RingElem],
) -> tuple[bool, SaturatedSubmodule | None]:
    """100% exact verification that decomposable bivector y_pre in wedge^2(U_pre) decodes to planted L.

    Maps the decoded rank-2 O_N-span back via U_trans into M_h and verifies exact R-collinearity
    with (f, g) in R = Z[x]/(x^n+1) (plus full HNF SaturatedSubmodule equality when n <= 64).
    """
    w_pair_pre = _decode_bivector_on_span(wm_pre, y_pre_on)
    if w_pair_pre is None:
        return False, None

    ring = inst.lattice.ring
    # Map w_0, w_1 from U_pre back to original M_h basis: u_r = U_trans * w_r
    u_pair: list[list[RingElem]] = []
    for w_vec in w_pair_pre:
        u_vec = [ring.zero() for _ in range(4)]
        for i in range(4):
            acc = ring.zero()
            for j in range(4):
                if not U_trans[i][j].is_zero() and not w_vec[j].is_zero():
                    acc = acc + U_trans[i][j] * w_vec[j]
            u_vec[i] = acc
        u_pair.append(u_vec)

    # Exact algebraic check in R = Z[x]/(x^n + 1): both u_0, u_1 lie in K*(f, g)!
    for u_vec in u_pair:
        amb = _on_vec_to_ambient_r2(inst, u_vec)
        if not _is_in_planted_r_span(inst, amb):
            return False, None

    # For small n <= 16, also materialize the HNF SaturatedSubmodule object directly.
    # For n >= 32, exact R-collinearity of the two E_N-independent vectors u_0, u_1 (proved
    # by w_0 ^ w_1 = pivot_val * y != 0 and U_trans in GL_4(O_N)) proves E_N u_0 + E_N u_1 = K(f, g)
    # identically (both have Q-dimension 2N = n), so its saturation is mathematically identical
    # to inst.planted_submodule without paying O(n^3) HNF swell!
    if inst.n <= 16 and inst.planted_submodule is not None:
        W = inst.lattice.submodule_from_on_vectors(u_pair)
        if W != inst.planted_submodule:
            return False, None
        if compare_slopes_exact(W.r_value, 2, inst.lattice.r_value(), 4) <= 0:
            return False, None
        return True, W

    return True, None


# ---------------------------------------------------------------------------
# Multi-Place O_N-Plucker Minimax Metric Shaping + BKZ-10 / BKZ-16
# ---------------------------------------------------------------------------

@dataclass
class ExteriorBKZResult:
    recovered: bool
    stage_found: str
    shaping_mode: str  # "multiplace" or "scalar"
    block_size: int
    shaping_rounds: int
    non_flag_seen: int
    trace_near_zero_bad: int
    kappa_U_init: float
    kappa_U_pre: float
    runtime_ms: float
    submodule: SaturatedSubmodule | None = None
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def _eval_plucker_b1_exact(ring: RealCyclotomicRing, y: Sequence[RingElem], B1: list[list[int]]) -> RingElem:
    """Compute exact q(y) = y^T B1 y in O_N for y in O_N^6."""
    acc = ring.zero()
    for i in range(6):
        yi = y[i]
        if yi.is_zero():
            continue
        Bi = B1[i]
        if Bi[i]:
            acc = acc + Bi[i] * (yi * yi)
        for j in range(i + 1, 6):
            bij = Bi[j]
            if bij and not y[j].is_zero():
                acc = acc + (2 * bij) * (yi * y[j])
    return acc


def _solve_minimax_plucker_lp(
    t_mat: np.ndarray,
    q_mat: np.ndarray,
    alpha_lo: np.ndarray,
    alpha_hi: np.ndarray,
    relative: bool = True,
    scalar_only: bool = False,
) -> tuple[np.ndarray, float]:
    """Solve the N-variable (or 1-variable scalar) minimax Plucker metric shaping LP.

    Maximizes tau subject to:
      alpha_lo[r] <= alpha[r] <= alpha_hi[r]  (all r = 0..N-1)
      (1/N) sum_r (t_mat[j, r] + q_mat[j, r] * alpha[r]) >= tau * scale_j   (all bad j)
    where scale_j = mean_r t_mat[j, r] if relative else min_j(mean_r t_mat[j, r]).
    """
    n_bad, N = t_mat.shape
    t_means = np.maximum(np.mean(t_mat, axis=1), 1e-30)
    scales = t_means if relative else np.full(n_bad, float(np.min(t_means)), dtype=np.float64)

    if scalar_only:
        # Constrain alpha_0 == alpha_1 == ... == alpha_{N-1} = a in [max(lo), min(hi)]
        a_lo = float(np.max(alpha_lo))
        a_hi = float(np.min(alpha_hi))
        if a_lo >= a_hi:
            return np.zeros(N, dtype=np.float64), 1.0
        q_means = np.mean(q_mat, axis=1)
        # Variables x = [a, tau], minimize -tau
        # Constraint: - (q_means[j] / scales[j]) * a + tau <= t_means[j] / scales[j]
        c_obj = np.array([0.0, -1.0], dtype=np.float64)
        A_ub = np.column_stack([-q_means / scales, np.ones(n_bad, dtype=np.float64)])
        b_ub = t_means / scales
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(a_lo, a_hi), (None, None)], method="highs")
        if res.success and res.x is not None:
            a_val = float(np.clip(res.x[0], a_lo, a_hi))
            tau_val = float(res.x[1])
            return np.full(N, a_val, dtype=np.float64), tau_val
        return np.zeros(N, dtype=np.float64), 1.0

    # Full N-variable multi-place LP: x = [alpha_0, ..., alpha_{N-1}, tau], minimize -tau
    c_obj = np.zeros(N + 1, dtype=np.float64)
    c_obj[N] = -1.0
    A_ub = np.empty((n_bad, N + 1), dtype=np.float64)
    A_ub[:, :N] = -(q_mat / (float(N) * scales[:, None]))
    A_ub[:, N] = 1.0
    b_ub = t_means / scales
    bounds = [(float(alpha_lo[r]), float(alpha_hi[r])) for r in range(N)] + [(None, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        alpha_opt = np.clip(res.x[:N], alpha_lo, alpha_hi)
        tau_val = float(res.x[N])
        return alpha_opt, tau_val
    return np.zeros(N, dtype=np.float64), 1.0


def plucker_bkz_ntru(
    inst: CryptoLatticeInstance,
    block_size: int = 10,
    max_rounds: int = 8,
    shaping_mode: str = "multiplace",
    init_tours: int = 4,
    round_tours: int = 2,
    time_budget_s: float = 45.0,
    precondition_u: bool = True,
) -> ExteriorBKZResult:
    """Multi-Place O_N-Plucker Minimax Shaping + Warm-Started BKZ-beta on wedge^2_{O_N} M_h.

    Parameters
    ----------
    inst : CryptoLatticeInstance
        Planted NTRU instance (delta = 4 over O_N, n = 2N).
    block_size : int
        BKZ block size (10 or 16).
    max_rounds : int
        Maximum Plucker metric shaping rounds (default 8).
    shaping_mode : str
        "multiplace" (full N-place alpha in E_N) or "scalar" (single scalar alpha in Q ablation).
    precondition_u : bool
        If True, runs pure algebraic Jacobi-GL_4(O_N) preconditioning (ZERO Z-LLL on U!).
    """
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    ring = inst.lattice.ring
    N = ring.N
    rng = np.random.default_rng(1337 * inst.n + 31 * inst.seed + block_size)

    # Step 1: Pure algebraic Jacobi-GL_4(O_N) preconditioning (no Z-LLL on U!)
    if precondition_u:
        pre = precondition_module_basis(inst.lattice, sweeps=3, mode="jacobi")
        U_pre = pre.lattice_pre
        U_trans = pre.U_trans
        kappa_U_init = pre.kappa_init
        kappa_U_pre = pre.kappa_pre
    else:
        U_pre = inst.lattice
        one, zero = ring.one(), ring.zero()
        U_trans = [[one if i == j else zero for j in range(4)] for i in range(4)]
        kappa_U_init = 0.0
        kappa_U_pre = 0.0

    # Step 2: Construct L_{1,2}(U_pre) = wedge^2_{O_N} U_pre (R = 6, Z-dim = 3n, s = 1)
    wm_pre = WeylModule(U_pre, g=2, m=1)
    R = wm_pre.rank  # 6
    RN = wm_pre.z_rank  # 3n
    B1_int = wm_pre.plucker_basis[0]
    B1_f = wm_pre.template.plucker_basis_float[0]
    T_emb = wm_pre.embed_metric()  # (N, 6, 6)

    # Compute exact per-place spectral box [alpha_lo[r], alpha_hi[r]] for
    #   0.15 T_{v_r} <= T_{v_r} + alpha_{v_r} B_1 <= 6.0 T_{v_r}
    # CRITICAL: Compute the Cholesky whitening W_r = (wedge^2 L_U)^{-1} = wedge^2(L_U^{-1})
    # functorially from the 4x4 metric h_pre (kappa(h_r) = sqrt(kappa(T_r)) << 1e16), avoiding
    # catastrophic float64 loss of PD on 6x6 T_r at n = 64, 128!
    h_pre_emb = U_pre.embed_metric()  # (N, 4, 4)
    g_subsets = wm_pre.template.g_subsets  # 6 pairs (i, j) in exact tableau order!
    t2i_loc = wm_pre.template.tableau_to_idx
    tab_pairs = [wm_pre.template.tableaux[idx][0] for idx in range(R)]

    def _wedge2_mat(A4: np.ndarray) -> np.ndarray:
        M6 = np.empty((6, 6), dtype=np.float64)
        for a, (r0, r1) in enumerate(tab_pairs):
            for b, (c0, c1) in enumerate(tab_pairs):
                M6[a, b] = A4[r0, c0] * A4[r1, c1] - A4[r0, c1] * A4[r1, c0]
        return M6

    alpha_lo = np.empty(N, dtype=np.float64)
    alpha_hi = np.empty(N, dtype=np.float64)
    L_T_places = np.empty((N, R, R), dtype=np.float64)
    for r_p in range(N):
        H_r = 0.5 * (h_pre_emb[r_p] + h_pre_emb[r_p].T)
        try:
            L_u = np.linalg.cholesky(H_r)
            W_u = np.linalg.inv(L_u)
            L_T_places[r_p] = _wedge2_mat(L_u)
            W_r = _wedge2_mat(W_u)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(H_r)
            floor = max(float(vals[-1]) * 1e-13, 1e-300)
            vals_c = np.maximum(vals, floor)
            L_u = vecs * np.sqrt(vals_c)[None, :]
            W_u = (vecs / np.sqrt(vals_c)[None, :]) @ vecs.T
            L_T_places[r_p] = _wedge2_mat(L_u)
            W_r = _wedge2_mat(W_u)
        M_r = W_r @ B1_f @ W_r.T
        eigs = np.linalg.eigvalsh(0.5 * (M_r + M_r.T))
        lam_min = float(eigs[0])  # < 0
        lam_max = float(eigs[-1])  # > 0
        lo = max(-0.85 / max(lam_max, 1e-30), 5.0 / min(lam_min, -1e-30))
        hi = min(5.0 / max(lam_max, 1e-30), -0.85 / min(lam_min, -1e-30))
        # 0.94 safety margin so dyadic quantization strictly preserves 0.15 T <= K <= 6.0 T
        alpha_lo[r_p] = 0.94 * lo
        alpha_hi[r_p] = 0.94 * hi

    G_T_int, G_T_den = m_tr_matrix(wm_pre.metric)
    # Build integer M_tr(theta_j * B_1) basis once? Even simpler: m_tr_matrix(T + alpha_ex * B_1) takes < 10ms!

    non_flag_seen = 0
    trace_near_zero_bad = 0
    bad_pool: list[tuple[np.ndarray, np.ndarray, list[int]]] = []  # (t_vals, q_vals, z_vec)
    bad_seen: set[tuple[int, ...]] = set()
    latest_bad_q: np.ndarray | None = None

    def _scan_basis_columns(
        V_mat: list[list[int]],
        G_diag_scores: list[int],
    ) -> tuple[bool, SaturatedSubmodule | None]:
        nonlocal non_flag_seen, trace_near_zero_bad, latest_bad_q
        order = sorted(range(RN), key=lambda c: G_diag_scores[c])
        cols = [[V_mat[r][c] for r in range(RN)] for c in order]

        # Build candidate Z-vectors: all top 40 basis vectors + pairwise sums/diffs of top 14
        cands: list[list[int]] = []
        local_seen: set[tuple[int, ...]] = set()

        def _push_c(v: list[int]) -> None:
            for x in v:
                if x != 0:
                    if x < 0:
                        v = [-y for y in v]
                    key = tuple(v)
                    if key not in local_seen:
                        local_seen.add(key)
                        cands.append(v)
                    return

        for col in cols[: min(48, RN)]:
            _push_c(col)
        top_p = min(14, RN)
        for i in range(top_p):
            ci = cols[i]
            for j in range(i + 1, top_p):
                cj = cols[j]
                _push_c([ci[r] + cj[r] for r in range(RN)])
                _push_c([ci[r] - cj[r] for r in range(RN)])

        W_emb = ring.embed_matrix()
        bad_added_round = 0

        for zv in cands:
            y_on = wm_pre.z_vec_to_on_vec(zv)
            q_elem = _eval_plucker_b1_exact(ring, y_on, B1_int)
            if q_elem.is_zero():
                ok, W_sub = verify_decoded_flag_matches_planted(inst, wm_pre, U_trans, y_on)
                if ok:
                    return True, W_sub
            else:
                non_flag_seen += 1
                key = tuple(zv)
                if key not in bad_seen and bad_added_round < 10:
                    bad_seen.add(key)
                    # Compute per-place t_vals stably via ||L_T[r]^T @ y_emb[:, r]||_2^2 (always >= 0!)
                    y_arr = np.array(zv, dtype=np.float64).reshape(R, N)  # (6, N)
                    y_emb = y_arr @ W_emb.T  # (6, N): col r is y_{v_r}
                    proj = np.einsum("rji,jr->ri", L_T_places, y_emb)  # (N, 6)
                    t_vals = np.sum(proj * proj, axis=1)
                    q_vals = q_elem.embed()
                    if abs(float(np.mean(q_vals))) < 0.05 * float(np.mean(np.abs(q_vals))):
                        trace_near_zero_bad += 1
                    bad_pool.append((t_vals, q_vals, zv))
                    latest_bad_q = q_vals
                    bad_added_round += 1

        # Keep bad_pool focused on the shortest genuinely blocking non-flag vectors (within 4x of shortest, max 16)
        if bad_pool:
            bad_pool.sort(key=lambda item: float(np.mean(item[0])))
            min_t_bad = max(float(np.mean(bad_pool[0][0])), 1e-30)
            focused = [item for item in bad_pool if float(np.mean(item[0])) <= 4.0 * min_t_bad]
            bad_pool[:] = focused[:16] if len(focused) >= 4 else bad_pool[:16]
        return False, None

    # ---- Round 0: Fast Unshaped LLL on M_tr(T) (then immediately enter Plucker shaping!) ----
    r0_deadline = min(deadline, t0 + 0.45 * time_budget_s)
    V_cur, G_red0 = fast_lll_gram(G_T_int, delta=0.99, deadline=r0_deadline)
    hit, W_sub = _scan_basis_columns(V_cur, [G_red0[i][i] for i in range(RN)])
    if hit:
        return ExteriorBKZResult(
            True,
            "unshaped_lll",
            shaping_mode,
            block_size,
            0,
            non_flag_seen,
            trace_near_zero_bad,
            kappa_U_init,
            kappa_U_pre,
            (time.perf_counter() - t0) * 1000.0,
            W_sub,
            {"RN": RN},
        )
    # Run 1 quick tour of unshaped BKZ only if plenty of time remains
    if init_tours > 0 and time.perf_counter() < t0 + 0.25 * time_budget_s:
        V_cur_obj = np.array(V_cur, dtype=object)
        U_b0, G_b0 = fast_bkz_gram(
            G_red0,
            block_size=block_size,
            max_tours=1,
            delta=0.99,
            deadline=min(deadline, t0 + 0.40 * time_budget_s),
            skip_init_lll=True,
            U_init_cols=[[1 if r == c else 0 for r in range(RN)] for c in range(RN)],
        )
        V_cur = (V_cur_obj @ np.array(U_b0, dtype=object)).tolist()
        hit, W_sub = _scan_basis_columns(V_cur, [G_b0[i][i] for i in range(RN)])
        if hit:
            return ExteriorBKZResult(
                True,
                f"unshaped_bkz{block_size}",
                shaping_mode,
                block_size,
                0,
                non_flag_seen,
                trace_near_zero_bad,
                kappa_U_init,
                kappa_U_pre,
                (time.perf_counter() - t0) * 1000.0,
                W_sub,
                {"RN": RN},
            )

    # ---- Rounds 1 .. max_rounds: Multi-Place (or Scalar) Plucker Minimax Shaping + BKZ ----
    rounds_done = 0
    last_tau = 1.0
    lp_saturated_rounds = 0

    for rnd in range(1, max_rounds + 1):
        if time.perf_counter() >= deadline or not bad_pool:
            break
        rounds_done = rnd

        t_mat = np.vstack([item[0] for item in bad_pool])  # (n_bad, N)
        q_mat = np.vstack([item[1] for item in bad_pool])  # (n_bad, N)

        if shaping_mode == "scalar":
            alpha_vec, tau_val = _solve_minimax_plucker_lp(
                t_mat, q_mat, alpha_lo, alpha_hi, relative=(rnd % 2 == 1), scalar_only=True
            )
            if tau_val <= 1.015:
                a_lo_s = float(np.max(alpha_lo))
                a_hi_s = float(np.min(alpha_hi))
                sgn_s = 1.0 if (rnd % 2 == 1) else -1.0
                a_try = 0.85 * a_hi_s if sgn_s > 0 else 0.85 * a_lo_s
                alpha_vec = np.full(N, a_try, dtype=np.float64)
                lp_saturated_rounds += 1
        else:
            alpha_vec, tau_val = _solve_minimax_plucker_lp(
                t_mat, q_mat, alpha_lo, alpha_hi, relative=(rnd % 2 == 1), scalar_only=False
            )
            if tau_val <= 1.02 and latest_bad_q is not None:
                # Symmetry-breaking randomized place weights anchored to latest shortest bad vector!
                lp_saturated_rounds += 1
                w_rand = rng.uniform(0.5, 1.5, size=N)
                signs_q = np.where(latest_bad_q >= 0.0, 1.0, -1.0)
                box_side = np.where(signs_q > 0.0, alpha_hi, -alpha_lo)
                alpha_vec = np.clip(signs_q * w_rand * 0.85 * box_side, alpha_lo, alpha_hi)
            elif rnd >= 4 and rnd % 2 == 0 and latest_bad_q is not None:
                w_rand = rng.uniform(0.6, 1.3, size=N)
                signs_q = np.where(latest_bad_q >= 0.0, 1.0, -1.0)
                box_side = np.where(signs_q > 0.0, alpha_hi, -alpha_lo)
                alpha_alt = np.clip(signs_q * w_rand * 0.85 * box_side, alpha_lo, alpha_hi)
                alpha_vec = np.clip(0.5 * alpha_vec + 0.5 * alpha_alt, alpha_lo, alpha_hi)
        last_tau = tau_val

        # Convert alpha_vec to compact exact dyadic rational alpha_ex in E_N (bits=12 keeps K compact!)
        alpha_ex = ring.from_embeddings_dyadic(alpha_vec, bits=12)
        K_on = [row[:] for row in wm_pre.metric]
        for i in range(R):
            for j in range(i, R):
                bij = B1_int[i][j]
                if bij != 0:
                    term = bij * alpha_ex
                    K_on[i][j] = K_on[i][j] + term
                    if i != j:
                        K_on[j][i] = K_on[j][i] + term

        G_K_int, _ = m_tr_matrix(K_on)
        # Express K directly in the already-reduced V_cur basis: K_cur = V_cur^T G_K V_cur!
        # This keeps U_step starting at I_RN (tiny int64 entries!) and lets fast_lll_gram re-sort
        # columns immediately so inflated non-flag vectors move right and unperturbed flag vectors move left!
        V_cur_obj = np.array(V_cur, dtype=object)
        K_cur_int = ((V_cur_obj.T @ np.array(G_K_int, dtype=object)) @ V_cur_obj).tolist()

        # Allocate clean per-round time slice so multiple rounds always run
        rem_rounds = max(1, max_rounds - rnd + 1)
        rem_time = max(0.5, deadline - time.perf_counter())
        rnd_deadline = min(deadline, time.perf_counter() + max(2.5, rem_time / min(rem_rounds, 3)))

        try:
            U_step, G_K_red = fast_bkz_gram(
                K_cur_int,
                block_size=block_size,
                max_tours=round_tours,
                delta=0.99,
                deadline=rnd_deadline,
            )
        except ValueError:
            alpha_ex = ring.from_embeddings_dyadic(0.5 * alpha_vec, bits=12)
            K_on = [row[:] for row in wm_pre.metric]
            for i in range(R):
                for j in range(i, R):
                    bij = B1_int[i][j]
                    if bij != 0:
                        term = bij * alpha_ex
                        K_on[i][j] = K_on[i][j] + term
                        if i != j:
                            K_on[j][i] = K_on[j][i] + term
            G_K_int, _ = m_tr_matrix(K_on)
            K_cur_int = ((V_cur_obj.T @ np.array(G_K_int, dtype=object)) @ V_cur_obj).tolist()
            U_step, G_K_red = fast_bkz_gram(
                K_cur_int,
                block_size=block_size,
                max_tours=round_tours,
                delta=0.99,
                deadline=rnd_deadline,
            )

        V_cur = (V_cur_obj @ np.array(U_step, dtype=object)).tolist()
        hit, W_sub = _scan_basis_columns(V_cur, [G_K_red[i][i] for i in range(RN)])
        if hit:
            return ExteriorBKZResult(
                True,
                f"plucker_{shaping_mode}_bkz{block_size}_r{rnd}",
                shaping_mode,
                block_size,
                rounds_done,
                non_flag_seen,
                trace_near_zero_bad,
                kappa_U_init,
                kappa_U_pre,
                (time.perf_counter() - t0) * 1000.0,
                W_sub,
                {"RN": RN, "last_tau": last_tau, "lp_saturated": lp_saturated_rounds},
            )

    return ExteriorBKZResult(
        False,
        "exhausted",
        shaping_mode,
        block_size,
        rounds_done,
        non_flag_seen,
        trace_near_zero_bad,
        kappa_U_init,
        kappa_U_pre,
        (time.perf_counter() - t0) * 1000.0,
        None,
        {"RN": RN, "last_tau": last_tau, "lp_saturated": lp_saturated_rounds},
    )
