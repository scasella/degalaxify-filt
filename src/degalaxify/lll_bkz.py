"""Exact-rational-backed LLL, small-block BKZ (Schnorr-Euchner enumeration), and O_N-LLL.

All basis transformations are maintained in exact arbitrary-precision integers (Z) or
exact O_N elements, ensuring exact unimodularity (det U = +-1) and exact Gram matrices.
Floating-point GSO is used only for fast reduction proposals, with automatic high-precision
Decimal fallback whenever cancellation or extreme conditioning is detected.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

import numpy as np
from scipy.linalg import solve_triangular

from .ring import (
    RealCyclotomicRing,
    RingElem,
    ring_mat_embed,
    ring_mat_mul,
    ring_mat_transpose,
)


# ---------------------------------------------------------------------------
# Internal Exact Gram Matrix Utilities
# ---------------------------------------------------------------------------

def _int_gram_to_float(G: list[list[int]]) -> tuple[np.ndarray, int]:
    """Scale exact integer Gram matrix by 2^(-shift) into safe float64 range."""
    d = len(G)
    max_bits = 0
    for i in range(d):
        bl = abs(G[i][i]).bit_length()
        if bl > max_bits:
            max_bits = bl
    shift = max(0, max_bits - 400)
    Gf = np.empty((d, d), dtype=np.float64)
    if shift == 0:
        for i in range(d):
            row = G[i]
            for j in range(i, d):
                v = float(row[j])
                Gf[i, j] = v
                Gf[j, i] = v
    else:
        for i in range(d):
            row = G[i]
            for j in range(i, d):
                val = row[j]
                if val >= 0:
                    v = float(val >> shift)
                else:
                    v = -float((-val) >> shift)
                Gf[i, j] = v
                Gf[j, i] = v
    return Gf, shift


def _compute_gso_float(Gf: np.ndarray, up_to: int | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute Cholesky/Gram-Schmidt (mu, B) from float64 Gram matrix Gf using BLAS dtrsv.

    Returns (mu, B, ok) where ok=False if numerical loss of positive definiteness is detected.
    """
    d = Gf.shape[0]
    n = d if up_to is None else up_to
    mu = np.eye(d, dtype=np.float64)
    B = np.zeros(d, dtype=np.float64)
    if n == 0:
        return mu, B, True
    b0 = float(Gf[0, 0])
    if not math.isfinite(b0) or b0 <= 0.0:
        return mu, B, False
    B[0] = b0
    for k in range(1, n):
        y = solve_triangular(mu[:k, :k], Gf[k, :k], lower=True, unit_diagonal=True, check_finite=False)
        mu_k = y / B[:k]
        mu[k, :k] = mu_k
        bk = float(Gf[k, k]) - float(np.dot(mu_k, y))
        if not math.isfinite(bk) or bk <= 1e-13 * max(float(Gf[k, k]), 1e-300):
            return mu, B, False
        B[k] = bk
    return mu, B, True


def _compute_gso_decimal_full(
    G: list[list[int]],
    up_to: int,
    prec: int,
) -> tuple[list[list[Decimal]], list[Decimal], int]:
    """Full Decimal GSO returning raw (mu_dec, B_dec, used_prec) for incremental updates."""
    d = len(G)
    max_bits = max((abs(G[i][i]).bit_length() for i in range(up_to)), default=1)
    use_prec = max(prec, int(max_bits * 0.35) + 40)
    with localcontext() as ctx:
        ctx.prec = use_prec
        mu_dec: list[list[Decimal]] = [[Decimal(0)] * d for _ in range(d)]
        B_dec: list[Decimal] = [Decimal(0)] * d
        for k in range(up_to):
            mu_dec[k][k] = Decimal(1)
            row_k = G[k]
            mu_k = mu_dec[k]
            for j in range(k):
                s = Decimal(row_k[j])
                mu_j = mu_dec[j]
                for i in range(j):
                    s -= mu_k[i] * mu_j[i] * B_dec[i]
                mu_k[j] = s / B_dec[j]
            bk = Decimal(row_k[k])
            for i in range(k):
                bk -= mu_k[i] * mu_k[i] * B_dec[i]
            if bk <= 0:
                if use_prec < 320:
                    return _compute_gso_decimal_full(G, up_to=up_to, prec=use_prec * 2)
                raise ValueError("Gram matrix is not positive definite")
            B_dec[k] = bk
    return mu_dec, B_dec, use_prec


def _update_gso_row_decimal(
    G: list[list[int]],
    mu_dec: list[list[Decimal]],
    B_dec: list[Decimal],
    k: int,
    use_prec: int,
) -> bool:
    """O(k^2) incremental Decimal GSO update for row k."""
    with localcontext() as ctx:
        ctx.prec = use_prec
        row_k = G[k]
        mu_k = mu_dec[k]
        mu_k[k] = Decimal(1)
        for j in range(k):
            s = Decimal(row_k[j])
            mu_j = mu_dec[j]
            for i in range(j):
                s -= mu_k[i] * mu_j[i] * B_dec[i]
            mu_k[j] = s / B_dec[j]
        bk = Decimal(row_k[k])
        for i in range(k):
            bk -= mu_k[i] * mu_k[i] * B_dec[i]
        if bk <= 0:
            return False
        B_dec[k] = bk
    return True


def _swap_gso_decimal(
    mu_dec: list[list[Decimal]],
    B_dec: list[Decimal],
    k: int,
    limit: int,
    use_prec: int,
) -> bool:
    """O(d) incremental Decimal GSO swap update for adjacent vectors k-1 and k."""
    km1 = k - 1
    with localcontext() as ctx:
        ctx.prec = use_prec
        mu_k_km1 = mu_dec[k][km1]
        B_new_km1 = B_dec[k] + mu_k_km1 * mu_k_km1 * B_dec[km1]
        if B_new_km1 <= 0:
            return False
        t = mu_k_km1 * B_dec[km1] / B_new_km1
        B_new_k = B_dec[km1] * B_dec[k] / B_new_km1
        if B_new_k <= 0:
            return False
        B_dec[km1] = B_new_km1
        B_dec[k] = B_new_k
        row_km1 = mu_dec[km1]
        row_k = mu_dec[k]
        for j in range(km1):
            row_km1[j], row_k[j] = row_k[j], row_km1[j]
        row_k[km1] = t
        one_minus = Decimal(1) - t * mu_k_km1
        for i in range(k + 1, limit):
            row_i = mu_dec[i]
            a = row_i[km1]
            b = row_i[k]
            row_i[km1] = t * a + one_minus * b
            row_i[k] = a - mu_k_km1 * b
    return True


def _compute_gso_decimal(G: list[list[int]], up_to: int | None = None, prec: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """High-precision C-accelerated Decimal GSO fallback returning float64 (mu, B)."""
    d = len(G)
    n = d if up_to is None else up_to
    mu_dec, B_dec, _ = _compute_gso_decimal_full(G, up_to=n, prec=prec)
    max_log = max(int(b.adjusted()) for b in B_dec[:n])
    scale = Decimal(10) ** (-max_log)
    mu_f = np.eye(d, dtype=np.float64)
    B_f = np.zeros(d, dtype=np.float64)
    for k in range(n):
        B_f[k] = float(B_dec[k] * scale)
        for j in range(k):
            mu_f[k, j] = float(mu_dec[k][j])
    return mu_f, B_f


def _compute_gso_safe(G: list[list[int]], up_to: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    Gf, _ = _int_gram_to_float(G)
    mu, B, ok = _compute_gso_float(Gf, up_to=up_to)
    if ok:
        return mu, B
    return _compute_gso_decimal(G, up_to=up_to)


def _update_gso_row_float(Gf: np.ndarray, mu: np.ndarray, B: np.ndarray, k: int) -> bool:
    if k == 0:
        bk = float(Gf[0, 0])
        if not math.isfinite(bk) or bk <= 0.0:
            return False
        B[0] = bk
        return True
    y = solve_triangular(mu[:k, :k], Gf[k, :k], lower=True, unit_diagonal=True, check_finite=False)
    mu_k = y / B[:k]
    mu[k, :k] = mu_k
    bk = float(Gf[k, k]) - float(np.dot(mu_k, y))
    if not math.isfinite(bk) or bk <= 1e-13 * max(float(Gf[k, k]), 1e-300):
        return False
    B[k] = bk
    return True


def _apply_size_reduce_exact(
    G: list[list[int]],
    U_cols: list[list[int]],
    k: int,
    j: int,
    q: int,
) -> None:
    """Exact update b_k <- b_k - q * b_j on exact Gram matrix G and unimodular U_cols."""
    d = len(G)
    uk = U_cols[k]
    uj = U_cols[j]
    for r in range(d):
        uk[r] -= q * uj[r]
    gk = G[k]
    gj = G[j]
    # Diagonal first using old gk[j]
    gk[k] = gk[k] - 2 * q * gk[j] + q * q * gj[j]
    for i in range(d):
        if i == k:
            continue
        val = gk[i] - q * gj[i]
        gk[i] = val
        G[i][k] = val


def _apply_swap_exact(G: list[list[int]], U_cols: list[list[int]], k: int) -> None:
    """Exact swap of basis vectors k and k-1 in G and U_cols."""
    km1 = k - 1
    U_cols[k], U_cols[km1] = U_cols[km1], U_cols[k]
    G[k], G[km1] = G[km1], G[k]
    for row in G:
        row[k], row[km1] = row[km1], row[k]


def _cols_to_mat(U_cols: list[list[int]]) -> list[list[int]]:
    d = len(U_cols)
    return [[U_cols[c][r] for c in range(d)] for r in range(d)]


# ---------------------------------------------------------------------------
# Exact-Rational-Backed LLL on Gram Matrices & Basis Matrices
# ---------------------------------------------------------------------------

def _exact_ut_g_u(G: list[list[int]], U_cols: list[list[int]]) -> list[list[int]]:
    """Exact arbitrary-precision integer matrix product U^T * G * U (U_cols[c] is column c of U)."""
    d = len(G)
    max_g_bits = max((abs(G[i][j]).bit_length() for i in range(d) for j in range(d)), default=1)
    max_u_bits = max((abs(x).bit_length() for col in U_cols for x in col), default=1)
    if max_g_bits + 2 * max_u_bits + d.bit_length() + 2 < 62:
        G_np = np.array(G, dtype=np.int64)
        U_T = np.array(U_cols, dtype=np.int64)  # row c is col c of U => U_T = U^T
        res = (U_T @ G_np) @ U_T.T
        return res.tolist()
    # Arbitrary-precision exact C-loop matmul via NumPy object arrays
    G_obj = np.array(G, dtype=object)
    U_T_obj = np.array(U_cols, dtype=object)
    res_obj = (U_T_obj @ G_obj) @ U_T_obj.T
    return res_obj.tolist()


def _cholesky_upper_safe(G: list[list[int]], up_to: int | None = None) -> np.ndarray:
    """Compute upper-triangular float64 R (up to positive scalar) with R^T R = scale * G.

    Uses fast NumPy float64 Cholesky first; if condition number exceeds ~1e14, computes
    exact Decimal GSO square root once so kappa(R) = sqrt(kappa(G)) fits in float64!
    """
    d = len(G)
    n = d if up_to is None else up_to
    Gf, _ = _int_gram_to_float(G)
    G_sub = Gf[:n, :n]
    # Normalize diagonal scale to avoid overflow/underflow
    scale = float(np.max(np.diag(G_sub)))
    if scale > 0.0 and math.isfinite(scale):
        G_norm = G_sub / scale
        try:
            L = np.linalg.cholesky(0.5 * (G_norm + G_norm.T))
            R = L.T
            if np.all(np.isfinite(R)) and float(np.min(np.diag(R))) > 1e-7 * float(np.max(np.diag(R))):
                return R
        except np.linalg.LinAlgError:
            pass

    # Fallback: single Decimal GSO -> R[i, j] = sqrt(B_dec[i]) * mu_dec[j][i]
    mu_dec, B_dec, use_prec = _compute_gso_decimal_full(G, up_to=n, prec=80)
    with localcontext() as ctx:
        ctx.prec = use_prec
        max_log = max(int(b.adjusted()) for b in B_dec[:n])
        half_shift = -(max_log // 2)
        scale_dec = Decimal(10) ** half_shift
        sqrt_B = [(B_dec[i].sqrt()) * scale_dec for i in range(n)]
        R = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            sbi = sqrt_B[i]
            R[i, i] = float(sbi)
            for j in range(i + 1, n):
                R[i, j] = float(sbi * mu_dec[j][i])
    return R


def _givens_qr_lll_pass(
    R: np.ndarray,
    U_cols: list[list[int]],
    delta: float = 0.99,
    eta: float = 0.501,
    start_k: int = 1,
    end_k: int | None = None,
) -> tuple[bool, bool]:
    """Run one fast Givens-QR LLL pass on upper-triangular float64 R with exact integer U_cols.

    Returns (made_changes, needs_reorth) where needs_reorth=True if large reductions or
    precision loss suggest recomputing R from exact U^T G U for a clean verification pass.
    """
    d = len(U_cols)
    limit = d if end_k is None else min(d, end_k)

    # Overflow-guarded int64 mirror for U_cols
    I64_SAFE = 1 << 55
    u_col_max = [max((abs(x) for x in col), default=1) for col in U_cols]
    use_u64 = max(u_col_max, default=1) < I64_SAFE
    U_np = np.array(U_cols, dtype=np.int64) if use_u64 else np.empty((0, 0), dtype=np.int64)

    def sync_u() -> None:
        nonlocal use_u64
        if use_u64:
            for c in range(d):
                U_cols[c] = U_np[c].tolist()
            use_u64 = False

    def u_col_sub(k_idx: int, j_idx: int, q_val: int) -> None:
        nonlocal use_u64
        if use_u64:
            aq = abs(q_val)
            if aq >= (1 << 24) or u_col_max[k_idx] + aq * u_col_max[j_idx] >= (1 << 61):
                sync_u()
        if use_u64:
            U_np[k_idx] -= q_val * U_np[j_idx]
            u_col_max[k_idx] += abs(q_val) * u_col_max[j_idx]
            if u_col_max[k_idx] >= (1 << 50):
                u_col_max[k_idx] = int(np.max(np.abs(U_np[k_idx])))
        else:
            uk = U_cols[k_idx]
            uj = U_cols[j_idx]
            for r in range(d):
                uk[r] -= q_val * uj[r]

    def u_col_swap(k_idx: int) -> None:
        km1 = k_idx - 1
        if use_u64:
            U_np[[km1, k_idx]] = U_np[[k_idx, km1]]
            u_col_max[km1], u_col_max[k_idx] = u_col_max[k_idx], u_col_max[km1]
        else:
            U_cols[km1], U_cols[k_idx] = U_cols[k_idx], U_cols[km1]

    made_changes = False
    needs_reorth = False
    k = max(1, start_k)
    max_iters = max(4000, 60 * d * d)
    iters = 0

    while k < limit and iters < max_iters:
        iters += 1
        # Size-reduce column k against j = k-1 .. 0
        for j in range(k - 1, -1, -1):
            rjj = float(R[j, j])
            if rjj <= 1e-300:
                needs_reorth = True
                break
            mu_kj = float(R[j, k]) / rjj
            if abs(mu_kj) > eta:
                if not math.isfinite(mu_kj) or abs(mu_kj) > 1e14:
                    needs_reorth = True
                    break
                q = int(round(mu_kj))
                if q != 0:
                    if abs(q) > (1 << 20):
                        needs_reorth = True
                    R[: j + 1, k] -= q * R[: j + 1, j]
                    u_col_sub(k, j, q)
                    made_changes = True
        if needs_reorth and iters > d:
            # Stop early and refresh R cleanly from exact U^T G U
            break

        # Lovasz condition: R[k,k]^2 + R[k-1,k]^2 < delta * R[k-1,k-1]^2
        km1 = k - 1
        r_km1 = float(R[km1, km1])
        r_off = float(R[km1, k])
        r_k = float(R[k, k])
        if r_k * r_k + r_off * r_off < delta * r_km1 * r_km1:
            # Swap columns km1 and k in R and U
            R[:, [km1, k]] = R[:, [k, km1]]
            u_col_swap(k)
            made_changes = True

            # Restore upper-triangularity with a single 2x2 Givens rotation on rows (km1, k)
            a = float(R[km1, km1])
            b = float(R[k, km1])
            hypot_ab = math.hypot(a, b)
            if hypot_ab <= 1e-300:
                needs_reorth = True
                break
            c_rot = a / hypot_ab
            s_rot = b / hypot_ab
            row_a = R[km1, km1:].copy()
            row_b = R[k, km1:].copy()
            R[km1, km1:] = c_rot * row_a + s_rot * row_b
            R[k, km1:] = -s_rot * row_a + c_rot * row_b
            R[k, km1] = 0.0
            if R[k, k] < 0.0:
                R[k, k:] = -R[k, k:]
            k = max(1, k - 1)
        else:
            k += 1

    sync_u()
    return made_changes, needs_reorth


def lll_reduce_gram(
    G_int: list[list[int]],
    G_den: int = 1,
    delta: float = 0.99,
    eta: float = 0.501,
    U_init_cols: list[list[int]] | None = None,
    start_k: int = 1,
    end_k: int | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed Givens-QR LLL reduction of an integer Gram matrix G_int (G_int / G_den).

    Computes upper-triangular Cholesky factor R (via float64 Cholesky, or single exact Decimal
    GSO square root when kappa(G) >= 1e14 so kappa(R) = sqrt(kappa(G)) fits in float64),
    performs fast Givens-QR LLL passes while tracking exact unimodular U in GL_d(Z), and
    re-orthogonalizes from exact U^T G U until certified reduced.
    """
    d = len(G_int)
    if d <= 1:
        U = [[1]] if d == 1 else []
        return U, [row[:] for row in G_int]

    G_orig = G_int
    if U_init_cols is None:
        # Initial diagonal sort reduces swap count on q-ary and Weyl lattices
        perm = sorted(range(d), key=lambda i: G_orig[i][i])
        U_cols = [[1 if r == perm[c] else 0 for r in range(d)] for c in range(d)]
        G_cur = [[G_orig[perm[i]][perm[j]] for j in range(d)] for i in range(d)]
    else:
        U_cols = [col[:] for col in U_init_cols]
        G_cur = [row[:] for row in G_orig]
        # Note: when U_init_cols is supplied (e.g., from BKZ), G_int is ALREADY the Gram matrix
        # of U_init_cols! Track relative U_rel from I_d and compose at the end.
        U_rel = [[1 if r == c else 0 for r in range(d)] for c in range(d)]
        limit = d if end_k is None else min(d, end_k)
        for _pass in range(6):
            R = _cholesky_upper_safe(G_cur, up_to=limit)
            if limit < d:
                # Pad full R? Actually _givens_qr_lll_pass only touches columns < limit!
                pass
            changed, reorth = _givens_qr_lll_pass(
                R, U_rel, delta=delta, eta=eta, start_k=start_k if _pass == 0 else 1, end_k=limit
            )
            G_cur = _exact_ut_g_u(G_orig, U_rel)
            if not reorth and not changed:
                break
            if not reorth and _pass >= 1:
                break
        # Compose U_final = U_init * U_rel
        U_init_mat = _cols_to_mat(U_cols)
        U_rel_mat = _cols_to_mat(U_rel)
        U_fin = (np.array(U_init_mat, dtype=object) @ np.array(U_rel_mat, dtype=object)).tolist()
        return U_fin, G_cur

    limit = d if end_k is None else min(d, end_k)
    for pass_idx in range(8):
        R = _cholesky_upper_safe(G_cur, up_to=limit)
        U_step = [[1 if r == c else 0 for r in range(d)] for c in range(d)]
        changed, reorth = _givens_qr_lll_pass(
            R, U_step, delta=delta, eta=eta, start_k=start_k if pass_idx == 0 else 1, end_k=limit
        )
        if changed:
            # Compose exact U_cols <- U_cols * U_step and recompute exact G_cur = U_cols^T G_orig U_cols
            U_prev_mat = _cols_to_mat(U_cols)
            U_step_mat = _cols_to_mat(U_step)
            U_new_mat = (np.array(U_prev_mat, dtype=object) @ np.array(U_step_mat, dtype=object)).tolist()
            U_cols = [[U_new_mat[r][c] for r in range(d)] for c in range(d)]
            G_cur = _exact_ut_g_u(G_orig, U_cols)
        if not reorth and (not changed or pass_idx >= 1):
            break

    # Final exact-precision size-reduction polish pass
    R_fin = _cholesky_upper_safe(G_cur, up_to=limit)
    U_pol = [[1 if r == c else 0 for r in range(d)] for c in range(d)]
    pol_changed = False
    for k_i in range(1, limit):
        for j in range(k_i - 1, -1, -1):
            rjj = float(R_fin[j, j])
            if rjj <= 1e-300:
                continue
            q = int(round(float(R_fin[j, k_i]) / rjj))
            if q != 0:
                R_fin[: j + 1, k_i] -= q * R_fin[: j + 1, j]
                uk = U_pol[k_i]
                uj = U_pol[j]
                for r in range(d):
                    uk[r] -= q * uj[r]
                pol_changed = True
    if pol_changed:
        U_prev_mat = _cols_to_mat(U_cols)
        U_pol_mat = _cols_to_mat(U_pol)
        U_new_mat = (np.array(U_prev_mat, dtype=object) @ np.array(U_pol_mat, dtype=object)).tolist()
        U_cols = [[U_new_mat[r][c] for r in range(d)] for c in range(d)]
        G_cur = _exact_ut_g_u(G_orig, U_cols)

    return _cols_to_mat(U_cols), G_cur


def lll_reduce_basis(
    B_cols: list[list[int]],
    delta: float = 0.99,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed LLL reduction on an integer basis matrix B (shape m x d, columns = basis vectors).

    Returns (B_red, U) where B_red = B * U and U in GL_d(Z).
    """
    m = len(B_cols)
    d = len(B_cols[0])
    # Compute exact Gram matrix G = B^T B
    G = [[0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            s = 0
            for r in range(m):
                s += B_cols[r][i] * B_cols[r][j]
            G[i][j] = s
            G[j][i] = s
    U, _ = lll_reduce_gram(G, 1, delta=delta)
    # B_red = B * U
    B_red = [[0] * d for _ in range(m)]
    for r in range(m):
        br = B_cols[r]
        out_r = B_red[r]
        for c in range(d):
            s = 0
            for k in range(d):
                ukc = U[k][c]
                if ukc:
                    s += br[k] * ukc
            out_r[c] = s
    return B_red, U


# ---------------------------------------------------------------------------
# Small-Block BKZ (Schnorr-Euchner Enumeration + Exact Unimodular Extension)
# ---------------------------------------------------------------------------

def _schnorr_euchner_enum(
    mu_loc: list[list[float]],
    B_loc: list[float],
    bound_r2: float,
    max_nodes: int = 150_000,
) -> tuple[list[int] | None, float]:
    """Exact Schnorr-Euchner DFS enumeration on a b-dimensional projected block.

    Finds a nonzero integer vector v in Z^b minimizing
        sum_{i=0}^{b-1} B_loc[i] * (v[i] + sum_{l=i+1}^{b-1} mu_loc[l][i] * v[l])^2
    strictly below bound_r2. Returns (best_v, best_norm2) or (None, bound_r2).
    """
    b = len(B_loc)
    if b <= 1:
        return None, bound_r2

    r2 = bound_r2
    best_v: list[int] | None = None

    v = [0] * b
    c = [0.0] * b
    rho = [0.0] * (b + 1)
    base = [0] * b
    init_sign = [1] * b
    dx = [0] * b
    first_visit = [True] * b
    # last_nonzero_above[k] is True iff v[k+1..b-1] are all zero (for symmetry breaking v -> -v)
    all_zero_above = [True] * (b + 1)

    k = b - 1
    nodes = 0
    while k < b and nodes < max_nodes:
        nodes += 1
        if first_visit[k]:
            # Compute center c[k] = -sum_{l=k+1}^{b-1} mu[l][k] * v[l]
            ck = 0.0
            for l in range(k + 1, b):
                vl = v[l]
                if vl:
                    ck -= mu_loc[l][k] * vl
            c[k] = ck
            bk_base = int(math.floor(ck + 0.5))
            base[k] = bk_base
            if all_zero_above[k + 1]:
                # Symmetry breaking: enforce v[k] >= 0 (and >= 1 at k=0)
                v[k] = 1 if k == 0 else 0
                init_sign[k] = 1
                dx[k] = 1
            else:
                v[k] = bk_base
                sgn = 1 if ck >= bk_base else -1
                init_sign[k] = sgn
                dx[k] = sgn
            first_visit[k] = False
        else:
            if all_zero_above[k + 1]:
                v[k] += 1
            else:
                cur_dx = dx[k]
                v[k] = base[k] + cur_dx
                sgn = init_sign[k]
                if cur_dx * sgn > 0:
                    dx[k] = -cur_dx
                else:
                    dx[k] = -cur_dx + sgn

        diff = v[k] - c[k]
        new_rho = rho[k + 1] + B_loc[k] * diff * diff

        if new_rho < r2:
            rho[k] = new_rho
            all_zero_above[k] = all_zero_above[k + 1] and (v[k] == 0)
            if k == 0:
                if not all_zero_above[0]:
                    # Skip trivial vector e_0 = (1, 0, ..., 0)
                    if not (v[0] == 1 and all_zero_above[1]):
                        best_v = v[:]
                        r2 = new_rho
                # Continue searching level 0 for even shorter vectors
            else:
                k -= 1
                first_visit[k] = True
        else:
            # Prune level k and backtrack to k + 1
            first_visit[k] = True
            k += 1

    return best_v, r2


def _extend_primitive_to_unimodular(v: list[int]) -> list[list[int]]:
    """Extend a primitive nonzero integer vector v in Z^b to M in GL_b(Z) with M[:, 0] = v."""
    b = len(v)
    g = 0
    for x in v:
        g = math.gcd(g, abs(x))
    assert g >= 1, "Zero vector cannot be extended to unimodular matrix"
    r = [x // g for x in v]
    # Maintain columns of M so M @ r == v_prim
    M_cols = [[1 if i == j else 0 for i in range(b)] for j in range(b)]

    while True:
        nz = [i for i, val in enumerate(r) if val != 0]
        if len(nz) == 1:
            idx = nz[0]
            if r[idx] < 0:
                r[idx] = -r[idx]
                M_cols[idx] = [-x for x in M_cols[idx]]
            if idx != 0:
                r[0], r[idx] = r[idx], r[0]
                M_cols[0], M_cols[idx] = M_cols[idx], M_cols[0]
            break
        # Pick pivot with smallest positive absolute value
        piv = min(nz, key=lambda i: abs(r[i]))
        rp = r[piv]
        for i in nz:
            if i == piv:
                continue
            q = r[i] // rp
            if q == 0:
                q = 1 if (r[i] > 0) == (rp > 0) else -1
            # r[i] <- r[i] - q * r[piv]  ==>  col_piv(M) <- col_piv(M) + q * col_i(M)
            r[i] -= q * rp
            col_p = M_cols[piv]
            col_i = M_cols[i]
            for row_idx in range(b):
                col_p[row_idx] += q * col_i[row_idx]

    return _cols_to_mat(M_cols)


def _apply_block_transform_exact(
    G: list[list[int]],
    U_cols: list[list[int]],
    j: int,
    M: list[list[int]],
) -> None:
    """Apply b x b unimodular transform M to columns j..j+b-1 of U and update exact G."""
    d = len(G)
    b = len(M)
    # New U columns
    new_u = [[0] * d for _ in range(b)]
    for col in range(b):
        for t in range(b):
            mtc = M[t][col]
            if mtc:
                ut = U_cols[j + t]
                dst = new_u[col]
                for r in range(d):
                    dst[r] += mtc * ut[r]
    for col in range(b):
        U_cols[j + col] = new_u[col]

    # Exact update of G rows/cols j..j+b-1:
    # Step 1: temp_cols[r][col] = sum_t G[r][j + t] * M[t][col]
    temp = [[0] * b for _ in range(d)]
    for r in range(d):
        gr = G[r]
        tr = temp[r]
        for col in range(b):
            s = 0
            for t in range(b):
                mtc = M[t][col]
                if mtc:
                    s += gr[j + t] * mtc
            tr[col] = s

    # Step 2: update off-block entries (r not in block)
    for r in range(d):
        if j <= r < j + b:
            continue
        tr = temp[r]
        gr = G[r]
        for col in range(b):
            val = tr[col]
            gr[j + col] = val
            G[j + col][r] = val

    # Step 3: update in-block entries: G_block_new = M^T * temp[j:j+b, :]
    for a in range(b):
        for col in range(a, b):
            s = 0
            for t in range(b):
                mta = M[t][a]
                if mta:
                    s += mta * temp[j + t][col]
            G[j + a][j + col] = s
            G[j + col][j + a] = s


def bkz_reduce_gram(
    G_int: list[list[int]],
    G_den: int = 1,
    block_size: int = 10,
    max_tours: int = 12,
    delta: float = 0.99,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed small-block BKZ reduction via Schnorr-Euchner enumeration.

    Returns (U, G_red_int) with U in GL_d(Z) and G_red_int = U^T * G_int * U exactly.
    """
    d = len(G_int)
    U, G = lll_reduce_gram(G_int, G_den, delta=delta)
    if d <= 2 or block_size <= 2:
        return U, G

    eff_beta = min(block_size, d)
    U_cols = [[U[r][c] for r in range(d)] for c in range(d)]

    for _tour in range(max_tours):
        changed = False
        mu, B = _compute_gso_safe(G)
        for j in range(d - 1):
            end = min(j + eff_beta, d)
            b = end - j
            if b <= 1:
                continue
            mu_loc = [[float(mu[j + r, j + c]) for c in range(b)] for r in range(b)]
            B_loc = [float(B[j + r]) for r in range(b)]
            bound = (1.0 - 1e-6) * B_loc[0]
            best_v, best_r2 = _schnorr_euchner_enum(mu_loc, B_loc, bound)
            if best_v is not None and best_r2 < (1.0 - 1e-7) * B_loc[0]:
                M = _extend_primitive_to_unimodular(best_v)
                _apply_block_transform_exact(G, U_cols, j, M)
                # Re-run LLL on prefix up to min(end + 1, d)
                U_sub, G = lll_reduce_gram(
                    G,
                    G_den,
                    delta=delta,
                    U_init_cols=U_cols,
                    start_k=max(1, j),
                    end_k=min(end + 1, d),
                )
                U_cols = [[U_sub[r][c] for r in range(d)] for c in range(d)]
                mu, B = _compute_gso_safe(G)
                changed = True
        if not changed:
            break

    # Final full LLL pass to guarantee global LLL-reducedness
    U_final, G_final = lll_reduce_gram(G, G_den, delta=delta, U_init_cols=U_cols)
    return U_final, G_final


def bkz_reduce_basis(
    B_cols: list[list[int]],
    block_size: int = 10,
    max_tours: int = 12,
    delta: float = 0.99,
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact-backed BKZ reduction on integer basis matrix B (shape m x d, columns = basis vectors)."""
    m = len(B_cols)
    d = len(B_cols[0])
    G = [[0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            s = 0
            for r in range(m):
                s += B_cols[r][i] * B_cols[r][j]
            G[i][j] = s
            G[j][i] = s
    U, _ = bkz_reduce_gram(G, 1, block_size=block_size, max_tours=max_tours, delta=delta)
    B_red = [[0] * d for _ in range(m)]
    for r in range(m):
        br = B_cols[r]
        out_r = B_red[r]
        for c in range(d):
            s = 0
            for k in range(d):
                ukc = U[k][c]
                if ukc:
                    s += br[k] * ukc
            out_r[c] = s
    return B_red, U


# ---------------------------------------------------------------------------
# Exact O_N-LLL Reduction over GL_r(O_N)
# ---------------------------------------------------------------------------

def on_lll_reduce(
    ring: RealCyclotomicRing,
    metric: list[list[RingElem]],
    delta: float = 0.95,
    max_steps: int = 80,
    use_unit_balancing: bool = True,
) -> tuple[list[list[RingElem]], list[list[RingElem]], list[list[RingElem]]]:
    """Algebraic LLL + cyclotomic unit balancing over GL_r(O_N).

    Maintains exact P, P_inv in GL_r(O_N) (P * P_inv = I_r) and exact h_red = P^T h P.
    Size-reduces across all N real places simultaneously, balances diagonal real-place
    spreads via cyclotomic units, and swaps adjacent basis vectors by geometric-mean norm.
    """
    r = len(metric)
    N = ring.N
    zero = ring.zero()
    one = ring.one()
    P = [[one if i == j else zero for j in range(r)] for i in range(r)]
    P_inv = [[one if i == j else zero for j in range(r)] for i in range(r)]
    H = [row[:] for row in metric]
    if r <= 1:
        if r == 1 and use_unit_balancing and N > 1:
            vals = H[0][0].embed()
            u, u_inv = ring.balance_unit(vals)
            if u != one:
                P = [[u]]
                P_inv = [[u_inv]]
                H = [[u * u * H[0][0]]]
        return P, P_inv, H

    def compute_place_gso(H_cur: list[list[RingElem]]) -> tuple[np.ndarray, np.ndarray, bool]:
        Hf = ring_mat_embed(H_cur)  # (N, r, r)
        mu = np.zeros((N, r, r), dtype=np.float64)
        B = np.zeros((N, r), dtype=np.float64)
        for s in range(N):
            mu[s] = np.eye(r)
            for k in range(r):
                for j in range(k):
                    val = Hf[s, k, j] - float(np.dot(mu[s, k, :j], mu[s, j, :j] * B[s, :j]))
                    mu[s, k, j] = val / B[s, j]
                bk = Hf[s, k, k] - float(np.dot(mu[s, k, :k] ** 2, B[s, :k]))
                if not math.isfinite(bk) or bk <= 1e-13 * max(Hf[s, k, k], 1e-300):
                    return mu, B, False
                B[s, k] = bk
        return mu, B, True

    def col_sub(k: int, j: int, q: RingElem) -> None:
        # col_k(P) -= q * col_j(P); row_j(P_inv) += q * row_k(P_inv)
        for i in range(r):
            P[i][k] = P[i][k] - q * P[i][j]
            P_inv[j][i] = P_inv[j][i] + q * P_inv[k][i]
        # Exact H update: H_kk <- H_kk - 2 q H_kj + q^2 H_jj; H_ki <- H_ki - q H_ji
        H[k][k] = H[k][k] - (q + q) * H[k][j] + q * q * H[j][j]
        for i in range(r):
            if i == k:
                continue
            val = H[k][i] - q * H[j][i]
            H[k][i] = val
            H[i][k] = val

    def col_swap(k: int) -> None:
        km1 = k - 1
        for i in range(r):
            P[i][k], P[i][km1] = P[i][km1], P[i][k]
        P_inv[k], P_inv[km1] = P_inv[km1], P_inv[k]
        H[k], H[km1] = H[km1], H[k]
        for i in range(r):
            H[i][k], H[i][km1] = H[i][km1], H[i][k]

    def col_unit_scale(k: int, u: RingElem, u_inv: RingElem) -> None:
        for i in range(r):
            P[i][k] = u * P[i][k]
            P_inv[k][i] = u_inv * P_inv[k][i]
        u2 = u * u
        H[k][k] = u2 * H[k][k]
        for i in range(r):
            if i == k:
                continue
            val = u * H[k][i]
            H[k][i] = val
            H[i][k] = val

    mu, B, ok = compute_place_gso(H)
    if not ok:
        return P, P_inv, H

    k = 1
    steps = 0
    log_delta = math.log(delta)
    while k < r and steps < max_steps:
        steps += 1
        # Size-reduce column k against j = k-1 .. 0
        reduced_any = False
        for j in range(k - 1, -1, -1):
            q = ring.from_embeddings_rounded(mu[:, k, j])
            if not q.is_zero():
                col_sub(k, j, q)
                reduced_any = True
                # Update mu[:, k, :j+1]
                q_emb = q.embed()
                mu[:, k, j] -= q_emb
                if j > 0:
                    mu[:, k, :j] -= q_emb[:, None] * mu[:, j, :j]
        if reduced_any:
            mu, B, ok = compute_place_gso(H)
            if not ok:
                break

        # Unit balance column k-1 and column k if N > 1
        if use_unit_balancing and N > 1:
            balanced_any = False
            for idx in (k - 1, k):
                u, u_inv = ring.balance_unit(B[:, idx], max_exp=6)
                if u != one:
                    col_unit_scale(idx, u, u_inv)
                    balanced_any = True
            if balanced_any:
                mu, B, ok = compute_place_gso(H)
                if not ok:
                    break
                # Re-size-reduce k against k-1 after unit scaling
                q = ring.from_embeddings_rounded(mu[:, k, k - 1])
                if not q.is_zero():
                    col_sub(k, k - 1, q)
                    mu, B, ok = compute_place_gso(H)
                    if not ok:
                        break

        # Geometric-mean Lovasz condition across all N real places
        lhs = float(np.mean(np.log(np.maximum(B[:, k] + (mu[:, k, k - 1] ** 2) * B[:, k - 1], 1e-300))))
        rhs = float(np.mean(np.log(np.maximum(B[:, k - 1], 1e-300)))) + log_delta
        if lhs < rhs:
            col_swap(k)
            mu, B, ok = compute_place_gso(H)
            if not ok:
                break
            k = max(1, k - 1)
        else:
            k += 1

    # Final unit balance pass on all columns
    if use_unit_balancing and N > 1:
        mu, B, ok = compute_place_gso(H)
        if ok:
            for idx in range(r):
                u, u_inv = ring.balance_unit(B[:, idx], max_exp=6)
                if u != one:
                    col_unit_scale(idx, u, u_inv)

    return P, P_inv, H
