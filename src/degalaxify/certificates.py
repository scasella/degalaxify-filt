"""Exact verification (Verify_Polygon, Verify_Filtration), Engine B1 (low-m SDP + rounding
polygon certifier), and Engine B2 (Plucker-penalized destabilizer discovery).

Exactness Rule: Floating-point arithmetic and CVXPY (CLARABEL / SCS) are used ONLY to
propose candidate forms and metrics. Every certificate acceptance, positive-definiteness
check, Loewner inequality, HNF saturation, and normalized Arakelov degree comparison is
verified in 100% exact rational arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import time
from typing import Sequence
import warnings

import cvxpy as cp
import numpy as np

from .lattice import (
    FreeONLattice,
    SaturatedSubmodule,
    _try_exact_gershgorin_pd_cert,
    compare_slopes_exact,
    exp_rational_lower_bound,
    is_int_symmetric_pd,
    is_totally_pd,
    loewner_le,
    log_fraction,
    m_tr_matrix,
)
from .lll_bkz import bkz_reduce_gram, lll_reduce_gram, on_lll_reduce
from .ring import (
    RealCyclotomicRing,
    RingElem,
    ring_mat_add,
    ring_mat_embed,
    ring_mat_is_integral,
    ring_mat_is_symmetric,
    ring_mat_mul,
    ring_mat_scale,
    ring_mat_transpose,
)
from .weyl import WeylModule


# ---------------------------------------------------------------------------
# CVXPY Solver Helper (CLARABEL primary, SCS fallback)
# ---------------------------------------------------------------------------

def solve_cvxpy_sdp(prob: cp.Problem, verbose: bool = False) -> str:
    """Solve a CVXPY SDP using CLARABEL as primary solver with SCS fallback."""
    for solver, kwargs in (
        (cp.CLARABEL, {"tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8, "tol_feas": 1e-8, "max_iter": 200}),
        (cp.SCS, {"eps": 1e-6, "max_iters": 4000}),
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver=solver, verbose=verbose, **kwargs)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return prob.status
        except Exception:
            continue
    return prob.status or "failed"


# ---------------------------------------------------------------------------
# Exact Upper Concave Polygon Construction & Certificate Verification
# ---------------------------------------------------------------------------

def compute_concave_polygon(
    submodules: Sequence[SaturatedSubmodule],
    delta: int,
) -> list[tuple[int, Fraction]]:
    """Compute exact upper concave hull vertices [(g_0, r_0), ..., (g_t, r_t)] in exact rationals.

    Recall deg(W) = -ln(r_W) / (2 N), so larger degree corresponds to smaller r_W.
    """
    best_r: dict[int, Fraction] = {}
    for W in submodules:
        g = W.rank
        if g not in best_r or W.r_value < best_r[g]:
            best_r[g] = W.r_value
    if 0 not in best_r or delta not in best_r:
        raise ValueError("Submodule set W must contain 0 (rank 0) and U (rank delta)")

    pts = sorted(best_r.items(), key=lambda x: x[0])
    hull: list[tuple[int, Fraction]] = []
    for g_c, r_c in pts:
        while len(hull) >= 2:
            g_a, r_a = hull[-2]
            g_b, r_b = hull[-1]
            # Pop b if slope(a -> b) <= slope(b -> c)
            # slope(a -> b) = -ln(r_b / r_a) / (2 N (g_b - g_a))
            # slope(a -> b) <= slope(b -> c) iff (r_a / r_b)^(g_c - g_b) <= (r_b / r_c)^(g_b - g_a)
            lhs = (r_a / r_b) ** (g_c - g_b)
            rhs = (r_b / r_c) ** (g_b - g_a)
            if lhs <= rhs:
                hull.pop()
            else:
                break
        hull.append((g_c, r_c))
    return hull


def polygon_segment_at(
    hull: Sequence[tuple[int, Fraction]],
    g: int,
) -> tuple[int, Fraction, int, Fraction]:
    """Return enclosing hull segment (g1, r1, g2, r2) with g1 <= g <= g2."""
    for idx in range(len(hull)):
        gi, ri = hull[idx]
        if gi == g:
            return gi, ri, gi, ri
        if idx + 1 < len(hull):
            gj, rj = hull[idx + 1]
            if gi < g < gj:
                return gi, ri, gj, rj
    raise ValueError(f"Rank g={g} outside polygon domain [0, {hull[-1][0]}]")


def polygon_value_float(hull: Sequence[tuple[int, Fraction]], g: int, N: int) -> float:
    g1, r1, g2, r2 = polygon_segment_at(hull, g)
    deg1 = -math.log(float(r1)) / (2.0 * N)
    if g1 == g2:
        return deg1
    deg2 = -math.log(float(r2)) / (2.0 * N)
    t = float(g - g1) / float(g2 - g1)
    return (1.0 - t) * deg1 + t * deg2


@dataclass
class PolygonVerifyResult:
    valid: bool
    eta_cert_by_g: dict[int, float]
    max_eta_cert: float
    message: str


def verify_polygon(
    lattice: FreeONLattice,
    submodules: Sequence[SaturatedSubmodule],
    m: int,
    forms_by_g: dict[int, list[list[RingElem]]],
    c_by_g: dict[int, Fraction],
    eta: Fraction,
) -> PolygonVerifyResult:
    """100% exact rational Verify_Polygon verifier. Sound for EVERY integer m >= 1.

    Checks for every 0 < g < delta:
      1. phi_g is symmetric and O_N-valued on L_{m,g}(U).
      2. M_tr(phi_g) > 0 over Q (strictly totally positive definite).
      3. M_tr(c_g * T - phi_g) >= 0 over Q (phi_g <= c_g * T at all places).
      4. c_g <= exp(2 m (p_W(g) + eta)) verified via exact rational inequality using
         truncated Taylor lower bound S_K <= exp.
    """
    if m < 1:
        return PolygonVerifyResult(False, {}, float("inf"), f"m must be >= 1, got {m}")
    if eta < 0:
        return PolygonVerifyResult(False, {}, float("inf"), f"eta must be >= 0, got {eta}")

    delta = lattice.rank
    N = lattice.ring.N

    # Verify every W in submodules has matching exact r_W in lattice
    has_zero = False
    has_full = False
    for W in submodules:
        if W.rank == 0:
            if W.r_value != Fraction(1):
                return PolygonVerifyResult(False, {}, float("inf"), "Invalid zero submodule r_value")
            has_zero = True
        elif W.rank == delta:
            if W.r_value != lattice.r_value():
                return PolygonVerifyResult(False, {}, float("inf"), "Full submodule r_value mismatch")
            has_full = True
        else:
            # Re-verify saturation, O_N-closure, and exact r_W
            rechecked = lattice.submodule_from_z_basis(W.z_basis_list(), verify=True)
            if rechecked.r_value != W.r_value:
                return PolygonVerifyResult(False, {}, float("inf"), f"Submodule rank {W.rank} r_value mismatch")
    if not (has_zero and has_full):
        return PolygonVerifyResult(False, {}, float("inf"), "Submodule list must include 0 and U")

    hull = compute_concave_polygon(submodules, delta)
    eta_cert_by_g: dict[int, float] = {}

    for g in range(1, delta):
        if g not in forms_by_g or g not in c_by_g:
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"Missing certificate for g={g}")
        phi_g = forms_by_g[g]
        c_g = Fraction(c_by_g[g])
        if c_g <= 0:
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"Non-positive c_g at g={g}")

        wm = WeylModule(lattice, g, m)
        R = wm.rank
        if len(phi_g) != R or not ring_mat_is_symmetric(phi_g):
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"phi_{g} wrong shape or non-symmetric")
        if not ring_mat_is_integral(phi_g):
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"phi_{g} is not O_N-valued")
        if not is_totally_pd(phi_g):
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"phi_{g} failed exact M_tr > 0 check")
        cT = ring_mat_scale(c_g, wm.metric)
        if not loewner_le(phi_g, cT):
            return PolygonVerifyResult(False, eta_cert_by_g, float("inf"), f"phi_{g} failed exact phi_g <= c_g T")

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
        eta_cert = math.log(float(c_g)) / (2.0 * m) - p_val
        eta_cert_by_g[g] = eta_cert

        if lhs > rhs:
            return PolygonVerifyResult(
                False,
                eta_cert_by_g,
                max(eta_cert_by_g.values()),
                f"Exact bound c_{g} failed polygon threshold eta={float(eta):.6f} (certified eta={eta_cert:.6f})",
            )

    max_eta = max(eta_cert_by_g.values()) if eta_cert_by_g else 0.0
    return PolygonVerifyResult(True, eta_cert_by_g, max_eta, "Verified in 100% exact rational arithmetic")


@dataclass
class FiltrationVerifyResult:
    valid: bool
    strictly_stable: bool
    num_subspaces: int
    max_eta_S: float
    threshold_ln2_2N: float
    clears_ln2_2N: bool
    per_subspace_eta: list[tuple[int, float]]
    message: str


def verify_filtration_semistable(
    lattice: FreeONLattice,
    m: int,
    forms_by_S: dict[tuple[tuple[int, ...], ...], list[list[RingElem]]],
    c_by_S: dict[tuple[tuple[int, ...], ...], Fraction],
    strict: bool = False,
) -> FiltrationVerifyResult:
    """100% exact rational Verify_Filtration semistability verifier across all p-modifications U_S.

    For every proper nonzero subspace S < U / pU ~= F_2^delta (dim S = g in {1..delta-1}):
      - Verifies phi_S is O_N-valued, symmetric, M_tr(phi_S) > 0, and M_tr(c_S T_S - phi_S) >= 0
        on L_{m, g}(U_S).
      - Verifies exact rational inequality c_S^(delta * N) * r_U^(m * g) <= 1 (or < 1 if strict),
        which mathematically proves deg(W) <= g * mu(U) for ALL saturated rank-g submodules W <= U.
    """
    delta = lattice.rank
    N = lattice.ring.N
    r_U = lattice.r_value()
    mu_U = lattice.slope()
    thresh = math.log(2.0) / (2.0 * N)

    mods = lattice.p_modifications()
    per_subspace_eta: list[tuple[int, float]] = []
    all_strict = True

    for g, S_rref, _B_S, U_S in mods:
        if S_rref not in forms_by_S or S_rref not in c_by_S:
            return FiltrationVerifyResult(
                False, False, len(mods), float("inf"), thresh, False, per_subspace_eta,
                f"Missing certificate for subspace S of dim {g}",
            )
        phi_S = forms_by_S[S_rref]
        c_S = Fraction(c_by_S[S_rref])
        if c_S <= 0:
            return FiltrationVerifyResult(
                False, False, len(mods), float("inf"), thresh, False, per_subspace_eta,
                f"Non-positive c_S for subspace of dim {g}",
            )
        wm_S = WeylModule(U_S, g, m)
        if len(phi_S) != wm_S.rank or not ring_mat_is_symmetric(phi_S) or not ring_mat_is_integral(phi_S):
            return FiltrationVerifyResult(
                False, False, len(mods), float("inf"), thresh, False, per_subspace_eta,
                f"phi_S invalid/non-integral for subspace of dim {g}",
            )
        if not is_totally_pd(phi_S):
            return FiltrationVerifyResult(
                False, False, len(mods), float("inf"), thresh, False, per_subspace_eta,
                f"phi_S failed exact PD check for subspace of dim {g}",
            )
        if not loewner_le(phi_S, ring_mat_scale(c_S, wm_S.metric)):
            return FiltrationVerifyResult(
                False, False, len(mods), float("inf"), thresh, False, per_subspace_eta,
                f"phi_S failed exact Loewner bound for subspace of dim {g}",
            )

        # Exact rational check: c_S^(delta * N) * r_U^(m * g) <= 1  (<=> ln(c_S)/(2m) <= g * mu(U))
        lhs = (c_S ** (delta * N)) * (r_U ** (m * g))
        eta_S = math.log(float(c_S)) / (2.0 * m) - g * U_S.slope()
        per_subspace_eta.append((g, eta_S))

        if lhs > 1 or (strict and lhs >= 1):
            return FiltrationVerifyResult(
                False, False, len(mods), max(e for _, e in per_subspace_eta), thresh, False,
                per_subspace_eta,
                f"Subspace dim {g} failed exact semistability bound (deg_bound={math.log(float(c_S))/(2*m):.5f} > g*mu_U={g*mu_U:.5f})",
            )
        if lhs >= 1:
            all_strict = False

    max_eta_S = max(e for _, e in per_subspace_eta) if per_subspace_eta else 0.0
    clears = max_eta_S < thresh
    return FiltrationVerifyResult(
        True,
        all_strict,
        len(mods),
        max_eta_S,
        thresh,
        clears,
        per_subspace_eta,
        f"Exact semistability certified across all {len(mods)} p-modifications",
    )


# ---------------------------------------------------------------------------
# Exact Upper Bound Certifier Helper
# ---------------------------------------------------------------------------

def _max_gen_eig_float(phi_emb: np.ndarray, T_emb: np.ndarray) -> tuple[float, float]:
    """Return (min_eig_phi, max_gen_eig(phi, T)) across all N real places in float64."""
    N = phi_emb.shape[0]
    min_phi = float("inf")
    max_ratio = 0.0
    for r in range(N):
        P_r = 0.5 * (phi_emb[r] + phi_emb[r].T)
        T_r = 0.5 * (T_emb[r] + T_emb[r].T)
        eigs_p = np.linalg.eigvalsh(P_r)
        if eigs_p[0] < min_phi:
            min_phi = float(eigs_p[0])
        if min_phi <= 0.0:
            return min_phi, float("inf")
        # Generalized eigenvalues via Cholesky of T_r
        try:
            L = np.linalg.cholesky(T_r)
            L_inv = np.linalg.inv(L)
            M = L_inv @ P_r @ L_inv.T
            M = 0.5 * (M + M.T)
            lam = float(np.linalg.eigvalsh(M)[-1])
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(T_r)
            inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-300))) @ vecs.T
            M = inv_sqrt @ P_r @ inv_sqrt
            lam = float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
        if lam > max_ratio:
            max_ratio = lam
    return min_phi, max_ratio


def certify_upper_bound_c(
    phi_g: list[list[RingElem]],
    T: list[list[RingElem]],
    dyadic_bits: int = 16,
) -> Fraction | None:
    """Verify phi_g > 0 exactly and return tightest exact dyadic rational c_g with phi_g <= c_g T."""
    if not ring_mat_is_integral(phi_g) or not ring_mat_is_symmetric(phi_g):
        return None
    phi_emb = ring_mat_embed(phi_g)
    T_emb = ring_mat_embed(T)
    min_phi, lam_max = _max_gen_eig_float(phi_emb, T_emb)
    if min_phi <= 0.0 or not math.isfinite(lam_max) or lam_max <= 0.0:
        return None
    if not is_totally_pd(phi_g):
        return None

    # Build a tight dyadic rational slightly above lam_max
    # Choose shift so numerator has ~16 significant bits regardless of scale of lam_max
    exp2 = math.floor(math.log2(lam_max))
    shift = max(0, dyadic_bits - exp2)
    denom = 1 << shift
    margins = (1.0 + 1e-5, 1.0 + 1e-3, 1.0 + 1e-2, 1.05, 1.25, 2.0)

    # For large matrices (RN >= 40), test fast 100% exact integer Gershgorin certificate across
    # tight margins BEFORE resorting to slow high-bit Bareiss fallback on borderline margins!
    RN = len(phi_g) * phi_g[0][0].ring.N
    if RN >= 40:
        for margin in margins[:4]:
            num = math.ceil(lam_max * margin * denom)
            c_cand = Fraction(max(1, num), denom)
            diff_mat = ring_mat_scale(c_cand, T)
            # diff = c_cand * T - phi_g
            diff_mat = [
                [diff_mat[i][j] - phi_g[i][j] for j in range(len(phi_g))]
                for i in range(len(phi_g))
            ]
            B_diff, _ = m_tr_matrix(diff_mat)
            if _try_exact_gershgorin_pd_cert(B_diff):
                return c_cand

    for margin in margins:
        num = math.ceil(lam_max * margin * denom)
        c_cand = Fraction(max(1, num), denom)
        if loewner_le(phi_g, ring_mat_scale(c_cand, T)):
            return c_cand
    return None


# ---------------------------------------------------------------------------
# Engine B1: Low-m SDP + Dual-SOS + Lattice Rounding Polygon Certifier
# ---------------------------------------------------------------------------

@dataclass
class WeylFormResult:
    phi_g: list[list[RingElem]] | None
    c_g_exact: Fraction | None
    c_cont_lower: float
    eta_cert: float
    rounding_gap: float
    method_used: str
    runtime_ms: float


def _round_matrix_to_on(ring: RealCyclotomicRing, mats_emb: np.ndarray) -> list[list[RingElem]]:
    """Convert shape (N, R, R) real-place symmetric matrices into nearest symmetric Sym_R(O_N)."""
    R = mats_emb.shape[1]
    out = [[ring.zero() for _ in range(R)] for _ in range(R)]
    for i in range(R):
        for j in range(i, R):
            vals = 0.5 * (mats_emb[:, i, j] + mats_emb[:, j, i])
            elem = ring.from_embeddings_rounded(vals)
            out[i][j] = elem
            out[j][i] = elem
    return out


def _divide_content_on(phi: list[list[RingElem]]) -> list[list[RingElem]]:
    """Divide an integral O_N symmetric matrix by the GCD of all its integer Chebyshev coeffs."""
    g = 0
    for row in phi:
        for e in row:
            for v in e.nums:
                if v:
                    g = math.gcd(g, abs(v))
                    if g == 1:
                        return phi
    if g <= 1:
        return phi
    ring = phi[0][0].ring
    return [
        [RingElem(ring, tuple(v // g for v in e.nums), 1, _normalized=True) for e in row]
        for row in phi
    ]


def _make_pd_by_identity_shift(
    ring: RealCyclotomicRing,
    phi: list[list[RingElem]],
    phi_emb: np.ndarray,
) -> tuple[list[list[RingElem]], np.ndarray]:
    """If phi is not PD at all places, add minimal positive integer multiple k * I_R."""
    min_eig = min(float(np.linalg.eigvalsh(0.5 * (phi_emb[r] + phi_emb[r].T))[0]) for r in range(ring.N))
    if min_eig > 1e-7:
        return phi, phi_emb
    shift = int(math.floor(-min_eig)) + 1
    R = len(phi)
    out = [row[:] for row in phi]
    s_elem = ring.from_int(shift)
    for i in range(R):
        out[i][i] = out[i][i] + s_elem
    out_emb = phi_emb.copy()
    for r in range(ring.N):
        out_emb[r] += shift * np.eye(R)
    return out, out_emb


def _collect_short_dual_vectors(
    ring: RealCyclotomicRing,
    T_red_emb: np.ndarray,
    max_vecs: int = 120,
) -> list[tuple[list[RingElem], np.ndarray]]:
    """Run LLL on the RN-dim dual lattice (O_N^R, M_tr(T_red^{-1})) to gather short vectors x in O_N^R."""
    N, R, _ = T_red_emb.shape
    # Build float64 M_tr(T_red^{-1}) via real places:
    # M_tr(F)_{(a,j),(b,l)} = (1/N) sum_r W_{r,j} W_{r,l} F_{v_r, a, b}
    W = ring.embed_matrix()  # (N, N)
    T_inv_emb = np.empty_like(T_red_emb)
    for r in range(N):
        Tr = 0.5 * (T_red_emb[r] + T_red_emb[r].T)
        T_inv_emb[r] = np.linalg.inv(Tr)

    RN = R * N
    G_dual_f = np.zeros((RN, RN), dtype=np.float64)
    for a in range(R):
        for b in range(a, R):
            # block[j, l] = (1/N) sum_r W[r, j] W[r, l] T_inv_emb[r, a, b]
            weights = T_inv_emb[:, a, b] / float(N)
            block = (W.T * weights[None, :]) @ W
            G_dual_f[a * N : (a + 1) * N, b * N : (b + 1) * N] = block
            if a != b:
                G_dual_f[b * N : (b + 1) * N, a * N : (a + 1) * N] = block.T
    G_dual_f = 0.5 * (G_dual_f + G_dual_f.T)

    # Quantize G_dual_f to exact PD integer matrix for exact-backed LLL
    max_diag = float(np.max(np.diag(G_dual_f)))
    scale = (1 << 24) / max(max_diag, 1e-30)
    G_dual_int = [[int(round(float(G_dual_f[i, j]) * scale)) for j in range(RN)] for i in range(RN)]
    # Symmetrize and add tiny diagonal jitter to guarantee strict PD after quantization
    for i in range(RN):
        G_dual_int[i][i] += 2
        for j in range(i + 1, RN):
            v = G_dual_int[i][j]
            G_dual_int[j][i] = v

    U_dual, G_red_int = lll_reduce_gram(G_dual_int, 1, delta=0.99)

    # Gather unique candidate integer vectors in Z^{RN} ordered by dual norm
    seen: set[tuple[int, ...]] = set()
    scored_z: list[tuple[float, list[int]]] = []

    def add_cand(z_vec: list[int]) -> None:
        # Canonical sign: first nonzero positive
        first_nz = 0
        for x in z_vec:
            if x != 0:
                first_nz = x
                break
        if first_nz == 0:
            return
        if first_nz < 0:
            z_vec = [-x for x in z_vec]
        key = tuple(z_vec)
        if key in seen:
            return
        seen.add(key)
        zv = np.array(z_vec, dtype=np.float64)
        norm2 = float(zv @ G_dual_f @ zv)
        scored_z.append((norm2, z_vec))

    # Add LLL basis vectors
    cols = [[U_dual[r][c] for r in range(RN)] for c in range(RN)]
    for col in cols:
        add_cand(col)

    # Add pairwise sums/differences of the shortest min(20, RN) basis vectors
    top_k = min(20, RN)
    for i in range(top_k):
        for j in range(i + 1, top_k):
            add_cand([cols[i][r] + cols[j][r] for r in range(RN)])
            add_cand([cols[i][r] - cols[j][r] for r in range(RN)])

    # Add standard unit vectors e_a (a = 0..R-1) as guaranteed full-rank fallback
    for a in range(R):
        e = [0] * RN
        e[a * N] = 1
        add_cand(e)

    scored_z.sort(key=lambda item: item[0])
    chosen = scored_z[:max_vecs]

    result: list[tuple[list[RingElem], np.ndarray]] = []
    for _, zv in chosen:
        on_vec = [
            RingElem(ring, tuple(zv[a * N + j] for j in range(N)), 1)
            for a in range(R)
        ]
        # Compute embedding of x_i at all N real places -> shape (N, R)
        x_emb = np.column_stack([e.embed() for e in on_vec])
        result.append((on_vec, x_emb))
    return result


def synthesize_form_for_weyl(
    wm: WeylModule,
    p_target_deg: float | None = None,
    use_sdp: bool = True,
    use_sos: bool = True,
) -> WeylFormResult:
    """Engine B1: Synthesize tightest verified O_N-valued PD form phi_g on L_{m,g}(U).

    Combines:
      1. O_N-LLL preconditioning P in GL_R(O_N) so T_red = P^T T P is well-conditioned.
      2. Multi-place SDP + scaled Chebyshev rounding (CLARABEL / SCS).
      3. Dual-lattice short-vector Sum-of-Squares SDP + integer weight rounding.
      4. Greedy integer local refinement.
      5. 100% exact rational verification of PD and Loewner upper bound c_g.
    """
    t0 = time.perf_counter()
    ring = wm.ring
    N = ring.N
    R = wm.rank
    T = wm.metric
    RN = R * N

    # Step 0: Functorial preconditioning on U over GL_delta(O_N) FIRST (avoids m-th power
    # conditioning blowup!), followed by O_N-LLL on L_{m,g}(U_red) over GL_R(O_N).
    P_U, P_U_inv, h_U_red = on_lll_reduce(ring, wm.lattice.metric, delta=0.98, max_steps=60)
    rho_U_inv = wm.induced_gl_action(P_U_inv)
    wm_u_red = WeylModule(FreeONLattice(ring, h_U_red, verify=False), g=wm.g, m=wm.m)
    P_L, P_L_inv, T_red = on_lll_reduce(ring, wm_u_red.metric, delta=0.95, max_steps=60)
    # Combined inverse transform from original L_{m,g}(U) to reduced basis: P_inv = P_L_inv * rho(P_U_inv)
    P_inv = ring_mat_mul(P_L_inv, rho_U_inv)
    T_red_emb = ring_mat_embed(T_red)

    # Exact determinant lower bound on log(c_g): log_s0 = -ln(Nm(det T_red)) / (RN)
    # Computed via slogdet when well-conditioned, falling back to exact 2*m*g*mu(U) if slogdet loses sign
    log_det_sum = 0.0
    slog_ok = True
    for r in range(N):
        sign, logdet = np.linalg.slogdet(0.5 * (T_red_emb[r] + T_red_emb[r].T))
        if sign > 0 and math.isfinite(float(logdet)):
            log_det_sum += float(logdet)
        else:
            slog_ok = False
            break
    if slog_ok:
        log_s0 = -log_det_sum / float(RN)
    else:
        log_s0 = 2.0 * float(wm.m * wm.g) * wm.lattice.slope()
    s0 = math.exp(max(-500.0, min(500.0, log_s0)))
    c_cont_lower = s0
    if p_target_deg is None:
        p_target_deg = wm.g * wm.lattice.slope()

    best_phi_red: list[list[RingElem]] | None = None
    best_phi_emb: np.ndarray | None = None
    best_lam = float("inf")
    best_method = "none"

    def consider(phi_cand: list[list[RingElem]], method: str) -> None:
        nonlocal best_phi_red, best_phi_emb, best_lam, best_method
        phi_cand = _divide_content_on(phi_cand)
        emb = ring_mat_embed(phi_cand)
        min_e, lam = _max_gen_eig_float(emb, T_red_emb)
        if min_e <= 1e-9:
            phi_cand, emb = _make_pd_by_identity_shift(ring, phi_cand, emb)
            phi_cand = _divide_content_on(phi_cand)
            emb = ring_mat_embed(phi_cand)
            min_e, lam = _max_gen_eig_float(emb, T_red_emb)
        if min_e > 1e-9 and lam < best_lam:
            best_lam = lam
            best_phi_red = phi_cand
            best_phi_emb = emb
            best_method = method

    # Strategy A1: Direct Chebyshev rounding of s * T_red over a geometric scale ladder
    for mult in (0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0, 16.0, 32.0, 64.0):
        cand = _round_matrix_to_on(ring, (s0 * mult) * T_red_emb)
        consider(cand, "scaled_round")

    # Strategy A2: Multi-place robust-margin SDP in Sym_R(E_N) (when RN <= 320)
    if use_sdp and RN <= 320 and R <= 25:
        W = ring.embed_matrix()
        sym_pairs = [(i, j) for i in range(R) for j in range(i, R)]
        n_sym = len(sym_pairs)
        # Scale T_red by s0 so target c_g is O(1)
        T_scaled = s0 * T_red_emb

        for tau in (0.35, 1.0, max(2.0, math.sqrt(RN) * 0.5)):
            try:
                coeffs_var = cp.Variable((n_sym, N))
                t_var = cp.Variable(nonneg=True)
                constraints = []
                # Pre-assemble symmetric matrix expressions at each real place r
                for r in range(N):
                    wr = W[r, :]  # length N
                    vals_r = coeffs_var @ wr  # length n_sym
                    # Build symmetric R x R CVXPY matrix from vals_r
                    rows_expr = []
                    idx_map = {}
                    for k_idx, (ii, jj) in enumerate(sym_pairs):
                        idx_map[(ii, jj)] = k_idx
                        idx_map[(jj, ii)] = k_idx
                    for ii in range(R):
                        rows_expr.append(cp.hstack([vals_r[idx_map[(ii, jj)]] for jj in range(R)]))
                    Phi_r = cp.vstack(rows_expr)
                    constraints.append(Phi_r >> tau * np.eye(R))
                    constraints.append(t_var * T_scaled[r] - Phi_r >> 0)

                prob = cp.Problem(cp.Minimize(t_var), constraints)
                status = solve_cvxpy_sdp(prob)
                if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and coeffs_var.value is not None:
                    C_val = coeffs_var.value
                    # Round Chebyshev coordinates directly to O_N
                    phi_sdp = [[ring.zero() for _ in range(R)] for _ in range(R)]
                    for k_idx, (ii, jj) in enumerate(sym_pairs):
                        elem = RingElem(ring, tuple(int(round(float(C_val[k_idx, l]))) for l in range(N)), 1)
                        phi_sdp[ii][jj] = elem
                        phi_sdp[jj][ii] = elem
                    consider(phi_sdp, f"sdp_round_tau={tau:.2g}")
            except Exception:
                pass

    # Strategy B: Dual-lattice short-vector Sum-of-Squares SDP + integer rounding
    dual_pool: list[tuple[list[RingElem], np.ndarray]] = []
    if use_sos and RN <= 320:
        try:
            max_v = min(max(3 * RN, 24), 100)
            dual_pool = _collect_short_dual_vectors(ring, T_red_emb, max_vecs=max_v)
            K = len(dual_pool)
            # Build rank-1 outer products A_emb[k, r] = x_k(v_r) x_k(v_r)^T
            A_emb = np.empty((K, N, R, R), dtype=np.float64)
            for k_idx, (_, x_emb) in enumerate(dual_pool):
                for r in range(N):
                    xv = x_emb[r]
                    A_emb[k_idx, r] = np.outer(xv, xv)

            # Solve SOS weight SDP: min t s.t. sum w_k A_{k,r} >= T_scaled[r], <= t * T_scaled[r]
            T_scaled = s0 * T_red_emb
            w_var = cp.Variable(K, nonneg=True)
            t_var = cp.Variable(nonneg=True)
            constraints = []
            # Vectorize linear combination sum_k w_k A_{k, r}
            for r in range(N):
                # Reshape A_emb[:, r, :, :] to (R*R, K) for fast CVXPY expression
                Ar_mat = A_emb[:, r, :, :].reshape(K, R * R).T
                Phi_r = cp.reshape(Ar_mat @ w_var, (R, R), order="C")
                constraints.append(Phi_r >> T_scaled[r])
                constraints.append(t_var * T_scaled[r] - Phi_r >> 0)

            prob = cp.Problem(cp.Minimize(t_var), constraints)
            status = solve_cvxpy_sdp(prob)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w_var.value is not None:
                w_opt = np.maximum(w_var.value, 0.0)
                if t_var.value is not None and float(t_var.value) > 0:
                    # Continuous SOS ratio relative to s0
                    pass

                def build_sos_from_int_weights(w_int: np.ndarray) -> list[list[RingElem]] | None:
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

                # Try multiple rounding scales on w_opt (including exact ceiling which preserves PD!)
                w_max = float(np.max(w_opt))
                if w_max > 1e-12:
                    scales = [
                        1.0 / w_max,
                        1.5 / w_max,
                        2.0 / w_max,
                        3.0 / w_max,
                        5.0 / w_max,
                        10.0 / w_max,
                        1.0,
                        2.0,
                    ]
                    for sc in scales:
                        w_sc = w_opt * sc
                        for mode in ("round", "ceil"):
                            if mode == "round":
                                w_int = np.rint(w_sc).astype(int)
                            else:
                                # Ceil only active weights (> 1e-4 of max) to avoid adding junk
                                w_int = np.where(w_sc > 1e-3, np.ceil(w_sc), 0).astype(int)
                            phi_sos = build_sos_from_int_weights(w_int)
                            if phi_sos is not None:
                                consider(phi_sos, f"dual_sos_{mode}")

            # Also try greedy rank-1 greedy SOS construction directly from shortest dual vectors
            phi_emb_g = np.zeros((N, R, R), dtype=np.float64)
            counts = np.zeros(K, dtype=int)
            # Seed with first R vectors that raise rank
            for k_idx in range(min(K, 3 * R)):
                min_e = min(float(np.linalg.eigvalsh(phi_emb_g[r])[0]) for r in range(N))
                if min_e > 1e-6:
                    break
                # Pick vector with largest overlap with worst minimum eigenvector across places
                worst_r = min(range(N), key=lambda r: float(np.linalg.eigvalsh(phi_emb_g[r])[0]))
                evals, evecs = np.linalg.eigh(phi_emb_g[worst_r])
                u_min = evecs[:, 0]
                best_k = max(
                    range(min(K, 40)),
                    key=lambda idx: float((dual_pool[idx][1][worst_r] @ u_min) ** 2)
                    / (1.0 + float(np.max([
                        dual_pool[idx][1][r] @ np.linalg.solve(T_red_emb[r], dual_pool[idx][1][r])
                        for r in range(N)
                    ]))),
                )
                counts[best_k] += 1
                phi_emb_g += A_emb[best_k]
            if min(float(np.linalg.eigvalsh(phi_emb_g[r])[0]) for r in range(N)) > 1e-6:
                phi_g_sos = [[ring.zero() for _ in range(R)] for _ in range(R)]
                for k_idx in np.nonzero(counts > 0)[0]:
                    wk = int(counts[k_idx])
                    vec = dual_pool[k_idx][0]
                    for ii in range(R):
                        for jj in range(ii, R):
                            term = wk * (vec[ii] * vec[jj])
                            phi_g_sos[ii][jj] = phi_g_sos[ii][jj] + term
                            if ii != jj:
                                phi_g_sos[jj][ii] = phi_g_sos[jj][ii] + term
                consider(phi_g_sos, "dual_sos_greedy")
        except Exception:
            pass

    # Strategy C: Quick greedy local coordinate polish for small RN <= 48
    if best_phi_red is not None and best_phi_emb is not None and RN <= 48:
        W = ring.embed_matrix()
        cur_phi = [row[:] for row in best_phi_red]
        cur_emb = best_phi_emb.copy()
        cur_lam = best_lam
        for _pass in range(2):
            improved = False
            for i in range(R):
                for j in range(i, R):
                    for l in range(N):
                        for step in (-1, 1):
                            # Test perturbation step * theta_l at (i, j) and (j, i)
                            delta_emb = step * W[:, l]
                            cand_emb = cur_emb.copy()
                            cand_emb[:, i, j] += delta_emb
                            if i != j:
                                cand_emb[:, j, i] += delta_emb
                            min_e, lam = _max_gen_eig_float(cand_emb, T_red_emb)
                            if min_e > 1e-7 and lam < cur_lam - 1e-7:
                                cur_lam = lam
                                cur_emb = cand_emb
                                d_elem = step * ring.theta(l)
                                cur_phi[i][j] = cur_phi[i][j] + d_elem
                                if i != j:
                                    cur_phi[j][i] = cur_phi[j][i] + d_elem
                                improved = True
                                break
            if not improved:
                break
        if cur_lam < best_lam:
            best_phi_red = _divide_content_on(cur_phi)
            best_lam = cur_lam
            best_method += "+polish"

    if best_phi_red is None:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return WeylFormResult(None, None, c_cont_lower, float("inf"), float("inf"), "failed", dt_ms)

    # 100% Exact Rational Verification on exact unimodularly equivalent (best_phi_red, T_red)!
    # Because P_inv = P_L_inv * rho(P_U_inv) in GL_R(O_N), phi_orig = P_inv^T best_phi_red P_inv
    # is integral and satisfies phi_orig > 0 and phi_orig <= c T iff best_phi_red satisfies it wrt T_red.
    c_exact = certify_upper_bound_c(best_phi_red, T_red)
    if c_exact is None:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return WeylFormResult(None, None, c_cont_lower, float("inf"), float("inf"), "verify_failed", dt_ms)

    # Transform back to original tableau basis: phi_g = P_inv^T * phi_red * P_inv
    P_inv_T = ring_mat_transpose(P_inv)
    phi_orig = ring_mat_mul(P_inv_T, ring_mat_mul(best_phi_red, P_inv))
    # Preserve exact c_exact (do not divide content after certifying, or re-certify if divided!)
    if not ring_mat_is_integral(phi_orig):
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return WeylFormResult(None, None, c_cont_lower, float("inf"), float("inf"), "non_integral_orig", dt_ms)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    log_c_exact = log_fraction(c_exact)
    eta_cert = log_c_exact / (2.0 * wm.m) - p_target_deg
    rounding_gap = (log_c_exact - log_s0) / (2.0 * wm.m)
    return WeylFormResult(phi_orig, c_exact, c_cont_lower, eta_cert, rounding_gap, best_method, dt_ms)


@dataclass
class PolygonCertBundle:
    m: int
    forms_by_g: dict[int, list[list[RingElem]]]
    c_by_g: dict[int, Fraction]
    eta_cert_by_g: dict[int, float]
    rounding_gap_by_g: dict[int, float]
    max_eta_cert: float
    verified: bool
    runtime_ms: float
    methods_by_g: dict[int, str]


def synthesize_polygon_certificate(
    lattice: FreeONLattice,
    submodules: Sequence[SaturatedSubmodule],
    m: int,
    g_list: Sequence[int] | None = None,
) -> PolygonCertBundle:
    """Run Engine B1 across ranks 0 < g < delta and verify in 100% exact rational arithmetic."""
    t0 = time.perf_counter()
    delta = lattice.rank
    N = lattice.ring.N
    hull = compute_concave_polygon(submodules, delta)
    ranks = list(range(1, delta)) if g_list is None else list(g_list)

    forms_by_g: dict[int, list[list[RingElem]]] = {}
    c_by_g: dict[int, Fraction] = {}
    eta_by_g: dict[int, float] = {}
    gap_by_g: dict[int, float] = {}
    methods_by_g: dict[int, str] = {}

    all_ok = True
    for g in ranks:
        wm = WeylModule(lattice, g, m)
        p_g = polygon_value_float(hull, g, N)
        res = synthesize_form_for_weyl(wm, p_target_deg=p_g)
        if res.phi_g is None or res.c_g_exact is None:
            all_ok = False
            eta_by_g[g] = float("inf")
            gap_by_g[g] = float("inf")
            methods_by_g[g] = res.method_used
        else:
            forms_by_g[g] = res.phi_g
            c_by_g[g] = res.c_g_exact
            eta_by_g[g] = res.eta_cert
            gap_by_g[g] = res.rounding_gap
            methods_by_g[g] = res.method_used

    max_eta = max(eta_by_g.values()) if eta_by_g else 0.0
    verified = False
    if all_ok and g_list is None:
        # Exact rational Verify_Polygon check at certified eta + tiny slack
        eta_check = Fraction(math.ceil(max(max_eta, 0.0) * 1_000_000) + 1, 1_000_000)
        vres = verify_polygon(lattice, submodules, m, forms_by_g, c_by_g, eta_check)
        verified = vres.valid
    elif all_ok:
        verified = True

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return PolygonCertBundle(
        m=m,
        forms_by_g=forms_by_g,
        c_by_g=c_by_g,
        eta_cert_by_g=eta_by_g,
        rounding_gap_by_g=gap_by_g,
        max_eta_cert=max_eta,
        verified=verified,
        runtime_ms=dt_ms,
        methods_by_g=methods_by_g,
    )


# ---------------------------------------------------------------------------
# Engine B2: Plucker-Penalized Destabilizer Discovery on L_{m,g}(U)
# ---------------------------------------------------------------------------

@dataclass
class DestabilizerResult:
    found: bool
    submodule: SaturatedSubmodule | None
    stage_found: str
    non_flag_vectors_seen: int
    shaping_rounds: int
    runtime_ms: float
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def _int_mat_mul_local(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    out = [[0] * n for _ in range(m)]
    for i in range(m):
        ai = A[i]
        oi = out[i]
        for t in range(k):
            ait = ai[t]
            if ait:
                bt = B[t]
                for j in range(n):
                    oi[j] += ait * bt[j]
    return out


def _int_mat_t_mul_local(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    """Compute A^T * B for integer matrices A (k x m) and B (k x n)."""
    k = len(A)
    m = len(A[0])
    n = len(B[0])
    out = [[0] * n for _ in range(m)]
    for t in range(k):
        at = A[t]
        bt = B[t]
        for i in range(m):
            ati = at[i]
            if ati:
                oi = out[i]
                for j in range(n):
                    oi[j] += ati * bt[j]
    return out


def _eval_plucker_on_vec(
    ring: RealCyclotomicRing,
    y: list[RingElem],
    B_list: list[list[list[int]]],
) -> list[RingElem]:
    """Compute exact c_nu = y^T B_nu y in O_N for each B_nu in B_list."""
    R = len(y)
    out: list[RingElem] = []
    for B in B_list:
        acc = ring.zero()
        for i in range(R):
            yi = y[i]
            if yi.is_zero():
                continue
            Bi = B[i]
            bii = Bi[i]
            if bii != 0:
                acc = acc + bii * (yi * yi)
            for j in range(i + 1, R):
                bij = Bi[j]
                if bij != 0 and not y[j].is_zero():
                    acc = acc + (2 * bij) * (yi * y[j])
        out.append(acc)
    return out


def _build_tailored_plucker_quadric(
    wm: WeylModule,
    y_bad: list[RingElem],
) -> list[list[RingElem]] | None:
    """Build exact Plucker-vanishing quadric P = sum_nu (y_bad^T B_nu y_bad) B_nu in Sym_R(O_N).

    Properties:
      - Vanishes identically on EVERY pure flag vector y (y^T P y = 0 in E_N).
      - Strictly totally positive on y_bad at every place where y_bad violates Plucker:
        y_bad^T P y_bad = sum_nu (y_bad^T B_nu y_bad)^2 > 0.
    """
    ring = wm.ring
    R = wm.rank
    B_list = wm.plucker_basis
    if not B_list:
        return None
    coeffs = _eval_plucker_on_vec(ring, y_bad, B_list)
    if all(c.is_zero() for c in coeffs):
        return None
    P = [[ring.zero() for _ in range(R)] for _ in range(R)]
    for c_nu, B in zip(coeffs, B_list):
        if c_nu.is_zero():
            continue
        for i in range(R):
            Bi = B[i]
            for j in range(i, R):
                bij = Bi[j]
                if bij != 0:
                    term = bij * c_nu
                    P[i][j] = P[i][j] + term
                    if i != j:
                        P[j][i] = P[j][i] + term
    return P


def discover_destabilizer_plucker(
    lattice: FreeONLattice,
    g: int,
    m: int,
    max_shaping_rounds: int = 5,
    use_moment_sdp: bool = True,
    use_bkz_in_weyl: bool = False,
    bkz_block_size: int = 8,
    time_budget_s: float = 25.0,
) -> DestabilizerResult:
    """Engine B2: Discover a destabilizing rank-g O_N-submodule W <= U (mu(W) > mu(U)) via L_{m,g}(U).

    Operates strictly inside L_{m,g}(U) (never cheating by running LLL/BKZ on U itself!).
    Combines:
      Stage 1: Exact-backed LLL on (L_{m,g}(U), M_tr(T)) -> scans short vectors for pure flag vectors,
               and obtains a well-conditioned exact Z-basis V_0 of L_{m,g}(U).
      Stage 2 (Method 1 - Primal Plucker Moment SDP + Dual Plucker Metric K):
               In the exact LLL-reduced Z-basis V_0 (avoiding raw q-ary ill-conditioning),
               solves min tr(G_0 M) s.t. M >= 0, tr(M) = 1, tr(Q_nu M) = 0, rounds dominant
               primal eigenvectors, and reduces L_{m,g}(U) in the dual Plucker-penalized metric
               K = G_0 + sum alpha_nu Q_nu > 0 (which leaves ALL pure flag vectors unpenalized!).
      Stage 3 (Method 2 - Iterative Flag-Penalized Metric Shaping):
               For every non-flag short vector y_bad returned by LLL, constructs the exact
               tailored Plucker-vanishing quadric P_bad = sum_nu (y_bad^T B_nu y_bad) B_nu,
               optimizes weights via cutting-plane SDP subject to K >= 0.25 * G_0, verifies exact PD,
               and re-runs exact-backed LLL (and optional small-block BKZ) until a genuine
               destabilizing flag vector y_0 with mu(decode_W(y_0)) > mu(U) emerges.
    """
    t0 = time.perf_counter()
    ring = lattice.ring
    N = ring.N
    r_U = lattice.r_value()
    delta = lattice.rank

    wm = WeylModule(lattice, g, m)
    R = wm.rank
    RN = wm.z_rank
    B_list = wm.plucker_basis
    s_dim = len(B_list)

    G_T_int, G_T_den = m_tr_matrix(wm.metric)

    non_flag_count = 0
    bad_z_vecs: list[list[int]] = []
    bad_seen: set[tuple[int, ...]] = set()
    best_W: SaturatedSubmodule | None = None

    def check_z_candidates(
        z_cols: list[list[int]],
        stage_name: str,
        collect_bad: bool = True,
        max_bad_collect: int = 8,
    ) -> SaturatedSubmodule | None:
        nonlocal non_flag_count, best_W
        # Score candidates by exact T-norm and test shortest first
        cand_list: list[list[int]] = []
        local_seen: set[tuple[int, ...]] = set()

        def push(v: list[int]) -> None:
            for x in v:
                if x != 0:
                    if x < 0:
                        v = [-y for y in v]
                    key = tuple(v)
                    if key not in local_seen:
                        local_seen.add(key)
                        cand_list.append(v)
                    return

        for col in z_cols:
            push(col)
        # Also test pairwise sums/diffs of top 10 shortest columns
        top_p = min(10, len(z_cols))
        for i in range(top_p):
            for j in range(i + 1, top_p):
                push([z_cols[i][r] + z_cols[j][r] for r in range(RN)])
                push([z_cols[i][r] - z_cols[j][r] for r in range(RN)])

        # Fast check on each candidate
        bad_added = 0
        for zv in cand_list:
            y_on = wm.z_vec_to_on_vec(zv)
            if wm.is_flag_vector(y_on):
                W = wm.decode_W(y_on, check_plucker=False)
                if W is not None and W.rank == g:
                    # Exact rational slope comparison: mu(W) > mu(U)
                    if compare_slopes_exact(W.r_value, W.rank, r_U, delta) > 0:
                        if best_W is None or compare_slopes_exact(W.r_value, W.rank, best_W.r_value, best_W.rank) > 0:
                            best_W = W
                        return W
            else:
                non_flag_count += 1
                if collect_bad and bad_added < max_bad_collect:
                    key = tuple(zv)
                    if key not in bad_seen:
                        bad_seen.add(key)
                        bad_z_vecs.append(zv)
                        bad_added += 1
        return None

    # ---- Stage 1: Exact-backed LLL on (L_{m,g}(U), M_tr(T)) ----
    V0, G0_int = lll_reduce_gram(G_T_int, G_T_den, delta=0.99)
    v0_cols = [[V0[r][c] for r in range(RN)] for c in range(RN)]
    # Sort columns of V0 by exact diagonal norm G0_int[c][c]
    order0 = sorted(range(RN), key=lambda c: G0_int[c][c])
    v0_cols_sorted = [v0_cols[c] for c in order0]

    W_hit = check_z_candidates(v0_cols_sorted[: min(RN, 24)], "weyl_lll", collect_bad=True, max_bad_collect=6)
    if W_hit is not None:
        return DestabilizerResult(
            True, W_hit, "weyl_lll", non_flag_count, 0,
            (time.perf_counter() - t0) * 1000.0,
            {"RN": RN, "plucker_dim": s_dim},
        )

    if s_dim == 0:
        return DestabilizerResult(
            False, None, "no_plucker_space", non_flag_count, 0,
            (time.perf_counter() - t0) * 1000.0,
            {"RN": RN, "plucker_dim": s_dim},
        )
    if (time.perf_counter() - t0) > time_budget_s:
        return DestabilizerResult(
            False, None, "time_budget_after_weyl_lll", non_flag_count, 0,
            (time.perf_counter() - t0) * 1000.0,
            {"RN": RN, "plucker_dim": s_dim},
        )

    # Prepare float64 well-conditioned G0 in the V0 basis (rescaled to trace = RN)
    V0_obj = np.array(V0, dtype=object)
    V0_T_obj = V0_obj.T
    max_diag_0 = max(G0_int[i][i] for i in range(RN))
    bit_shift = max(0, max_diag_0.bit_length() - 400)
    G0_f = np.empty((RN, RN), dtype=np.float64)
    for i in range(RN):
        for j in range(i, RN):
            val = G0_int[i][j]
            fv = float(val >> bit_shift) if val >= 0 else -float((-val) >> bit_shift) if bit_shift > 0 else float(val)
            G0_f[i, j] = fv
            G0_f[j, i] = fv
    g0_scale = float(np.trace(G0_f)) / float(RN)
    G0_norm = G0_f / max(g0_scale, 1e-300)
    G0_norm = 0.5 * (G0_norm + G0_norm.T)

    def _transform_on_quadric_to_v0(Q_on: list[list[RingElem]]) -> tuple[list[list[int]], int, np.ndarray]:
        """Compute exact V0^T M_tr(Q_on) V0 = (Q0_int, Q0_den) and float64 normalized version."""
        Q_int, Q_den = m_tr_matrix(Q_on)
        Q_obj = np.array(Q_int, dtype=object)
        Q0_int = ((V0_T_obj @ Q_obj) @ V0_obj).tolist()
        # Convert to float64 matched to G0_norm scaling:
        # True G0_true = G0_int / G_T_den, Q0_true = Q0_int / Q_den
        # G0_norm = G0_int / (2^bit_shift * g0_scale) => Q0_norm = Q0_int * (G_T_den / Q_den) / (2^bit_shift * g0_scale)
        Q0_f = np.empty((RN, RN), dtype=np.float64)
        max_q_bits = max((abs(Q0_int[i][j]).bit_length() for i in range(RN) for j in range(i, RN)), default=1)
        q_shift = max(0, max_q_bits - 400)
        scale_factor = (float(G_T_den) / float(Q_den)) * (2.0 ** (q_shift - bit_shift)) / max(g0_scale, 1e-300)
        for i in range(RN):
            for j in range(i, RN):
                v = Q0_int[i][j]
                fv = (float(v >> q_shift) if v >= 0 else -float((-v) >> q_shift)) if q_shift > 0 else float(v)
                fv *= scale_factor
                Q0_f[i, j] = fv
                Q0_f[j, i] = fv
        Q0_f = 0.5 * (Q0_f + Q0_f.T)
        return Q0_int, Q_den, Q0_f

    def _fast_check_pd_proposal(K_int: list[list[int]]) -> bool:
        """Fast PD check for internal metric-shaping proposals (decoded W is verified 100% exactly)."""
        # Quick diagonal check; Cholesky handles well-conditioned matrices, Decimal GSO in LLL guards extreme ones
        for i in range(RN):
            if K_int[i][i] <= 0:
                return False
        max_b = max((abs(K_int[i][i]).bit_length() for i in range(RN)), default=1)
        sh = max(0, max_b - 400)
        Kf = np.empty((RN, RN), dtype=np.float64)
        for i in range(RN):
            for j in range(i, RN):
                v = K_int[i][j]
                fv = (float(v >> sh) if v >= 0 else -float((-v) >> sh)) if sh > 0 else float(v)
                Kf[i, j] = fv
                Kf[j, i] = fv
        Kf = 0.5 * (Kf + Kf.T)
        try:
            np.linalg.cholesky(Kf)
            return True
        except np.linalg.LinAlgError:
            # Check smallest eigenvalue relative to trace: if only near-zero (ill-conditioned PD), allow LLL's Decimal Cholesky
            eigs = np.linalg.eigvalsh(Kf)
            return float(eigs[0]) > -1e-11 * float(eigs[-1])

    def _reduce_under_shaped_metric(
        K0_int: list[list[int]],
        stage_label: str,
        collect_bad: bool = True,
    ) -> tuple[bool, SaturatedSubmodule | None]:
        if not _fast_check_pd_proposal(K0_int):
            return False, None
        try:
            if use_bkz_in_weyl and RN <= 120:
                U_k, G_k = bkz_reduce_gram(K0_int, 1, block_size=min(bkz_block_size, RN), max_tours=4)
            else:
                U_k, G_k = lll_reduce_gram(K0_int, 1, delta=0.99)
        except ValueError:
            return False, None
        # Map back to original Z^{RN} coords: V_new = V0 * U_k
        V_new = (V0_obj @ np.array(U_k, dtype=object)).tolist()
        order_k = sorted(range(RN), key=lambda c: G_k[c][c])
        cols_new = [[V_new[r][c] for r in range(RN)] for c in order_k[: min(RN, 24)]]
        return True, check_z_candidates(cols_new, stage_label, collect_bad=collect_bad, max_bad_collect=4)

    # ---- Stage 2 (Method 1): Primal Plucker Moment SDP + Dual Plucker Metric K ----
    # Tractable in V0-basis directly when RN <= 100 and s_dim * N <= 32 (e.g., NTRU m=1 for n<=32!)
    if use_moment_sdp and RN <= 100 and s_dim <= 16 and (time.perf_counter() - t0) < time_budget_s:
        try:
            # Build Q_{nu, j} = V0^T M_tr(theta_j B_nu) V0 for all nu (and j=0..N-1 if small)
            q_blocks_int: list[tuple[list[list[int]], int, np.ndarray]] = []
            j_range = range(N) if (s_dim * N <= 24) else range(1)
            for B in B_list:
                for j in j_range:
                    tj = ring.theta(j)
                    Q_on = [[B[a][b] * tj for b in range(R)] for a in range(R)]
                    q_blocks_int.append(_transform_on_quadric_to_v0(Q_on))

            M_var = cp.Variable((RN, RN), PSD=True)
            eq_constraints = [cp.trace(M_var) == 1.0]
            plucker_eqs = []
            for _, _, Q0_f in q_blocks_int:
                c_eq = (cp.trace(Q0_f @ M_var) == 0.0)
                eq_constraints.append(c_eq)
                plucker_eqs.append(c_eq)

            prob = cp.Problem(cp.Minimize(cp.trace(G0_norm @ M_var)), eq_constraints)
            status = solve_cvxpy_sdp(prob)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and M_var.value is not None:
                # 2a. Extract dominant eigenvectors of primal M* and round to lattice vectors
                M_val = 0.5 * (M_var.value + M_var.value.T)
                evals, evecs = np.linalg.eigh(M_val)
                primal_z_cands: list[list[int]] = []
                for idx in range(1, min(5, RN) + 1):
                    v_eig = evecs[:, -idx]
                    abs_v = np.abs(v_eig)
                    max_v = float(np.max(abs_v))
                    if max_v < 1e-12:
                        continue
                    for scale_mult in (1.0, 2.0, 3.0, 5.0):
                        v_int = [int(round(float(x) * scale_mult / max_v)) for x in v_eig]
                        if any(x != 0 for x in v_int):
                            # Map back via V0
                            z_orig = [sum(V0[r][c] * v_int[c] for c in range(RN)) for r in range(RN)]
                            primal_z_cands.append(z_orig)
                W_hit = check_z_candidates(primal_z_cands, "moment_sdp_primal", collect_bad=False)
                if W_hit is not None:
                    return DestabilizerResult(
                        True, W_hit, "moment_sdp_primal", non_flag_count, 0,
                        (time.perf_counter() - t0) * 1000.0,
                        {"RN": RN, "plucker_dim": s_dim, "moment_obj": float(prob.value or 0.0)},
                    )

                # 2b. Construct dual Plucker-penalized metric K = G0 + sum alpha_k Q_k > 0
                dual_alphas = [float(c.dual_value) if c.dual_value is not None else 0.0 for c in plucker_eqs]
                # Check both +alpha and -alpha sign conventions of CVXPY duals; pick the one raising min eig!
                best_sgn = 0.0
                best_min_eig = float(np.linalg.eigvalsh(G0_norm)[0])
                for sgn in (1.0, -1.0, 0.5, -0.5):
                    K_try = G0_norm.copy()
                    for alpha, (_, _, Q0_f) in zip(dual_alphas, q_blocks_int):
                        K_try += (sgn * alpha) * Q0_f
                    me = float(np.linalg.eigvalsh(0.5 * (K_try + K_try.T))[0])
                    if me > best_min_eig + 1e-9:
                        best_min_eig = me
                        best_sgn = sgn

                if best_sgn != 0.0:
                    # Build exact integer K0_int = D_k * (G0_true + sum beta_k Q_k_true)
                    # Blend conservatively (0.8 * dual step) to guarantee strict PD after rationalization
                    scale_bits = 12
                    denom_b = 1 << scale_bits
                    # Express K0_int directly in common denominator D_tot
                    D_tot = G_T_den * denom_b
                    for _, Q_den, _ in q_blocks_int:
                        D_tot = math.lcm(D_tot, Q_den * denom_b)
                    mult_g = D_tot // G_T_den
                    K0_int = [[G0_int[i][j] * mult_g for j in range(RN)] for i in range(RN)]
                    for alpha, (Q0_int, Q_den, _) in zip(dual_alphas, q_blocks_int):
                        beta_num = int(round(0.8 * best_sgn * alpha * denom_b))
                        if beta_num == 0:
                            continue
                        mult_q = (D_tot // (Q_den * denom_b)) * beta_num
                        for i in range(RN):
                            ki = K0_int[i]
                            qi = Q0_int[i]
                            for j in range(RN):
                                ki[j] += mult_q * qi[j]
                    _pd_ok, W_hit = _reduce_under_shaped_metric(K0_int, "moment_sdp_dual_K", collect_bad=True)
                    if W_hit is not None:
                        return DestabilizerResult(
                            True, W_hit, "moment_sdp_dual_K", non_flag_count, 0,
                            (time.perf_counter() - t0) * 1000.0,
                            {"RN": RN, "plucker_dim": s_dim},
                        )
        except Exception:
            pass

    # ---- Stage 3 (Method 2): Iterative Flag-Penalized Metric Shaping ----
    # Accumulate tailored exact Plucker-vanishing quadrics P_l = sum_nu (y_l^T B_nu y_l) B_nu
    shaping_quadrics: list[tuple[list[list[int]], int, np.ndarray]] = []
    shaping_rounds = 0

    # We also compute V0^{-1} in float64 to map bad_z_vecs into V0-basis coordinates quickly
    V0_f = np.array(V0, dtype=np.float64)
    try:
        V0_inv_f = np.linalg.inv(V0_f)
    except np.linalg.LinAlgError:
        V0_inv_f = np.linalg.pinv(V0_f)

    used_bad_idx = 0
    for round_idx in range(1, max_shaping_rounds + 1):
        if (time.perf_counter() - t0) > time_budget_s:
            break
        # Build tailored quadrics for newly discovered bad non-flag vectors (up to 4 new per round)
        added_this_round = 0
        while used_bad_idx < len(bad_z_vecs) and added_this_round < 4 and len(shaping_quadrics) < 16:
            zv = bad_z_vecs[used_bad_idx]
            used_bad_idx += 1
            y_bad = wm.z_vec_to_on_vec(zv)
            P_on = _build_tailored_plucker_quadric(wm, y_bad)
            if P_on is None:
                continue
            Q0_int, Q0_den, Q0_f = _transform_on_quadric_to_v0(P_on)
            # Normalize Q0_f magnitude for numerical stability inside the cutting-plane SDP
            q_norm = float(np.linalg.norm(Q0_f, ord="fro"))
            if q_norm > 1e-18:
                shaping_quadrics.append((Q0_int, Q0_den, Q0_f))
                added_this_round += 1

        if not shaping_quadrics:
            break
        shaping_rounds = round_idx

        # Solve tiny cutting-plane SDP over L = len(shaping_quadrics) scalar weights beta_k!
        # Maximize minimum inflation ratio gamma on bad vectors subject to
        #   0.25 * G0_norm <= G0_norm + sum_k beta_k Q0_f_k <= 25.0 * G0_norm.
        L_q = len(shaping_quadrics)
        # Normalize each Q0_f_k so beta_k is O(1)
        q_scales = [max(float(np.linalg.norm(q[2], ord="fro")), 1e-30) for q in shaping_quadrics]
        Q_unit = [q[2] / sc for q, sc in zip(shaping_quadrics, q_scales)]

        # Precompute y_bad in V0 coords for all bad_z_vecs seen so far (up to 16)
        bad_subset = bad_z_vecs[:16]
        bad_v0 = [V0_inv_f @ np.array(zv, dtype=np.float64) for zv in bad_subset]

        beta_opt: np.ndarray | None = None
        if RN <= 80:
            try:
                beta_var = cp.Variable(L_q)
                gamma_var = cp.Variable()
                K_expr = G0_norm
                for k_idx in range(L_q):
                    K_expr = K_expr + beta_var[k_idx] * Q_unit[k_idx]
                constraints = [
                    K_expr - 0.25 * G0_norm >> 0,
                    25.0 * G0_norm - K_expr >> 0,
                ]
                for yb in bad_v0:
                    base_n = float(yb @ G0_norm @ yb)
                    if base_n <= 1e-18:
                        continue
                    coeffs_y = np.array([float(yb @ Q_unit[k_idx] @ yb) / base_n for k_idx in range(L_q)])
                    constraints.append(1.0 + coeffs_y @ beta_var >= gamma_var)

                prob = cp.Problem(cp.Maximize(gamma_var), constraints)
                status = solve_cvxpy_sdp(prob)
                if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and beta_var.value is not None:
                    beta_opt = beta_var.value
            except Exception:
                beta_opt = None
        else:
            # Fast exact-spectrum cutting-plane optimizer for RN > 80 (avoids slow 160x160 IPM cones!)
            try:
                L_ch = np.linalg.cholesky(G0_norm)
                L_inv = np.linalg.inv(L_ch)
                W_list = [0.5 * (L_inv @ Q_unit[k_idx] @ L_inv.T + (L_inv @ Q_unit[k_idx] @ L_inv.T).T) for k_idx in range(L_q)]
                C_rows = []
                for yb in bad_v0:
                    base_n = float(yb @ G0_norm @ yb)
                    if base_n <= 1e-18:
                        continue
                    C_rows.append(np.array([float(yb @ Q_unit[k_idx] @ yb) / base_n for k_idx in range(L_q)]))
                if C_rows:
                    C_mat = np.vstack(C_rows)  # (n_bad, L_q)
                    beta_cur = np.zeros(L_q, dtype=np.float64)
                    best_beta = beta_cur.copy()
                    best_gamma = 1.0
                    # Start with direction maximizing minimum inflation across bad vectors
                    for step_it in range(18):
                        vals = 1.0 + C_mat @ beta_cur
                        worst_idx = int(np.argmin(vals))
                        grad = C_mat[worst_idx]
                        gnorm = float(np.linalg.norm(grad))
                        if gnorm < 1e-12:
                            break
                        step_sz = 0.8 / (1.0 + 0.3 * step_it)
                        cand = beta_cur + step_sz * (grad / gnorm)
                        # Project cand onto exact spectral feasible set 0.25 I <= I + sum cand_k W_k <= 25 I
                        M_sum = np.zeros((RN, RN), dtype=np.float64)
                        for k_idx in range(L_q):
                            if cand[k_idx] != 0.0:
                                M_sum += cand[k_idx] * W_list[k_idx]
                        eigs = np.linalg.eigvalsh(M_sum)
                        # Need 1 + t * eigs[0] >= 0.25 and 1 + t * eigs[-1] <= 25.0
                        t_scale = 1.0
                        if eigs[0] < -0.75:
                            t_scale = min(t_scale, 0.74 / (-float(eigs[0])))
                        if eigs[-1] > 24.0:
                            t_scale = min(t_scale, 23.5 / float(eigs[-1]))
                        beta_cur = t_scale * cand
                        gam = float(np.min(1.0 + C_mat @ beta_cur))
                        if gam > best_gamma:
                            best_gamma = gam
                            best_beta = beta_cur.copy()
                    if best_gamma > 1.0 + 1e-6:
                        beta_opt = best_beta
            except np.linalg.LinAlgError:
                beta_opt = None

        if beta_opt is None:
            # Analytic fallback: step along the newest tailored quadric up to 50% of PD boundary
            beta_opt = np.zeros(L_q, dtype=np.float64)
            Q_last = Q_unit[-1]
            try:
                L_ch = np.linalg.cholesky(G0_norm)
                L_inv = np.linalg.inv(L_ch)
                M_rel = L_inv @ Q_last @ L_inv.T
                min_rel = float(np.linalg.eigvalsh(0.5 * (M_rel + M_rel.T))[0])
                step = 0.5 / abs(min_rel) if min_rel < -1e-9 else 1.0
                beta_opt[-1] = min(step, 5.0)
            except np.linalg.LinAlgError:
                break

        # Convert float64 weights beta_opt / q_scales into exact rational shaped integer Gram K0_int!
        # Recall: G0_norm + sum (beta_k / q_scales[k]) * Q0_f_k
        # And Q0_f_k / G0_norm corresponds to (Q0_int / Q0_den) / (G0_int / G_T_den).
        # Wait: Q0_f_k = Q0_int_k * (G_T_den / Q0_den_k) / (2^bit_shift * g0_scale)
        # While G0_norm = G0_int / (2^bit_shift * g0_scale)!
        # Therefore, in the exact ratio (G0_int / G_T_den) + sum w_k * (Q0_int_k / Q0_den_k):
        #   w_k = (beta_opt[k] / q_scales[k])!  (Same scale factor cancels identically!)
        denom_w = 1 << 14
        D_tot = G_T_den * denom_w
        for _, Q0_den, _ in shaping_quadrics:
            D_tot = math.lcm(D_tot, Q0_den * denom_w)

        # Try damping ladder (0.85, 0.5, 0.25, 0.1) so exact PD is strictly respected
        W_hit = None
        for damp in (0.85, 0.5, 0.25, 0.1):
            mult_g = D_tot // G_T_den
            K0_int = [[G0_int[i][j] * mult_g for j in range(RN)] for i in range(RN)]
            for k_idx, (Q0_int, Q0_den, _) in enumerate(shaping_quadrics):
                w_real = damp * float(beta_opt[k_idx]) / q_scales[k_idx]
                w_num = int(round(w_real * denom_w))
                if w_num == 0:
                    continue
                mult_q = (D_tot // (Q0_den * denom_w)) * w_num
                for i in range(RN):
                    ki = K0_int[i]
                    qi = Q0_int[i]
                    for j in range(RN):
                        ki[j] += mult_q * qi[j]
            pd_ok, W_hit = _reduce_under_shaped_metric(K0_int, f"plucker_shaping_r{round_idx}", collect_bad=True)
            if pd_ok:
                break

        if W_hit is not None:
            return DestabilizerResult(
                True, W_hit, f"plucker_shaping_r{round_idx}", non_flag_count, shaping_rounds,
                (time.perf_counter() - t0) * 1000.0,
                {"RN": RN, "plucker_dim": s_dim, "num_quadrics": len(shaping_quadrics)},
            )

    return DestabilizerResult(
        False, None, "exhausted", non_flag_count, shaping_rounds,
        (time.perf_counter() - t0) * 1000.0,
        {"RN": RN, "plucker_dim": s_dim, "num_quadrics": len(shaping_quadrics)},
    )
