"""Track A: RankTwo_N solvers over O_N (Gauss N=1, Tower-Recursive Scalar Restriction
Baseline, and Direct Polynomial-Time SL_2(O_N) + Unit Balancing + Multi-Place SDP Solver).

Valid output contract for (O_N^2, g_{r,t}) and threshold E_kappa = e^{2 kappa} >= 1:
  - Either ("submodule"): saturated rank-1 O_N-submodule l < O_N^2 with r_l < E_kappa^(-N)
    (equivalently deg(l) > kappa), verified in 100% exact rational arithmetic; OR
  - ("form"): O_N-valued symmetric form h in Sym_2(O_N) with (1/3) g <= h <= alpha_emp E_kappa g
    across all real places, verified in 100% exact rational arithmetic via M_tr.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import time

import cvxpy as cp
import numpy as np

from .certificates import (
    certify_upper_bound_c,
    discover_destabilizer_plucker,
    solve_cvxpy_sdp,
    synthesize_form_for_weyl,
)
from .lattice import (
    FreeONLattice,
    SaturatedSubmodule,
    canonical_col_hnf,
    is_totally_pd,
    loewner_le,
    m_tr_matrix,
    saturate_z_submodule,
)
from .lll_bkz import bkz_reduce_gram, lll_reduce_gram, on_lll_reduce
from .ring import (
    RealCyclotomicRing,
    RingElem,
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
from .weyl import WeylModule


# ---------------------------------------------------------------------------
# Data Structures, Instance Generators & Exact Contract Verifier
# ---------------------------------------------------------------------------

@dataclass
class RankTwoResult:
    kind: str  # "submodule", "form", or "timeout"
    submodule: SaturatedSubmodule | None
    form: list[list[RingElem]] | None
    alpha_emp: Fraction | None
    verified: bool
    runtime_ms: float
    method: str
    recursive_calls: int = 0


def make_rank_two_metric(
    ring: RealCyclotomicRing,
    r: int | Fraction,
    t: RingElem,
) -> list[list[RingElem]]:
    """Construct exact G_{r,t} = [[r, -r*t], [-r*t, r*t^2 + 1/r]] in Sym_2(E_N) (det = 1)."""
    r_frac = Fraction(r)
    r_elem = ring.from_fraction(r_frac)
    inv_r = ring.from_fraction(Fraction(1, r_frac))
    neg_rt = -(r_elem * t)
    g22 = r_elem * (t * t) + inv_r
    return [[r_elem, neg_rt], [neg_rt, g22]]


def theoretical_alpha_bound(N: int) -> float:
    """Published tower/transference benchmark bound Theta_0(N)^4 = (17 N sqrt(ln(2 N^2)))^4."""
    theta0 = 17.0 * float(N) * math.sqrt(math.log(2.0 * float(N * N)))
    return theta0 ** 4


def verify_rank_two_output(
    ring: RealCyclotomicRing,
    G: list[list[RingElem]],
    E_kappa: Fraction,
    result: RankTwoResult,
) -> bool:
    """100% exact rational deterministic verification of the RankTwo_N output contract."""
    N = ring.N
    E_k = Fraction(E_kappa)
    lat = FreeONLattice(ring, G, verify=False)
    r_lat = lat.r_value()  # = 1 for standard G_{r,t}

    if result.kind == "submodule":
        sub = result.submodule
        if sub is None or sub.rank != 1:
            return False
        try:
            rechecked = lat.submodule_from_z_basis(sub.z_basis_list(), verify=True)
        except Exception:
            return False
        if rechecked.r_value != sub.r_value:
            return False
        # Exact condition: deg(l) > mu(Pi) + kappa
        # Since deg(l) = -ln(r_l)/(2N), mu(Pi) = -ln(r_lat)/(4N), kappa = ln(E_k)/2:
        # deg(l) > mu(Pi) + kappa <=> r_l^2 < r_lat * E_k^(-2N)
        lhs = (rechecked.r_value ** 2) * (E_k ** (2 * N))
        return lhs < r_lat

    if result.kind == "form":
        h = result.form
        alpha = result.alpha_emp
        if h is None or alpha is None or alpha <= 0:
            return False
        if len(h) != 2 or not ring_mat_is_symmetric(h) or not ring_mat_is_integral(h):
            return False
        low_ok = loewner_le(ring_mat_scale(Fraction(1, 3), G), h)
        if not low_ok:
            return False
        upper_bound = Fraction(alpha) * E_k
        up_ok = loewner_le(h, ring_mat_scale(upper_bound, G))
        return up_ok

    return False


def generate_rank_two_instance(
    N: int,
    r: int = 16,
    E_kappa: Fraction = Fraction(4),
    regime: str = "semistable",
    seed: int = 0,
) -> tuple[RealCyclotomicRing, list[list[RingElem]], RingElem]:
    """Generate test instances (ring, G_{r,t}, t) for planted or semistable regimes.

    - regime="planted": constructs t = p/q + delta with small non-trivial q in O_N so
      deg(O_N (p, q)) > kappa (guaranteed destabilizing rank-1 submodule).
    - regime="semistable": constructs well-mixed badly-approximable t in E_N so
      no short rank-1 submodule exceeds kappa (triggers verified Form output).
    """
    ring = RealCyclotomicRing.get(N)
    rng = np.random.default_rng(seed)

    if regime == "planted":
        # Choose non-trivial q in O_N with small positive norm so Nm(q^2 / r) << E_kappa^(-N)
        if N == 1:
            q_elem = ring.from_int(int(rng.integers(2, max(3, int(math.sqrt(r / float(E_kappa))) ))))
            p_int = int(rng.integers(1, 20))
            while math.gcd(p_int, q_elem.nums[0]) != 1:
                p_int += 1
            p_elem = ring.from_int(p_int)
        else:
            # q = c0 + small perturbation in theta_1 (small norm, non-unit when possible)
            q_coeffs = [0] * N
            q_coeffs[0] = 2 if r >= 64 else 1
            q_coeffs[1] = int(rng.choice([-1, 1]))
            if N >= 4 and r >= 256:
                q_coeffs[2] = int(rng.choice([-1, 0, 1]))
            q_elem = ring.from_coeffs(q_coeffs)
            # If Nm(q)^2 / r^N is not small enough, fall back to a unit or 1 + small
            if abs(q_elem.norm()) ** 2 >= (Fraction(r) / (2 * E_kappa)) ** N:
                q_elem = ring.one() if N == 1 else (ring.one() + ring.theta(1))
                if abs(q_elem.norm()) ** 2 >= (Fraction(r) / (2 * E_kappa)) ** N:
                    q_elem = ring.one()
            p_coeffs = [int(x) for x in rng.integers(-3, 4, size=N)]
            if all(v == 0 for v in p_coeffs):
                p_coeffs[0] = 1
            p_elem = ring.from_coeffs(p_coeffs)

        # Tiny perturbation delta with |delta_v| <= 1 / (8 * r * max|q_v|)
        denom_d = 16 * r
        d_coeffs = [Fraction(int(rng.integers(-1, 2)), denom_d) for _ in range(N)]
        if all(x == 0 for x in d_coeffs):
            d_coeffs[0] = Fraction(1, denom_d)
        delta = ring.from_coeffs(d_coeffs)
        t = (p_elem / q_elem) + delta
        G = make_rank_two_metric(ring, r, t)
        return ring, G, t

    if regime == "semistable":
        # Construct t such that (O_N^2, G_{r,t}) is near-semistable (small mu_max <= kappa).
        # Start from a random denominator D = 2*r + 1 (or prime-like) and well-spread numerators
        # around a golden-ratio / quadratic irrational approximation so no small q has q*t near O_N.
        den = 2 * r + 1
        phi_irrat = (math.sqrt(5.0) - 1.0) / 2.0
        for attempt in range(20):
            # Build real-place values t_v near shifted irrational fractional parts
            shifts = rng.uniform(0.15, 0.85, size=N)
            t_vals = np.array(
                [((phi_irrat * (k + 1) + shifts[k] + 0.07 * attempt) % 1.0) - 0.5 for k in range(N)],
                dtype=np.float64,
            )
            c_float = ring.from_embeddings_float(t_vals)
            # Quantize to denominator `den`
            t_nums = tuple(int(round(float(x) * den)) for x in c_float)
            if all(v == 0 for v in t_nums):
                t_nums = (den // 3,) + (0,) * (N - 1)
            t = RingElem(ring, t_nums, den)
            G = make_rank_two_metric(ring, r, t)
            # Quick check after O_N-LLL that neither basis vector has huge degree > kappa
            _, _, G_red = on_lll_reduce(ring, G, delta=0.98, max_steps=30)
            g11_emb = G_red[0][0].embed()
            g22_emb = G_red[1][1].embed()
            log_nm1 = float(np.sum(np.log(np.maximum(g11_emb, 1e-300))))
            log_nm2 = float(np.sum(np.log(np.maximum(g22_emb, 1e-300))))
            min_log_nm = min(log_nm1, log_nm2)
            if min_log_nm >= -float(N) * math.log(float(E_kappa)) + 0.1:
                return ring, G, t
        return ring, G, t

    raise ValueError(f"Unknown regime: {regime}")


# ---------------------------------------------------------------------------
# Tightest Exact Dyadic Alpha Certification for Rank-Two Forms
# ---------------------------------------------------------------------------

def _certify_rank_two_alpha(
    G: list[list[RingElem]],
    h: list[list[RingElem]],
    E_kappa: Fraction,
    dyadic_bits: int = 12,
) -> Fraction | None:
    """Verify exact (1/3) G <= h and return tightest certified dyadic alpha_emp with h <= alpha E_kappa G."""
    if not ring_mat_is_integral(h) or not ring_mat_is_symmetric(h):
        return None
    G_emb = ring_mat_embed(G)
    h_emb = ring_mat_embed(h)
    N = G_emb.shape[0]
    min_ratio = float("inf")
    max_ratio = 0.0
    for r in range(N):
        Gr = 0.5 * (G_emb[r] + G_emb[r].T)
        hr = 0.5 * (h_emb[r] + h_emb[r].T)
        try:
            L = np.linalg.cholesky(Gr)
            L_inv = np.linalg.inv(L)
            M = L_inv @ hr @ L_inv.T
            eigs = np.linalg.eigvalsh(0.5 * (M + M.T))
        except np.linalg.LinAlgError:
            return None
        if eigs[0] < min_ratio:
            min_ratio = float(eigs[0])
        if eigs[-1] > max_ratio:
            max_ratio = float(eigs[-1])

    if min_ratio < (1.0 / 3.0) - 1e-7 or not math.isfinite(max_ratio):
        return None

    # Exact rational lower bound check: (1/3) G <= h
    if not loewner_le(ring_mat_scale(Fraction(1, 3), G), h):
        return None

    alpha_float = max_ratio / float(E_kappa)
    exp2 = math.floor(math.log2(max(alpha_float, 1e-12)))
    shift = max(0, dyadic_bits - exp2)
    denom = 1 << shift
    for margin in (1.0 + 1e-5, 1.0 + 1e-3, 1.0 + 1e-2, 1.05, 1.25, 2.0):
        num = math.ceil(alpha_float * margin * denom)
        alpha_cand = Fraction(max(1, num), denom)
        if loewner_le(h, ring_mat_scale(alpha_cand * E_kappa, G)):
            return alpha_cand
    return None


# ---------------------------------------------------------------------------
# Base Case N = 1: Exact Gauss Reduction
# ---------------------------------------------------------------------------

def gauss_rank_two_n1(
    G: list[list[RingElem]],
    E_kappa: Fraction = Fraction(4),
) -> RankTwoResult:
    """Exact Gauss reduction solver for N = 1 (Z^2, G)."""
    t0 = time.perf_counter()
    ring = RealCyclotomicRing.get(1)
    E_k = Fraction(E_kappa)
    lat = FreeONLattice(ring, G, verify=False)
    r_lat = lat.r_value()

    # Exact Fraction 2x2 Gram matrix and unimodular U in GL_2(Z)
    g11 = G[0][0][0]
    g12 = G[0][1][0]
    g22 = G[1][1][0]
    u = [[1, 0], [0, 1]]  # columns are basis vectors

    while True:
        if g22 < g11:
            g11, g22 = g22, g11
            u[0][0], u[0][1] = u[0][1], u[0][0]
            u[1][0], u[1][1] = u[1][1], u[1][0]
        # Nearest integer to g12 / g11
        ratio = g12 / g11
        q = int(math.floor(ratio + Fraction(1, 2)))
        if q == 0:
            break
        # b2 <- b2 - q * b1
        g22 = g22 - 2 * q * g12 + q * q * g11
        g12 = g12 - q * g11
        u[0][1] -= q * u[0][0]
        u[1][1] -= q * u[1][0]
        if g22 >= g11:
            # Check if still size-reduced
            if abs(2 * g12) <= g11:
                break

    # Check if shortest basis vector b1 beats threshold: r_l^2 * E_k^2 < r_lat
    if (g11 * g11) * (E_k * E_k) < r_lat:
        vec_on = [ring.from_int(u[0][0]), ring.from_int(u[1][0])]
        sub = lat.submodule_from_on_vectors([vec_on])
        res = RankTwoResult(
            kind="submodule",
            submodule=sub,
            form=None,
            alpha_emp=None,
            verified=True,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            method="gauss_n1",
        )
        res.verified = verify_rank_two_output(ring, G, E_k, res)
        return res

    # Otherwise build integral form by rounding c * E_k * G_red (c=4 guaranteed alpha <= 6)
    det_u = u[0][0] * u[1][1] - u[0][1] * u[1][0]
    assert abs(det_u) == 1
    # U^{-1}
    u_inv = [
        [ring.from_int(u[1][1] * det_u), ring.from_int(-u[0][1] * det_u)],
        [ring.from_int(-u[1][0] * det_u), ring.from_int(u[0][0] * det_u)],
    ]
    u_inv_T = ring_mat_transpose(u_inv)

    best_h: list[list[RingElem]] | None = None
    best_alpha: Fraction | None = None
    # Try compact scales before guaranteed c = 4 (note scale also adjusts if det G != 1)
    g_scale = math.sqrt(float(r_lat))
    base_scale = E_k / Fraction(math.floor(g_scale) if g_scale >= 1.0 else 1)
    for mult in (Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4), Fraction(6)):
        sc = mult * E_k
        h11 = int(math.floor(sc * g11 + Fraction(1, 2)))
        h12 = int(math.floor(sc * g12 + Fraction(1, 2)))
        h22 = int(math.floor(sc * g22 + Fraction(1, 2)))
        if h11 <= 0:
            h11 = 1
        if h22 <= 0:
            h22 = 1
        H_red = [
            [ring.from_int(h11), ring.from_int(h12)],
            [ring.from_int(h12), ring.from_int(h22)],
        ]
        h_orig = ring_mat_mul(u_inv_T, ring_mat_mul(H_red, u_inv))
        alpha_c = _certify_rank_two_alpha(G, h_orig, E_k)
        if alpha_c is not None and (best_alpha is None or alpha_c < best_alpha):
            best_alpha = alpha_c
            best_h = h_orig

    # Guaranteed fallback: round 4 * max(E_k, 1/g11) * G_red
    if best_h is None:
        sc = max(4 * E_k, Fraction(4) / g11)
        H_red = [
            [ring.from_int(max(1, int(round(float(sc * g11))))), ring.from_int(int(round(float(sc * g12))))],
            [ring.from_int(int(round(float(sc * g12)))), ring.from_int(max(1, int(round(float(sc * g22)))))],
        ]
        best_h = ring_mat_mul(u_inv_T, ring_mat_mul(H_red, u_inv))
        best_alpha = _certify_rank_two_alpha(G, best_h, E_k)

    res = RankTwoResult(
        kind="form",
        submodule=None,
        form=best_h,
        alpha_emp=best_alpha,
        verified=False,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        method="gauss_n1",
    )
    res.verified = verify_rank_two_output(ring, G, E_k, res)
    return res


# ---------------------------------------------------------------------------
# Direct Polynomial-Time RankTwo_N Solver (Section 3.3 Track A)
# ---------------------------------------------------------------------------

def _sl2_unit_reduce(
    ring: RealCyclotomicRing,
    G: list[list[RingElem]],
    max_iters: int = 40,
) -> tuple[list[list[RingElem]], list[list[RingElem]], list[list[RingElem]]]:
    """Algebraic SL_2(O_N) + cyclotomic unit reduction returning (U, U_inv, G_red = U^T G U)."""
    U, U_inv, G_red = on_lll_reduce(ring, G, delta=0.99, max_steps=max_iters, use_unit_balancing=True)
    # Extra 2x2 polish loop specifically minimizing max_v ln G_11,v
    one = ring.one()
    N = ring.N
    for _ in range(15):
        changed = False
        g11_e = G_red[0][0].embed()
        g12_e = G_red[0][1].embed()
        g22_e = G_red[1][1].embed()
        if float(np.mean(np.log(np.maximum(g22_e, 1e-300)))) < float(np.mean(np.log(np.maximum(g11_e, 1e-300)))) - 1e-9:
            # Swap cols 0, 1
            for r in range(2):
                U[r][0], U[r][1] = U[r][1], U[r][0]
            U_inv[0], U_inv[1] = U_inv[1], U_inv[0]
            G_red = [[G_red[1][1], G_red[1][0]], [G_red[0][1], G_red[0][0]]]
            g11_e, g22_e = g22_e, g11_e
            changed = True

        # Balance G_11 across places with diag(u, u^-1) in SL_2(O_N)
        if N > 1:
            u, u_inv = ring.balance_unit(g11_e, max_exp=6)
            if u != one:
                for r in range(2):
                    U[r][0] = u * U[r][0]
                    U[r][1] = u_inv * U[r][1]
                for c in range(2):
                    U_inv[0][c] = u_inv * U_inv[0][c]
                    U_inv[1][c] = u * U_inv[1][c]
                G_red = [
                    [u * u * G_red[0][0], G_red[0][1]],
                    [G_red[1][0], u_inv * u_inv * G_red[1][1]],
                ]
                g11_e = G_red[0][0].embed()
                g12_e = G_red[0][1].embed()
                changed = True

        # Size-reduce z_2 <- z_2 - q * z_1
        q = ring.from_embeddings_rounded(g12_e / np.maximum(g11_e, 1e-300))
        if not q.is_zero():
            for r in range(2):
                U[r][1] = U[r][1] - q * U[r][0]
            for c in range(2):
                U_inv[0][c] = U_inv[0][c] + q * U_inv[1][c]
            new_g22 = G_red[1][1] - (q + q) * G_red[0][1] + q * q * G_red[0][0]
            new_g12 = G_red[0][1] - q * G_red[0][0]
            G_red = [[G_red[0][0], new_g12], [new_g12, new_g22]]
            changed = True

        if not changed:
            break
    return U, U_inv, G_red


def _eval_form_ratio_2x2(h_emb: np.ndarray, G_emb: np.ndarray) -> tuple[float, float]:
    """Return (min_gen_eig, max_gen_eig) of h_emb relative to G_emb across all N places (fast 2x2 formula)."""
    # Exact 2x2 Cholesky/eigenvalue vectorized across all N places!
    g11 = G_emb[:, 0, 0]
    g12 = G_emb[:, 0, 1]
    g22 = G_emb[:, 1, 1]
    # L = [[l11, 0], [l21, l22]] with L L^T = G
    l11 = np.sqrt(np.maximum(g11, 1e-300))
    l21 = g12 / l11
    l22 = np.sqrt(np.maximum(g22 - l21 * l21, 1e-300))
    # L^{-1} = [[a, 0], [b, c]]
    a = 1.0 / l11
    c = 1.0 / l22
    b = -l21 * a * c

    h11 = h_emb[:, 0, 0]
    h12 = h_emb[:, 0, 1]
    h22 = h_emb[:, 1, 1]
    # M = L^{-1} h L^{-T}:
    m11 = a * a * h11
    m12 = a * (b * h11 + c * h12)
    m22 = b * b * h11 + 2.0 * b * c * h12 + c * c * h22

    tr = m11 + m22
    diff = m11 - m22
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * m12 * m12, 0.0))
    lam_min = 0.5 * (tr - disc)
    lam_max = 0.5 * (tr + disc)
    return float(np.min(lam_min)), float(np.max(lam_max))


def direct_rank_two(
    ring: RealCyclotomicRing,
    G: list[list[RingElem]],
    E_kappa: Fraction = Fraction(4),
) -> RankTwoResult:
    """Direct polynomial-time RankTwo_N solver over O_N (no tower recursion!).

    Stages:
      1. Algebraic SL_2(O_N) + cyclotomic unit balancing.
      2. 2N-dimensional Z-lattice LLL/BKZ + unit-reweighted submodule search.
      3. Multi-place 2x2 robust-margin SDP (3N variables) + coordinate-descent integer
         polish + Banaszczyk dual-functional SOS fallback.
      4. 100% exact rational deterministic verification.
    """
    t0 = time.perf_counter()
    N = ring.N
    E_k = Fraction(E_kappa)
    if N == 1:
        return gauss_rank_two_n1(G, E_k)

    lat = FreeONLattice(ring, G, verify=False)
    r_lat = lat.r_value()
    # Threshold for rank-1 submodule: r_l^2 * E_k^(2N) < r_lat
    E_k_2N = E_k ** (2 * N)

    # ---- Stage 1: Algebraic SL_2(O_N) + Unit Reduction ----
    U, U_inv, G_red = _sl2_unit_reduce(ring, G)

    # Immediate check on reduced basis vectors z_1 = U[:, 0], z_2 = U[:, 1]
    for col_idx in (0, 1):
        nm = G_red[col_idx][col_idx].norm()
        if (nm * nm) * E_k_2N < r_lat:
            vec_orig = [U[0][col_idx], U[1][col_idx]]
            sub = lat.submodule_from_on_vectors([vec_orig])
            if (sub.r_value ** 2) * E_k_2N < r_lat:
                res = RankTwoResult(
                    "submodule", sub, None, None, False,
                    (time.perf_counter() - t0) * 1000.0, "direct_sl2",
                )
                res.verified = verify_rank_two_output(ring, G, E_k, res)
                return res

    # ---- Stage 2: 2N-dim Submodule Search (LLL/BKZ + Unit-Reweighted Forms) ----
    G_emb = ring_mat_embed(G_red)
    cand_on_vecs: list[tuple[float, list[RingElem]]] = []
    seen_dirs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    def collect_from_metric_z(M_on: list[list[RingElem]], use_bkz: bool = False) -> None:
        G_z_int, G_z_den = m_tr_matrix(M_on)
        if use_bkz and 2 * N <= 32:
            U_z, G_z_red = bkz_reduce_gram(G_z_int, G_z_den, block_size=min(10, 2 * N), max_tours=6)
        else:
            U_z, G_z_red = lll_reduce_gram(G_z_int, G_z_den, delta=0.99)
        order = sorted(range(2 * N), key=lambda c: G_z_red[c][c])
        for c in order[: min(10, 2 * N)]:
            col = [U_z[r][c] for r in range(2 * N)]
            z0 = RingElem(ring, tuple(col[:N]), 1)
            z1 = RingElem(ring, tuple(col[N:]), 1)
            if z0.is_zero() and z1.is_zero():
                continue
            key = (z0.nums, z1.nums)
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            # Fast float64 norm estimate log Nm(g_red(z, z))
            e0 = z0.embed()
            e1 = z1.embed()
            q_vals = G_emb[:, 0, 0] * e0 * e0 + 2.0 * G_emb[:, 0, 1] * e0 * e1 + G_emb[:, 1, 1] * e1 * e1
            log_nm = float(np.sum(np.log(np.maximum(q_vals, 1e-300))))
            cand_on_vecs.append((log_nm, [z0, z1]))

    collect_from_metric_z(G_red, use_bkz=True)

    # Also test up to 3 unit-reweighted trace forms to expose vectors short in unbalanced places
    tp_units = ring.totally_positive_units()
    step_u = max(1, len(tp_units) // 3)
    for u2 in tp_units[::step_u][:3]:
        collect_from_metric_z(ring_mat_scale(u2, G_red), use_bkz=False)

    cand_on_vecs.sort(key=lambda item: item[0])
    # Exact saturation + exact degree check on top 6 shortest distinct directions
    log_thresh = math.log(float(r_lat)) / 2.0 - float(N) * math.log(float(E_k))
    for log_nm, z_red in cand_on_vecs[:6]:
        # Even if log_nm slightly above threshold, saturation can shrink r_l if z_red has ideal factor
        if log_nm > log_thresh + float(N) * 2.5:
            break
        # Map z_red back to original basis: z_orig = U * z_red
        z_orig = [
            U[0][0] * z_red[0] + U[0][1] * z_red[1],
            U[1][0] * z_red[0] + U[1][1] * z_red[1],
        ]
        sub = lat.submodule_from_on_vectors([z_orig])
        if (sub.r_value ** 2) * E_k_2N < r_lat:
            res = RankTwoResult(
                "submodule", sub, None, None, False,
                (time.perf_counter() - t0) * 1000.0, "direct_z_search",
            )
            res.verified = verify_rank_two_output(ring, G, E_k, res)
            return res

    # ---- Stage 3: Direct Multi-Place 2x2 Robust-Margin SDP + Polish + SOS Fallback ----
    W = ring.embed_matrix()
    best_h_red: list[list[RingElem]] | None = None
    best_h_emb: np.ndarray | None = None
    best_max_ratio = float("inf")
    best_submethod = "none"

    def consider_h(h_cand: list[list[RingElem]], label: str) -> None:
        nonlocal best_h_red, best_h_emb, best_max_ratio, best_submethod
        emb = ring_mat_embed(h_cand)
        min_r, max_r = _eval_form_ratio_2x2(emb, G_emb)
        if min_r < (1.0 / 3.0) + 1e-6:
            # Compute minimal integer k * I_2 shift to clear (1/3) G_red at all places
            max_need = 0.0
            for r_idx in range(N):
                diff_m = (1.0 / 3.0) * G_emb[r_idx] - emb[r_idx]
                lam = float(np.linalg.eigvalsh(0.5 * (diff_m + diff_m.T))[-1])
                if lam > max_need:
                    max_need = lam
            shift = max(1, int(math.ceil(max_need + 1e-4)))
            s_el = ring.from_int(shift)
            h_cand = [
                [h_cand[0][0] + s_el, h_cand[0][1]],
                [h_cand[1][0], h_cand[1][1] + s_el],
            ]
            emb = emb.copy()
            emb[:, 0, 0] += shift
            emb[:, 1, 1] += shift
            min_r, max_r = _eval_form_ratio_2x2(emb, G_emb)

        if min_r >= (1.0 / 3.0) + 1e-6 and max_r < best_max_ratio:
            best_max_ratio = max_r
            best_h_red = h_cand
            best_h_emb = emb
            best_submethod = label

    # 3a. Direct scaled Chebyshev rounding across geometric scale ladder
    for sc in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0):
        h11 = ring.from_embeddings_rounded(sc * G_emb[:, 0, 0])
        h12 = ring.from_embeddings_rounded(sc * G_emb[:, 0, 1])
        h22 = ring.from_embeddings_rounded(sc * G_emb[:, 1, 1])
        consider_h([[h11, h12], [h12, h22]], f"direct_round_s={sc}")

    # 3b. Direct 3N-variable Multi-Place Robust-Margin 2x2 SDP
    tau_ladder = (0.2, 1.0, 2.0 * math.sqrt(float(N))) if N >= 16 else (0.15, 0.4, 1.0, math.sqrt(float(N)), 2.5 * math.sqrt(float(N)))
    for tau in tau_ladder:
        try:
            c11 = cp.Variable(N)
            c12 = cp.Variable(N)
            c22 = cp.Variable(N)
            mu_var = cp.Variable(nonneg=True)
            v11 = W @ c11
            v12 = W @ c12
            v22 = W @ c22
            constraints = []
            for r_idx in range(N):
                Hr = cp.bmat([[v11[r_idx], v12[r_idx]], [v12[r_idx], v22[r_idx]]])
                Gr = G_emb[r_idx]
                constraints.append(Hr - (1.0 / 3.0) * Gr - tau * np.eye(2) >> 0)
                constraints.append(mu_var * Gr - Hr >> 0)
            prob = cp.Problem(cp.Minimize(mu_var), constraints)
            status = solve_cvxpy_sdp(prob)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and c11.value is not None:
                h11 = RingElem(ring, tuple(int(round(float(x))) for x in c11.value), 1)
                h12 = RingElem(ring, tuple(int(round(float(x))) for x in c12.value), 1)
                h22 = RingElem(ring, tuple(int(round(float(x))) for x in c22.value), 1)
                consider_h([[h11, h12], [h12, h22]], f"direct_sdp_tau={tau:.2g}")
        except Exception:
            continue

    # 3c. Dual-functional Sum-of-Squares LP/SDP + ceiling fallback (guaranteed lower bound!)
    if best_h_red is None or best_max_ratio > 6.0 * float(E_k):
        try:
            # Dual lattice (O_N^2, G_red^{-1})
            G_inv = ring_mat_inv(G_red)
            G_inv_z, G_inv_den = m_tr_matrix(G_inv)
            U_dual, _ = lll_reduce_gram(G_inv_z, G_inv_den, delta=0.99)
            psi_list: list[tuple[list[RingElem], np.ndarray]] = []
            for c in range(2 * N):
                col = [U_dual[r][c] for r in range(2 * N)]
                p0 = RingElem(ring, tuple(col[:N]), 1)
                p1 = RingElem(ring, tuple(col[N:]), 1)
                e0 = p0.embed()
                e1 = p1.embed()
                A_c = np.empty((N, 2, 2), dtype=np.float64)
                A_c[:, 0, 0] = e0 * e0
                A_c[:, 0, 1] = e0 * e1
                A_c[:, 1, 0] = e0 * e1
                A_c[:, 1, 1] = e1 * e1
                psi_list.append(([p0, p1], A_c))
            # Add standard basis vectors (1, 0), (0, 1)
            for p_vec in ([ring.one(), ring.zero()], [ring.zero(), ring.one()]):
                e0 = p_vec[0].embed()
                e1 = p_vec[1].embed()
                A_c = np.empty((N, 2, 2), dtype=np.float64)
                A_c[:, 0, 0] = e0 * e0
                A_c[:, 0, 1] = e0 * e1
                A_c[:, 1, 0] = e0 * e1
                A_c[:, 1, 1] = e1 * e1
                psi_list.append((p_vec, A_c))

            K = len(psi_list)
            w_var = cp.Variable(K, nonneg=True)
            mu_var = cp.Variable(nonneg=True)
            A_stack = np.stack([item[1] for item in psi_list], axis=0)  # (K, N, 2, 2)
            constraints = []
            for r_idx in range(N):
                Ar = A_stack[:, r_idx, :, :].reshape(K, 4).T
                Hr = cp.reshape(Ar @ w_var, (2, 2), order="C")
                constraints.append(Hr - (1.0 / 3.0) * G_emb[r_idx] >> 0)
                constraints.append(mu_var * G_emb[r_idx] - Hr >> 0)
            prob = cp.Problem(cp.Minimize(mu_var), constraints)
            status = solve_cvxpy_sdp(prob)
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w_var.value is not None:
                w_opt = np.maximum(w_var.value, 0.0)
                for mode in ("ceil", "round"):
                    w_int = np.where(w_opt > 1e-4, np.ceil(w_opt), 0).astype(int) if mode == "ceil" else np.rint(w_opt).astype(int)
                    h00 = ring.zero()
                    h01 = ring.zero()
                    h11 = ring.zero()
                    for k_idx in np.nonzero(w_int > 0)[0]:
                        wk = int(w_int[k_idx])
                        p0, p1 = psi_list[k_idx][0]
                        h00 = h00 + wk * (p0 * p0)
                        h01 = h01 + wk * (p0 * p1)
                        h11 = h11 + wk * (p1 * p1)
                    consider_h([[h00, h01], [h01, h11]], f"direct_sos_{mode}")
        except Exception:
            pass

    # 3d. Fast greedy coordinate-descent polish on the 3N Chebyshev integer coords!
    if best_h_red is not None and best_h_emb is not None:
        cur_h = [row[:] for row in best_h_red]
        cur_emb = best_h_emb.copy()
        cur_max = best_max_ratio
        for _pass in range(3):
            improved = False
            for comp in ((0, 0), (1, 1), (0, 1)):
                i, j = comp
                for l in range(N):
                    wl = W[:, l]
                    for step in (-1, 1):
                        cand_emb = cur_emb.copy()
                        cand_emb[:, i, j] += step * wl
                        if i != j:
                            cand_emb[:, j, i] += step * wl
                        min_r, max_r = _eval_form_ratio_2x2(cand_emb, G_emb)
                        if min_r >= (1.0 / 3.0) + 1e-4 and max_r < cur_max - 1e-6:
                            cur_max = max_r
                            cur_emb = cand_emb
                            d_el = step * ring.theta(l)
                            cur_h[i][j] = cur_h[i][j] + d_el
                            if i != j:
                                cur_h[j][i] = cur_h[j][i] + d_el
                            improved = True
                            break
            if not improved:
                break
        if cur_max < best_max_ratio:
            best_h_red = cur_h
            best_max_ratio = cur_max
            best_submethod += "+polish"

    assert best_h_red is not None, "Direct RankTwo_N failed to produce a form"

    # Transform back to original basis: h = U_inv^T * h_red * U_inv
    U_inv_T = ring_mat_transpose(U_inv)
    h_orig = ring_mat_mul(U_inv_T, ring_mat_mul(best_h_red, U_inv))
    alpha_exact = _certify_rank_two_alpha(G, h_orig, E_k)

    # If rounding precision was too tight near 1/3, nudge by +I_2 in reduced basis and re-verify
    if alpha_exact is None:
        one_el = ring.one()
        for bump in (1, 2, 4):
            b_el = ring.from_int(bump)
            h_bumped_red = [
                [best_h_red[0][0] + b_el, best_h_red[0][1]],
                [best_h_red[1][0], best_h_red[1][1] + b_el],
            ]
            h_orig = ring_mat_mul(U_inv_T, ring_mat_mul(h_bumped_red, U_inv))
            alpha_exact = _certify_rank_two_alpha(G, h_orig, E_k)
            if alpha_exact is not None:
                break

    res = RankTwoResult(
        kind="form",
        submodule=None,
        form=h_orig,
        alpha_emp=alpha_exact,
        verified=False,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        method=best_submethod,
    )
    res.verified = verify_rank_two_output(ring, G, E_k, res)
    return res


# ---------------------------------------------------------------------------
# Tower-Recursive RankTwo_N Baseline (Scalar Restriction + Lifting)
# ---------------------------------------------------------------------------

def _z_coords_restricted_to_orig(
    ring: RealCyclotomicRing,
    z_vec_half: list[int],
) -> list[RingElem]:
    """Convert Z-vector in Res(O_N^2) (basis e0, t1*e0, e1, t1*e1 over O_{N/2}) to O_N^2."""
    N = ring.N
    Nh = N // 2
    half_ring = RealCyclotomicRing.get(Nh)
    t1 = ring.theta(1)
    # 4 O_{N/2}-coords, each of length Nh
    comps = [
        ring.lift_from_half(RingElem(half_ring, tuple(z_vec_half[a * Nh : (a + 1) * Nh]), 1))
        for a in range(4)
    ]
    return [comps[0] + t1 * comps[1], comps[2] + t1 * comps[3]]


def _lift_submodule_lemma_23_2(
    lat: FreeONLattice,
    W_res: SaturatedSubmodule,
) -> list[SaturatedSubmodule]:
    """Lift an O_{N/2}-submodule W' < Res(Pi) (rank 1, 2, or 3) to rank-1 O_N-submodules of Pi.

    Constructs exact O_N-invariant candidates:
      - W'_+ = sat(W' + theta_1 W') (when rank(W') in {1, 2})
      - W'_- = sat(W' cap theta_1^{-1} W') (when rank(W') in {2, 3})
      - Individual short basis vectors of W' saturated over O_N.
    """
    ring = lat.ring
    N = ring.N
    Nh = N // 2
    B_z = W_res.z_basis_list()  # shape (2N, g' * Nh)
    if not B_z or not B_z[0]:
        return []
    ncols = len(B_z[0])
    # Convert each Z-basis column of W_res into a vector in O_N^2
    on_gens = [
        _z_coords_restricted_to_orig(ring, [B_z[r][c] for r in range(2 * N)])
        for c in range(ncols)
    ]

    cands: list[SaturatedSubmodule] = []
    seen: set[tuple[tuple[Fraction, ...], ...]] = set()

    def try_add(vecs: list[list[RingElem]]) -> None:
        if not vecs:
            return
        sub = lat.submodule_from_on_vectors(vecs)
        if sub.rank == 1 and sub.canonical_key not in seen:
            seen.add(sub.canonical_key)
            cands.append(sub)

    # W'_+ = sat(E_N * W'): rank 1 over O_N whenever W' has rank 1 (or is O_N-invariant of rank 2)
    try_add(on_gens)

    # Individual generators (catches rank-2 non-O_N-invariant W' containing a good direction)
    for g_vec in on_gens[: min(4, len(on_gens))]:
        try_add([g_vec])

    # W'_- = W' cap theta_1^{-1} W' when rank(W') >= 2:
    # A vector x = B_z * c lies in W' cap theta_1^{-1} W' iff theta_1 * (B_z * c) in col(B_z)
    if W_res.rank >= 2:
        t1 = ring.theta(1)
        # Map on_gens back to standard Z^{2N} coords of Pi (e_0, e_1)
        orig_cols: list[list[int]] = []
        t1_cols: list[list[int]] = []
        for v in on_gens:
            col = list(v[0].nums) + list(v[1].nums)
            v_t1 = [t1 * v[0], t1 * v[1]]
            col_t1 = list(v_t1[0].nums) + list(v_t1[1].nums)
            orig_cols.append(col)
            t1_cols.append(col_t1)
        # Solve [orig_cols | -t1_cols] * [a; b] = 0 over Q to find b in W' with t1 * b in W'
        from sympy import QQ
        from sympy.polys.matrices import DomainMatrix

        M_rows = [
            [QQ(orig_cols[c][r]) for c in range(ncols)]
            + [QQ(-t1_cols[c][r]) for c in range(ncols)]
            for r in range(2 * N)
        ]
        ns = DomainMatrix.from_list(M_rows, QQ).nullspace().to_list()
        if ns:
            inter_vecs: list[list[RingElem]] = []
            for row in ns:
                b_coeffs = [Fraction(int(x.numerator), int(x.denominator)) for x in row[ncols:]]
                v_acc = [ring.zero(), ring.zero()]
                for coeff, gen in zip(b_coeffs, on_gens):
                    if coeff != 0:
                        v_acc[0] = v_acc[0] + coeff * gen[0]
                        v_acc[1] = v_acc[1] + coeff * gen[1]
                if not (v_acc[0].is_zero() and v_acc[1].is_zero()):
                    inter_vecs.append(v_acc)
            try_add(inter_vecs)

    return cands


def _projected_2x2_metric_over_on(
    ring: RealCyclotomicRing,
    H: list[list[RingElem]],
    idx: int,
) -> list[list[RingElem]]:
    """Exact 2x2 projected metric on adjacent pair (idx, idx+1) modulo span(0..idx-1) over E_N."""
    if idx == 0:
        return [[H[0][0], H[0][1]], [H[1][0], H[1][1]]]
    # Schur complement of H[0:idx, 0:idx] inside H[0:idx+2, 0:idx+2]
    A = [[H[r][c] for c in range(idx)] for r in range(idx)]
    B = [[H[r][idx + c] for c in range(2)] for r in range(idx)]
    C = [[H[idx + r][idx + c] for c in range(2)] for r in range(2)]
    A_inv = ring_mat_inv(A)
    BT = ring_mat_transpose(B)
    schur = ring_mat_sub(C, ring_mat_mul(BT, ring_mat_mul(A_inv, B)))
    # Symmetrize exact rounding-free
    s01 = Fraction(1, 2) * (schur[0][1] + schur[1][0])
    return [[schur[0][0], s01], [s01, schur[1][1]]]


def tower_rank_two(
    ring: RealCyclotomicRing,
    G: list[list[RingElem]],
    E_kappa: Fraction = Fraction(4),
    deadline: float | None = None,
) -> RankTwoResult:
    """Tower-Recursive RankTwo_N baseline via scalar restriction O_N -> O_{N/2} -> ... -> Z.

    At N = 1: exact Gauss reduction.
    At N >= 2:
      1. Restricts scalars to rank-4 lattice Res(Pi) over O_{N/2}.
      2. Performs flag reduction on Res(Pi) using genuine recursive calls to tower_rank_two(N/2)
         on adjacent rank-2 subquotients, lifting any destabilizing submodule via Lemma 23.2.
      3. Runs Track B's low-m (m=1) solver on Res(Pi) to extract any remaining destabilizer
         (lifted via Lemma 23.2) OR synthesize a verified O_{N/2}-valued form F' on Res(Pi).
      4. Lifts F' back to O_N via the exact 4 / theta_1^2 formula (8 c_1 g <= F <= 8 c_2 g)
         and verifies in 100% exact rational arithmetic.
    """
    t0 = time.perf_counter()
    N = ring.N
    E_k = Fraction(E_kappa)
    if deadline is not None and time.perf_counter() > deadline:
        return RankTwoResult("timeout", None, None, None, False, 0.0, "tower_timeout", 0)

    if N == 1:
        res = gauss_rank_two_n1(G, E_k)
        res.method = "tower_base_n1"
        return res

    lat = FreeONLattice(ring, G, verify=False)
    r_lat = lat.r_value()
    E_k_2N = E_k ** (2 * N)

    # Step 1: Exact scalar restriction Res(Pi) of rank 4 over O_{N/2}
    res_lat = lat.restrict_scalars()
    half_ring = res_lat.ring
    rec_calls = 0

    # Pre-size-reduce Res(Pi) basis over GL_4(O_{N/2}) so subquotients are well-conditioned
    P_res, P_res_inv, H_res = on_lll_reduce(half_ring, res_lat.metric, delta=0.95, max_steps=20)
    res_red_lat = FreeONLattice(half_ring, H_res, verify=False)

    # Helper: map a submodule in res_red_lat back to res_lat and lift via Lemma 23.2 to Pi
    def try_lift_from_red_res(W_red: SaturatedSubmodule) -> SaturatedSubmodule | None:
        # Map Z-basis of W_red (in res_red_lat coords) back via P_res into res_lat coords
        Nh = half_ring.N
        B_red = W_red.z_basis_list()
        ncols = len(B_red[0])
        res_on_vecs: list[list[RingElem]] = []
        for c in range(ncols):
            v_red = [
                RingElem(half_ring, tuple(B_red[a * Nh + j][c] for j in range(Nh)), 1)
                for a in range(4)
            ]
            # v_orig = P_res * v_red
            v_orig = [half_ring.zero() for _ in range(4)]
            for r_i in range(4):
                acc = half_ring.zero()
                for k_i in range(4):
                    if not P_res[r_i][k_i].is_zero() and not v_red[k_i].is_zero():
                        acc = acc + P_res[r_i][k_i] * v_red[k_i]
                v_orig[r_i] = acc
            res_on_vecs.append(v_orig)
        W_orig_res = res_lat.submodule_from_on_vectors(res_on_vecs)
        for cand in _lift_submodule_lemma_23_2(lat, W_orig_res):
            if (cand.r_value ** 2) * E_k_2N < r_lat:
                return cand
        return None

    # Step 2: Genuine recursive calls to tower_rank_two(N // 2) on the 3 adjacent rank-2 subquotients
    sub_alphas: list[Fraction] = []
    for idx in (0, 1, 2):
        if deadline is not None and time.perf_counter() > deadline:
            return RankTwoResult(
                "timeout", None, None, None, False,
                (time.perf_counter() - t0) * 1000.0, "tower_timeout", rec_calls,
            )
        G_sub = _projected_2x2_metric_over_on(half_ring, H_res, idx)
        rec_calls += 1
        sub_res = tower_rank_two(half_ring, G_sub, E_k, deadline=deadline)
        rec_calls += sub_res.recursive_calls
        if sub_res.kind == "timeout":
            return RankTwoResult(
                "timeout", None, None, None, False,
                (time.perf_counter() - t0) * 1000.0, "tower_timeout", rec_calls,
            )
        if sub_res.kind == "submodule" and sub_res.submodule is not None:
            # Pull back rank-1 submodule of subquotient (idx, idx+1) to rank-(idx+1) submodule of res_red_lat
            Nh = half_ring.N
            sub_B = sub_res.submodule.z_basis_list()  # (2*Nh) x Nh
            pull_vecs: list[list[RingElem]] = []
            # Include basis vectors 0..idx-1
            for b_i in range(idx):
                e_b = [half_ring.one() if a == b_i else half_ring.zero() for a in range(4)]
                pull_vecs.append(e_b)
            # Include first generator of sub_res in slots (idx, idx+1)
            v_q = [half_ring.zero() for _ in range(4)]
            v_q[idx] = RingElem(half_ring, tuple(sub_B[j][0] for j in range(Nh)), 1)
            v_q[idx + 1] = RingElem(half_ring, tuple(sub_B[Nh + j][0] for j in range(Nh)), 1)
            pull_vecs.append(v_q)
            W_red = res_red_lat.submodule_from_on_vectors(pull_vecs)
            lifted = try_lift_from_red_res(W_red)
            if lifted is not None:
                res = RankTwoResult(
                    "submodule", lifted, None, None, False,
                    (time.perf_counter() - t0) * 1000.0, f"tower_rec_N={N}", rec_calls,
                )
                res.verified = verify_rank_two_output(ring, G, E_k, res)
                return res
        elif sub_res.kind == "form" and sub_res.alpha_emp is not None:
            sub_alphas.append(sub_res.alpha_emp)

    # Step 3: Track B low-m (m=1) solver on rank-4 Res(Pi) over O_{N/2}
    # 3a. Destabilizer search on L_{1,1}(Res) and L_{1,2}(Res) via Engine B2
    for g_try in (1, 2):
        if deadline is not None and time.perf_counter() > deadline:
            return RankTwoResult(
                "timeout", None, None, None, False,
                (time.perf_counter() - t0) * 1000.0, "tower_timeout", rec_calls,
            )
        rem_time = 10.0 if deadline is None else max(0.5, deadline - time.perf_counter())
        destab = discover_destabilizer_plucker(
            res_red_lat, g=g_try, m=1, max_shaping_rounds=2, use_moment_sdp=(g_try == 2),
            time_budget_s=min(rem_time, 6.0),
        )
        if destab.found and destab.submodule is not None:
            lifted = try_lift_from_red_res(destab.submodule)
            if lifted is not None:
                res = RankTwoResult(
                    "submodule", lifted, None, None, False,
                    (time.perf_counter() - t0) * 1000.0, f"tower_trackB_g{g_try}", rec_calls,
                )
                res.verified = verify_rank_two_output(ring, G, E_k, res)
                return res

    # Also check shortest vectors of res_red_lat directly (in case W' didn't destabilize res_red_lat
    # due to the -(ln 2)/(2N) restriction slope shift, yet still lifts to deg > kappa in Pi!)
    G_res_z, G_res_den = res_red_lat.z_gram()
    U_rz, G_rz = lll_reduce_gram(G_res_z, G_res_den, delta=0.99)
    order_rz = sorted(range(2 * N), key=lambda c: G_rz[c][c])
    Nh = half_ring.N
    for c in order_rz[: min(6, 2 * N)]:
        col = [U_rz[r][c] for r in range(2 * N)]
        v_red = [RingElem(half_ring, tuple(col[a * Nh : (a + 1) * Nh]), 1) for a in range(4)]
        W_red = res_red_lat.submodule_from_on_vectors([v_red])
        lifted = try_lift_from_red_res(W_red)
        if lifted is not None:
            res = RankTwoResult(
                "submodule", lifted, None, None, False,
                (time.perf_counter() - t0) * 1000.0, f"tower_res_lift_N={N}", rec_calls,
            )
            res.verified = verify_rank_two_output(ring, G, E_k, res)
            return res

    # 3b. Synthesize O_{N/2}-valued form F' on Res(Pi) via Track B Engine B1 (m=1, g=1)
    if deadline is not None and time.perf_counter() > deadline:
        return RankTwoResult(
            "timeout", None, None, None, False,
            (time.perf_counter() - t0) * 1000.0, "tower_timeout", rec_calls,
        )
    wm1 = WeylModule(res_red_lat, g=1, m=1)
    form_res = synthesize_form_for_weyl(wm1, use_sdp=True, use_sos=True)
    if form_res.phi_g is None:
        return RankTwoResult(
            "timeout", None, None, None, False,
            (time.perf_counter() - t0) * 1000.0, "tower_form_failed", rec_calls,
        )

    # Map F'_red back to original Res(Pi) basis: F' = P_res_inv^T * F'_red * P_res_inv
    P_res_inv_T = ring_mat_transpose(P_res_inv)
    F_prime = ring_mat_mul(P_res_inv_T, ring_mat_mul(form_res.phi_g, P_res_inv))

    # Scale F' by minimal positive integer k so that 8 * c_1 >= 1/3 (i.e. c_1 >= 1/24)
    # Note: F_lifted = (4 / theta_1^2) (...) satisfies 8 c_1 G <= F_lifted <= 8 c_2 G!
    F_prime_emb = ring_mat_embed(F_prime)
    h_prime_emb = ring_mat_embed(res_lat.metric)
    min_c1 = float("inf")
    for r_idx in range(half_ring.N):
        L = np.linalg.cholesky(0.5 * (h_prime_emb[r_idx] + h_prime_emb[r_idx].T))
        L_inv = np.linalg.inv(L)
        M = L_inv @ (0.5 * (F_prime_emb[r_idx] + F_prime_emb[r_idx].T)) @ L_inv.T
        lam = float(np.linalg.eigvalsh(0.5 * (M + M.T))[0])
        if lam < min_c1:
            min_c1 = lam
    scale_int = 1
    if min_c1 < (1.0 / 24.0) + 1e-6:
        scale_int = max(1, int(math.ceil((1.0 / 24.0 + 1e-4) / max(min_c1, 1e-12))))
    if scale_int > 1:
        F_prime = ring_mat_scale(scale_int, F_prime)

    # Step 4: Exact form lift F = (4 / theta_1^2) (...) from Res(Pi) back to Pi!
    F_lifted = lat.lift_form_from_restricted(F_prime)
    alpha_exact = _certify_rank_two_alpha(G, F_lifted, E_k)
    if alpha_exact is None:
        # Bump scale_int once if rounding was borderline at 1/24
        F_lifted = ring_mat_scale(2, F_lifted)
        alpha_exact = _certify_rank_two_alpha(G, F_lifted, E_k)

    res = RankTwoResult(
        kind="form",
        submodule=None,
        form=F_lifted,
        alpha_emp=alpha_exact,
        verified=False,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        method=f"tower_lift_N={N}",
        recursive_calls=rec_calls,
    )
    res.verified = verify_rank_two_output(ring, G, E_k, res)
    return res
