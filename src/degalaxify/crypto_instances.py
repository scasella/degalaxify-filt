"""Cryptographic module-lattice generators (NTRU & Kannan-embedded Ring-LWE / Ideal-BDD)
and exact Euclidean LLL / BKZ-10 baseline evaluators.

All lattices are over R = Z[x]/(x^n + 1) (n = 2N >= 2) and mapped exactly to free
O_N-lattices of rank delta = 2k via the canonical R-to-O_N embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import time
from typing import Sequence

import numpy as np

from .lattice import (
    FreeONLattice,
    SaturatedSubmodule,
    compare_slopes_exact,
    from_cyclotomic_module,
    r_basis_to_on_z_matrix,
    r_mul_poly,
    r_mul_zeta,
    z_basis_from_cyclotomic_module,
)
from .lll_bkz import bkz_reduce_basis, lll_reduce_basis
from .ring import RealCyclotomicRing, RingElem, _exact_solve_int


# ---------------------------------------------------------------------------
# Exact Arithmetic in R_q = F_q[x]/(x^n + 1)
# ---------------------------------------------------------------------------

def _poly_trim(p: list[int]) -> list[int]:
    out = p[:]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_mod_divmod(a: list[int], b: list[int], q: int) -> tuple[list[int], list[int]]:
    a = _poly_trim([x % q for x in a])
    b = _poly_trim([x % q for x in b])
    if b == [0]:
        raise ZeroDivisionError("Polynomial division by zero mod q")
    deg_b = len(b) - 1
    inv_lb = pow(b[-1], q - 2, q)
    rem = a[:]
    if len(rem) - 1 < deg_b:
        return [0], rem
    quot = [0] * (len(rem) - deg_b)
    while len(rem) - 1 >= deg_b and rem != [0]:
        deg_r = len(rem) - 1
        shift = deg_r - deg_b
        coeff = (rem[-1] * inv_lb) % q
        quot[shift] = coeff
        for i in range(deg_b + 1):
            rem[shift + i] = (rem[shift + i] - coeff * b[i]) % q
        rem = _poly_trim(rem)
    return _poly_trim(quot), rem


def _poly_mod_mul(a: list[int], b: list[int], q: int) -> list[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] = (res[i + j] + ai * bj) % q
    return _poly_trim(res)


def _poly_mod_sub(a: list[int], b: list[int], q: int) -> list[int]:
    L = max(len(a), len(b))
    res = [0] * L
    for i in range(L):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        res[i] = (va - vb) % q
    return _poly_trim(res)


def poly_inv_mod_cyclotomic(f: Sequence[int], q: int) -> list[int] | None:
    """Exact inverse of f in F_q[x]/(x^n + 1) via polynomial extended GCD. Returns None if non-unit."""
    n = len(f)
    mod_poly = [1] + [0] * (n - 1) + [1]  # x^n + 1
    r0 = mod_poly
    r1 = _poly_trim([x % q for x in f])
    s0 = [0]
    s1 = [1]
    while r1 != [0]:
        quo, rem = _poly_mod_divmod(r0, r1, q)
        r0, r1 = r1, rem
        s0, s1 = s1, _poly_mod_sub(s0, _poly_mod_mul(quo, s1, q), q)
    if len(r0) != 1 or r0[0] == 0:
        return None
    inv_const = pow(r0[0], q - 2, q)
    inv_poly = [(c * inv_const) % q for c in s0]
    # Reduce mod x^n + 1 and pad to length n
    _, inv_red = _poly_mod_divmod(inv_poly, mod_poly, q)
    out = [0] * n
    for i, c in enumerate(inv_red):
        out[i] = c % q
    return out


def center_mod_q(poly: Sequence[int], q: int) -> list[int]:
    half = q // 2
    out = []
    for c in poly:
        v = c % q
        if v > half:
            v -= q
        out.append(v)
    return out


def r_poly_to_on_pair(n: int, poly: Sequence[int]) -> tuple[RingElem, RingElem]:
    """Convert polynomial in R = Z[x]/(x^n+1) into exact (c0, c1) in O_N^2 with poly = c0 + c1 * zeta."""
    N = n // 2
    ring = RealCyclotomicRing.get(N)
    T_R = r_basis_to_on_z_matrix(n)
    x_nums, x_den = _exact_solve_int(T_R, [int(v) for v in poly])
    assert x_den == 1, "R-to-O_N basis matrix must be unimodular over Z"
    c0 = RingElem(ring, tuple(x_nums[:N]), 1)
    c1 = RingElem(ring, tuple(x_nums[N:]), 1)
    return c0, c1


def r_coords_to_on_vec(n: int, r_coords: Sequence[Sequence[int]]) -> list[RingElem]:
    """Convert k-vector of R-polynomials (module coordinates in R^k) to 2k-vector in O_N^(2k)."""
    out: list[RingElem] = []
    for poly in r_coords:
        c0, c1 = r_poly_to_on_pair(n, poly)
        out.append(c0)
        out.append(c1)
    return out


# ---------------------------------------------------------------------------
# Crypto Instance Dataclass & Generators
# ---------------------------------------------------------------------------

@dataclass
class CryptoLatticeInstance:
    kind: str  # "ntru_planted", "ntru_random", "kannan_bdd", "kannan_rlwe"
    n: int
    N: int
    k: int  # rank over R
    delta: int  # rank over O_N (= 2k)
    q: int
    seed: int
    lattice: FreeONLattice
    basis_R: list[list[list[int]]]
    z_basis: list[list[int]]  # (m*n) x (k*n) integer matrix (columns = Z-basis)
    target_rho: float | None
    actual_rho: float | None
    planted_vec_R: list[list[int]] | None  # planted short vector in ambient R^m
    planted_submodule: SaturatedSubmodule | None
    planted_norm: float | None


def _sample_poly_vec_with_norm(
    rng: np.random.Generator,
    n: int,
    num_polys: int,
    target_norm_sq: float,
) -> list[list[int]]:
    """Sample num_polys polynomials of degree < n with total L2 norm squared near target_norm_sq."""
    dim = num_polys * n
    sigma = math.sqrt(max(target_norm_sq, float(dim)) / float(dim))
    vec = [int(round(float(x))) for x in rng.normal(0.0, sigma, size=dim)]
    if all(v == 0 for v in vec):
        vec[0] = 1
    # Adjust coordinates greedily to hit target_norm_sq within ~1%
    cur_sq = sum(v * v for v in vec)
    for _ in range(4 * dim):
        if abs(cur_sq - target_norm_sq) <= max(2.0, 0.015 * target_norm_sq):
            break
        idx = int(rng.integers(0, dim))
        v = vec[idx]
        if cur_sq < target_norm_sq:
            step = 1 if v >= 0 else -1
            if v == 0:
                step = 1 if int(rng.integers(0, 2)) == 0 else -1
        else:
            if v == 0:
                continue
            step = -1 if v > 0 else 1
        new_v = v + step
        new_sq = cur_sq - v * v + new_v * new_v
        if abs(new_sq - target_norm_sq) < abs(cur_sq - target_norm_sq):
            vec[idx] = new_v
            cur_sq = new_sq
    return [vec[p * n : (p + 1) * n] for p in range(num_polys)]


def generate_ntru_random(n: int, q: int = 257, seed: int = 0) -> CryptoLatticeInstance:
    """Generate a random (typically semistable) NTRU lattice M_h = R(1, h) + R(0, q)."""
    rng = np.random.default_rng(seed)
    h_poly = center_mod_q([int(x) for x in rng.integers(0, q, size=n)], q)
    one_r = [1] + [0] * (n - 1)
    zero_r = [0] * n
    q_r = [q] + [0] * (n - 1)
    basis_R = [[one_r, h_poly], [zero_r, q_r]]
    lattice = from_cyclotomic_module(n, basis_R, verify=True)
    z_basis = z_basis_from_cyclotomic_module(n, basis_R)
    return CryptoLatticeInstance(
        kind="ntru_random",
        n=n,
        N=n // 2,
        k=2,
        delta=4,
        q=q,
        seed=seed,
        lattice=lattice,
        basis_R=basis_R,
        z_basis=z_basis,
        target_rho=None,
        actual_rho=None,
        planted_vec_R=None,
        planted_submodule=None,
        planted_norm=None,
    )


def generate_ntru_planted(
    n: int,
    q: int = 3329,
    target_rho: float = 0.55,
    seed: int = 0,
) -> CryptoLatticeInstance:
    """Generate an NTRU lattice M_h with planted key (f, g) of norm ratio ||(f,g)|| / sqrt(q) ~= target_rho.

    For target_rho < 1, nd(L) <= ||(f, g)|| < sqrt(q) = nd(M_h), guaranteeing 0 < L < M_h
    is the unique canonical filtration over both R and O_N.
    """
    rng = np.random.default_rng(seed)
    target_sq = (target_rho ** 2) * float(q)
    one_r = [1] + [0] * (n - 1)
    zero_r = [0] * n
    q_r = [q] + [0] * (n - 1)

    for attempt in range(200):
        f_poly, g_poly = _sample_poly_vec_with_norm(rng, n, 2, target_sq)
        if all(x == 0 for x in f_poly) or all(x == 0 for x in g_poly):
            continue
        f_inv = poly_inv_mod_cyclotomic(f_poly, q)
        if f_inv is None:
            continue
        # Public key h = g * f^{-1} mod q, centered
        h_raw = r_mul_poly(g_poly, f_inv)
        h_poly = center_mod_q(h_raw, q)
        basis_R = [[one_r, h_poly], [zero_r, q_r]]
        lattice = from_cyclotomic_module(n, basis_R, verify=False)

        # Express (f, g) = f * (1, h) - k * (0, q) where k = (f*h - g) / q in R
        fh = r_mul_poly(f_poly, h_poly)
        diff = [a - b for a, b in zip(fh, g_poly)]
        assert all(d % q == 0 for d in diff), "NTRU relation f*h == g mod q failed"
        k_poly = [-(d // q) for d in diff]  # so f*(1, h) + k_poly*(0, q) = (f, g)

        # Build planted rank-2 O_N-submodule L = M_h cap K(f, g)
        v_on = r_coords_to_on_vec(n, [f_poly, k_poly])
        zv_on = r_coords_to_on_vec(n, [r_mul_zeta(f_poly), r_mul_zeta(k_poly)])
        L_sub = lattice.submodule_from_on_vectors([v_on, zv_on])
        if L_sub.rank != 2:
            continue
        # Verify strictly destabilizing when target_rho < 1
        if target_rho < 1.0 and compare_slopes_exact(L_sub.r_value, 2, lattice.r_value(), 4) <= 0:
            continue

        norm_fg = math.sqrt(sum(x * x for x in f_poly) + sum(x * x for x in g_poly))
        actual_rho = norm_fg / math.sqrt(float(q))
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
            planted_submodule=L_sub,
            planted_norm=norm_fg,
        )

    raise RuntimeError(f"Failed to sample valid planted NTRU instance for n={n}, q={q}, rho={target_rho}")


def generate_kannan_ideal_bdd(
    n: int,
    q_scale: int = 257,
    error_ratio: float = 0.30,
    seed: int = 0,
) -> CryptoLatticeInstance:
    """Generate a rank-2 over R (delta=4 over O_N) Kannan-embedded Ideal-BDD instance.

    Ideal I = R * alpha <= R with nd(I) ~= q_scale, target t = alpha*s + e with ||e|| < (1/2) nd(I).
    Kannan lattice U = R(alpha, 0) + R(t, M) <= R^2, planted vector (e, M).
    """
    rng = np.random.default_rng(seed)
    zero_r = [0] * n

    for _ in range(100):
        # Sample invertible-like alpha in R with coefficients around q_scale / sqrt(n)
        sig_a = max(2.0, float(q_scale) / math.sqrt(float(n)))
        alpha = [int(round(float(x))) for x in rng.normal(0.0, sig_a, size=n)]
        if all(x == 0 for x in alpha):
            alpha[0] = q_scale
        # Compute exact nd(I) via rank-1 R-lattice
        I_lat = from_cyclotomic_module(n, [[alpha]], verify=False)
        try:
            r_I = I_lat.r_value()
        except ZeroDivisionError:
            continue
        if r_I <= 0:
            continue
        nd_I = I_lat.normalized_covolume()
        if nd_I < 10.0:
            continue

        # Sample secret s in R and short error e with ||e|| ~= error_ratio * nd_I
        s_poly = [int(x) for x in rng.integers(-3, 4, size=n)]
        target_e_sq = (error_ratio * nd_I) ** 2
        e_poly = _sample_poly_vec_with_norm(rng, n, 1, target_e_sq)[0]
        norm_e = math.sqrt(sum(x * x for x in e_poly))
        if norm_e >= 0.49 * nd_I or norm_e < 1.0:
            continue

        as_poly = r_mul_poly(alpha, s_poly)
        t_poly = [a + b for a, b in zip(as_poly, e_poly)]
        M = max(1, int(round(norm_e)))
        M_r = [M] + [0] * (n - 1)

        basis_R = [[alpha, zero_r], [t_poly, M_r]]
        lattice = from_cyclotomic_module(n, basis_R, verify=False)

        # Planted vector (e, M) = (-s)*(alpha, 0) + 1*(t, M)
        neg_s = [-x for x in s_poly]
        one_r = [1] + [0] * (n - 1)
        v_on = r_coords_to_on_vec(n, [neg_s, one_r])
        zv_on = r_coords_to_on_vec(n, [r_mul_zeta(neg_s), r_mul_zeta(one_r)])
        L_sub = lattice.submodule_from_on_vectors([v_on, zv_on])
        if L_sub.rank != 2 or compare_slopes_exact(L_sub.r_value, 2, lattice.r_value(), 4) <= 0:
            continue

        planted_norm = math.sqrt(norm_e ** 2 + M * M)
        z_basis = z_basis_from_cyclotomic_module(n, basis_R)
        return CryptoLatticeInstance(
            kind="kannan_bdd",
            n=n,
            N=n // 2,
            k=2,
            delta=4,
            q=q_scale,
            seed=seed,
            lattice=lattice,
            basis_R=basis_R,
            z_basis=z_basis,
            target_rho=error_ratio,
            actual_rho=norm_e / nd_I,
            planted_vec_R=[e_poly, M_r],
            planted_submodule=L_sub,
            planted_norm=planted_norm,
        )

    raise RuntimeError(f"Failed to generate Kannan Ideal-BDD instance for n={n}")


def generate_kannan_rlwe(
    n: int,
    q: int = 3329,
    error_ratio: float = 0.30,
    seed: int = 0,
) -> CryptoLatticeInstance:
    """Generate a rank-3 over R (delta=6 over O_N) Kannan-embedded Ring-LWE instance.

    Ring-LWE sample b = a*s + e mod q with ||(s, e)|| ~= error_ratio * sqrt(q) < (1/2) sqrt(q).
    Kannan lattice U = R(1, a, 0) + R(0, q, 0) + R(0, b, M) <= R^3, planted vector (-s, e, M).
    """
    rng = np.random.default_rng(seed)
    one_r = [1] + [0] * (n - 1)
    zero_r = [0] * n
    q_r = [q] + [0] * (n - 1)

    for _ in range(100):
        a_poly = center_mod_q([int(x) for x in rng.integers(0, q, size=n)], q)
        target_se_sq = (error_ratio ** 2) * float(q)
        s_poly, e_poly = _sample_poly_vec_with_norm(rng, n, 2, target_se_sq)
        norm_se = math.sqrt(sum(x * x for x in s_poly) + sum(x * x for x in e_poly))
        if norm_se >= 0.49 * math.sqrt(float(q)) or norm_se < 1.0:
            continue

        as_plus_e = [x + y for x, y in zip(r_mul_poly(a_poly, s_poly), e_poly)]
        b_poly = center_mod_q(as_plus_e, q)
        diff = [x - y for x, y in zip(as_plus_e, b_poly)]
        assert all(d % q == 0 for d in diff)
        k_poly = [d // q for d in diff]  # (-s)*(1,a,0) + k*(0,q,0) + 1*(0,b,M) = (-s, e, M)

        M = max(1, int(round(norm_se / math.sqrt(2.0))))
        M_r = [M] + [0] * (n - 1)

        basis_R = [
            [one_r, a_poly, zero_r],
            [zero_r, q_r, zero_r],
            [zero_r, b_poly, M_r],
        ]
        lattice = from_cyclotomic_module(n, basis_R, verify=False)

        neg_s = [-x for x in s_poly]
        v_on = r_coords_to_on_vec(n, [neg_s, k_poly, one_r])
        zv_on = r_coords_to_on_vec(n, [r_mul_zeta(neg_s), r_mul_zeta(k_poly), r_mul_zeta(one_r)])
        L_sub = lattice.submodule_from_on_vectors([v_on, zv_on])
        if L_sub.rank != 2 or compare_slopes_exact(L_sub.r_value, 2, lattice.r_value(), 6) <= 0:
            continue

        planted_norm = math.sqrt(norm_se ** 2 + M * M)
        z_basis = z_basis_from_cyclotomic_module(n, basis_R)
        return CryptoLatticeInstance(
            kind="kannan_rlwe",
            n=n,
            N=n // 2,
            k=3,
            delta=6,
            q=q,
            seed=seed,
            lattice=lattice,
            basis_R=basis_R,
            z_basis=z_basis,
            target_rho=error_ratio,
            actual_rho=norm_se / math.sqrt(float(q)),
            planted_vec_R=[neg_s, e_poly, M_r],
            planted_submodule=L_sub,
            planted_norm=planted_norm,
        )

    raise RuntimeError(f"Failed to generate Kannan Ring-LWE instance for n={n}, q={q}")


# ---------------------------------------------------------------------------
# Exact Euclidean Baselines (LLL and BKZ-10 on kn-dimensional Z-lattice)
# ---------------------------------------------------------------------------

def _is_in_planted_r_span(inst: CryptoLatticeInstance, amb_vec: list[int]) -> bool:
    """Exact algebraic test whether nonzero ambient vector amb_vec in R^m lies in K * planted_vec_R."""
    if inst.planted_vec_R is None or all(x == 0 for x in amb_vec):
        return False
    n = inst.n
    m = len(inst.planted_vec_R)
    polys = [amb_vec[i * n : (i + 1) * n] for i in range(m)]
    pv = inst.planted_vec_R
    # Two vectors u, v in R^m are K-collinear iff u_i * v_j == u_j * v_i in R for all i < j
    for i in range(m):
        for j in range(i + 1, m):
            lhs = r_mul_poly(polys[i], pv[j])
            rhs = r_mul_poly(polys[j], pv[i])
            if lhs != rhs:
                return False
    return True


@dataclass
class BaselineResult:
    method: str
    recovered: bool
    shortest_norm: float
    runtime_ms: float


def evaluate_euclidean_baseline(
    inst: CryptoLatticeInstance,
    method: str = "lll",
    bkz_block_size: int = 10,
    bkz_max_tours: int = 10,
) -> BaselineResult:
    """Run raw Euclidean LLL or BKZ-10 on the kn-dimensional Z-lattice and check exact planted recovery."""
    t0 = time.perf_counter()
    if method == "lll":
        B_red, _ = lll_reduce_basis(inst.z_basis, delta=0.99)
    elif method == "bkz10":
        B_red, _ = bkz_reduce_basis(inst.z_basis, block_size=bkz_block_size, max_tours=bkz_max_tours, delta=0.99)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    m_rows = len(B_red)
    d_cols = len(B_red[0])

    recovered = False
    shortest_sq = None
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
