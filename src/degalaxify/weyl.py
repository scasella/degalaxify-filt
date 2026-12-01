r"""Direct semistandard Young tableau construction of Weyl modules L_{m,g}(U),
exact induced metric T, Plucker flag-vanishing subspace S^2, and exact flag decoder decode_W.

Never materializes the ambient exterior tensor power (wedge^g U)^{\otimes m}; all
constructions operate directly in the tableau basis (y_Q) of dimension rk_{O_N} L_{m,g}(U).
"""

from __future__ import annotations

from functools import lru_cache
from fractions import Fraction
import itertools
import math
from typing import Sequence

import numpy as np
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from .lattice import FreeONLattice, SaturatedSubmodule
from .ring import (
    RealCyclotomicRing,
    RingElem,
    _bareiss_det_int,
    _gcd_list,
    ring_mat_det,
    ring_mat_embed,
)


def weyl_dimension(delta: int, g: int, m: int) -> int:
    """Exact rank rk L_{m,g}(U) via Weyl's dimension formula:
        prod_{1 <= a <= g < b <= delta} (m + b - a) / (b - a).
    """
    if g <= 0 or g >= delta or m < 0:
        raise ValueError(f"Invalid Weyl parameters: delta={delta}, g={g}, m={m}")
    num = 1
    den = 1
    for a in range(1, g + 1):
        for b in range(g + 1, delta + 1):
            num *= m + b - a
            den *= b - a
    assert num % den == 0
    return num // den


def enumerate_tableaux(delta: int, g: int, m: int) -> list[tuple[tuple[int, ...], ...]]:
    """Enumerate all semistandard Young tableaux Q = (A_1, ..., A_m) of rectangular shape m * omega_g.

    Convention (matching spec Section 3.4):
      - Each column A_i is a strictly increasing g-tuple in {0, ..., delta - 1}.
      - Columns ordered right-to-left: A_1 >= A_2 >= ... >= A_m elementwise
        (i.e. weakly increasing left-to-right across each row).
    """
    if m == 0:
        return [()]
    cols = list(itertools.combinations(range(delta), g))

    def le_col(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        return all(x <= y for x, y in zip(a, b))

    # Build adjacency: allowed next column A_{i+1} <= A_i
    n_cols = len(cols)
    allowed_next: list[list[int]] = [
        [j for j in range(n_cols) if le_col(cols[j], cols[i])]
        for i in range(n_cols)
    ]

    results: list[tuple[tuple[int, ...], ...]] = []

    def backtrack(path: list[int]) -> None:
        if len(path) == m:
            results.append(tuple(cols[idx] for idx in path))
            return
        last = path[-1]
        for nxt in allowed_next[last]:
            path.append(nxt)
            backtrack(path)
            path.pop()

    for i in range(n_cols):
        backtrack([i])

    expected = weyl_dimension(delta, g, m)
    assert len(results) == expected, f"Tableau count {len(results)} != Weyl dim {expected}"
    return results


def _minor_int(mat: list[list[int]], rows: tuple[int, ...], g: int) -> int:
    """Exact determinant of the g x g submatrix mat[rows, 0..g-1]."""
    if g == 1:
        return mat[rows[0]][0]
    if g == 2:
        r0, r1 = rows
        return mat[r0][0] * mat[r1][1] - mat[r0][1] * mat[r1][0]
    sub = [[mat[r][c] for c in range(g)] for r in rows]
    return _bareiss_det_int(sub)


def _flag_coords_int(
    gamma_cols: list[list[int]],
    g: int,
    tableaux: list[tuple[tuple[int, ...], ...]],
    g_subsets: list[tuple[int, ...]],
) -> list[int]:
    """Compute v(gamma)_Q = prod_{i=1}^m det(gamma_{A_i, [g]}) for all Q in tableaux."""
    minors = {A: _minor_int(gamma_cols, A, g) for A in g_subsets}
    out: list[int] = []
    for Q in tableaux:
        prod = 1
        for A in Q:
            prod *= minors[A]
            if prod == 0:
                break
        out.append(prod)
    return out


def _mod_rank_increment(basis_mod: list[tuple[int, list[int]]], vec: list[int], mod: int) -> bool:
    """Check if vec is linearly independent of basis_mod over F_mod; if so, insert it."""
    v = [x % mod for x in vec]
    for piv, bvec in basis_mod:
        coeff = v[piv]
        if coeff:
            for j in range(piv, len(v)):
                v[j] = (v[j] - coeff * bvec[j]) % mod
    for j, val in enumerate(v):
        if val != 0:
            inv = pow(val, mod - 2, mod)
            v = [(x * inv) % mod for x in v]
            basis_mod.append((j, v))
            return True
    return False


class WeylTemplate:
    """Lattice-independent combinatorial & exact algebraic template for L_{m,g}(U) of rank delta.

    Caches:
      - tableaux Q (list of length R) and lookup dict
      - unipotent matrices gamma_1, ..., gamma_R (stored as delta x g integer matrices)
      - exact inverse C^{-1} = C_inv_nums / C_inv_den (R x R integer matrix + denominator)
      - exact integer symmetric basis B_1, ..., B_s of the Plucker flag-vanishing space S^2.
    """

    def __init__(self, delta: int, g: int, m: int):
        self.delta = delta
        self.g = g
        self.m = m
        self.tableaux = enumerate_tableaux(delta, g, m)
        self.rank = len(self.tableaux)
        self.tableau_to_idx = {Q: idx for idx, Q in enumerate(self.tableaux)}
        self.g_subsets = list(itertools.combinations(range(delta), g))

        self.gammas, self.C_inv_nums, self.C_inv_den = self._build_unipotent_frame()
        self.plucker_basis = self._build_plucker_nullspace()
        self.plucker_basis_float = [np.array(B, dtype=np.float64) for B in self.plucker_basis]

    @classmethod
    @lru_cache(maxsize=64)
    def get(cls, delta: int, g: int, m: int) -> WeylTemplate:
        return cls(delta, g, m)

    def _sample_unipotent(self, rng: np.random.Generator, bound: int) -> list[list[int]]:
        """Sample delta x g submatrix of unipotent I_delta + sum_{a < g <= b} u_{b,a} E_{b,a}."""
        delta, g = self.delta, self.g
        mat = [[1 if r == c else 0 for c in range(g)] for r in range(delta)]
        for r in range(g, delta):
            for c in range(g):
                mat[r][c] = int(rng.integers(-bound, bound + 1))
        return mat

    def _build_unipotent_frame(self) -> tuple[list[list[list[int]]], list[list[int]], int]:
        R = self.rank
        delta, g, m = self.delta, self.g, self.m
        rng = np.random.default_rng(10007 * delta + 313 * g + 17 * m + 1)
        mod = 1_000_000_007

        basis_mod: list[tuple[int, list[int]]] = []
        gammas: list[list[list[int]]] = []
        C_rows: list[list[int]] = []

        # Deterministic seed candidates: identity + unit elementary perturbations
        candidates: list[list[list[int]]] = []
        ident = [[1 if r == c else 0 for c in range(g)] for r in range(delta)]
        candidates.append(ident)
        for r in range(g, delta):
            for c in range(g):
                for val in (1, -1, 2):
                    mat = [row[:] for row in ident]
                    mat[r][c] = val
                    candidates.append(mat)

        for cand in candidates:
            if len(gammas) == R:
                break
            v = _flag_coords_int(cand, g, self.tableaux, self.g_subsets)
            if _mod_rank_increment(basis_mod, v, mod):
                gammas.append(cand)
                C_rows.append(v)

        bound = max(1, m)
        attempts = 0
        while len(gammas) < R:
            attempts += 1
            if attempts % (4 * R + 50) == 0:
                bound += 1
            cand = self._sample_unipotent(rng, bound)
            v = _flag_coords_int(cand, g, self.tableaux, self.g_subsets)
            if _mod_rank_increment(basis_mod, v, mod):
                gammas.append(cand)
                C_rows.append(v)

        # Exact rational inverse of C via SymPy DomainMatrix over QQ
        dm = DomainMatrix.from_list([[QQ(x) for x in row] for row in C_rows], QQ)
        dm_inv = dm.inv()
        inv_list = dm_inv.to_list()
        frac_mat = [[Fraction(int(x.numerator), int(x.denominator)) for x in row] for row in inv_list]
        den = 1
        for row in frac_mat:
            for f in row:
                if f.denominator != 1:
                    den = math.lcm(den, f.denominator)
        nums_mat = [
            [f.numerator * (den // f.denominator) for f in row]
            for row in frac_mat
        ]
        return gammas, nums_mat, den

    def _build_plucker_nullspace(self) -> list[list[list[int]]]:
        """Exact integer basis B_1, ..., B_s of S^2 <= Sym_R(Q) vanishing on all flag vectors."""
        R = self.rank
        delta, g, m = self.delta, self.g, self.m
        sym_dim = R * (R + 1) // 2
        rk_2m = weyl_dimension(delta, g, 2 * m)
        expected_s = sym_dim - rk_2m
        if expected_s == 0:
            return []

        # Exact combinatorial straightening fast path for (delta=4, g=2, m >= 3):
        # The single Plucker relation p_{03} p_{12} = p_{02} p_{13} - p_{01} p_{23} straightens
        # every product y_Q * y_{Q'} into the canonical SSYT basis of L_{2m, 2} in O(1) time,
        # yielding an exact sparse integer basis (avg ~2.3 nonzeros per matrix) in < 10 ms.
        if delta == 4 and g == 2 and m >= 3:
            from collections import Counter

            tabs_2m = enumerate_tableaux(4, 2, 2 * m)
            canon_to_idx: dict[tuple[tuple[int, ...], ...], int] = {
                tuple(sorted(Q)): idx for idx, Q in enumerate(tabs_2m)
            }
            memo_st: dict[tuple[tuple[int, ...], ...], dict[int, int]] = {}

            def _straighten(cols: tuple[tuple[int, ...], ...]) -> dict[int, int]:
                key = tuple(sorted(cols))
                if key in memo_st:
                    return memo_st[key]
                cnt = Counter(key)
                if cnt[(0, 3)] == 0 or cnt[(1, 2)] == 0:
                    res = {canon_to_idx[key]: 1}
                    memo_st[key] = res
                    return res
                rem = list(key)
                rem.remove((0, 3))
                rem.remove((1, 2))
                d1 = _straighten(tuple(rem + [(0, 2), (1, 3)]))
                d2 = _straighten(tuple(rem + [(0, 1), (2, 3)]))
                out = dict(d1)
                for k_i, v_i in d2.items():
                    nv = out.get(k_i, 0) - v_i
                    if nv == 0:
                        out.pop(k_i, None)
                    else:
                        out[k_i] = nv
                memo_st[key] = out
                return out

            pair_indices = [(i, j) for i in range(R) for j in range(i, R)]
            rep_pair: dict[int, int] = {}
            for p_idx, (i, j) in enumerate(pair_indices):
                key = tuple(sorted(self.tableaux[i] + self.tableaux[j]))
                if key in canon_to_idx and canon_to_idx[key] not in rep_pair:
                    rep_pair[canon_to_idx[key]] = p_idx
            assert len(rep_pair) == rk_2m
            rep_set = set(rep_pair.values())

            basis_mats: list[list[list[int]]] = []
            for p_idx, (i, j) in enumerate(pair_indices):
                if p_idx in rep_set:
                    continue
                expr = _straighten(self.tableaux[i] + self.tableaux[j])
                terms: dict[tuple[int, int], int] = {(i, j): 1}
                for k_i, coeff in expr.items():
                    a, b = pair_indices[rep_pair[k_i]]
                    nv = terms.get((a, b), 0) - coeff
                    if nv == 0:
                        terms.pop((a, b), None)
                    else:
                        terms[(a, b)] = nv
                # Scale so symmetric quadratic form sum B_aa v_a^2 + 2 sum_{a<b} B_ab v_a v_b = 0
                raw_vals = [(a, b, 2 * c if a == b else c) for (a, b), c in terms.items()]
                g_div = _gcd_list([val for _, _, val in raw_vals])
                B = [[0] * R for _ in range(R)]
                for a, b, val in raw_vals:
                    v = val // g_div if g_div > 1 else val
                    B[a][b] = v
                    B[b][a] = v
                basis_mats.append(B)
            assert len(basis_mats) == expected_s
            return basis_mats

        rng = np.random.default_rng(7919 * delta + 997 * g + 43 * m + 7)
        mod = 1_000_000_007

        # Index map for symmetric upper triangle (i <= j)
        pair_indices = [(i, j) for i in range(R) for j in range(i, R)]

        def sym_vec(v: list[int]) -> list[int]:
            out = [0] * sym_dim
            idx = 0
            for i in range(R):
                vi = v[i]
                if vi == 0:
                    idx += R - i
                    continue
                out[idx] = vi * vi
                idx += 1
                two_vi = 2 * vi
                for j in range(i + 1, R):
                    out[idx] = two_vi * v[j]
                    idx += 1
            return out

        basis_mod: list[tuple[int, list[int]]] = []
        rows: list[list[int]] = []

        # Seed from frame gammas first
        for gamma in self.gammas:
            v = _flag_coords_int(gamma, g, self.tableaux, self.g_subsets)
            sv = sym_vec(v)
            if _mod_rank_increment(basis_mod, sv, mod):
                rows.append(sv)
                if len(rows) == rk_2m:
                    break

        bound = max(2, m + 1)
        attempts = 0
        while len(rows) < rk_2m:
            attempts += 1
            if attempts % (4 * rk_2m + 100) == 0:
                bound += 1
            gamma = self._sample_unipotent(rng, bound)
            v = _flag_coords_int(gamma, g, self.tableaux, self.g_subsets)
            sv = sym_vec(v)
            if _mod_rank_increment(basis_mod, sv, mod):
                rows.append(sv)

        # Compute exact right-nullspace of rows (rk_2m x sym_dim) over QQ
        dm = DomainMatrix.from_list([[QQ(x) for x in row] for row in rows], QQ)
        ns_dm = dm.nullspace()  # shape (expected_s, sym_dim)
        ns_rows = ns_dm.to_list()
        assert len(ns_rows) == expected_s, f"Expected dim(S^2)={expected_s}, got {len(ns_rows)}"

        basis_mats: list[list[list[int]]] = []
        for row in ns_rows:
            fracs = [Fraction(int(x.numerator), int(x.denominator)) for x in row]
            den = 1
            for f in fracs:
                if f.denominator != 1:
                    den = math.lcm(den, f.denominator)
            int_vec = [f.numerator * (den // f.denominator) for f in fracs]
            g_div = _gcd_list(int_vec)
            if g_div > 1:
                int_vec = [x // g_div for x in int_vec]
            # Canonical sign: first nonzero entry positive
            for x in int_vec:
                if x != 0:
                    if x < 0:
                        int_vec = [-y for y in int_vec]
                    break
            B = [[0] * R for _ in range(R)]
            for (i, j), val in zip(pair_indices, int_vec):
                B[i][j] = val
                B[j][i] = val
            basis_mats.append(B)

        return basis_mats


class WeylModule:
    """Weyl module L_{m,g}(U) for a free O_N-lattice (U, h) in its semistandard tableau basis."""

    def __init__(self, lattice: FreeONLattice, g: int, m: int):
        self.lattice = lattice
        self.ring = lattice.ring
        self.delta = lattice.rank
        self.g = g
        self.m = m
        self.template = WeylTemplate.get(self.delta, g, m)
        self.rank = self.template.rank
        self.z_rank = self.rank * self.ring.N
        self.metric = self._compute_exact_metric()
        self._as_lattice_cache: FreeONLattice | None = None

    def _compute_exact_metric(self) -> list[list[RingElem]]:
        """Compute exact induced metric T = C^{-1} G_flag C^{-T} in Sym_R(E_N)."""
        R = self.rank
        delta, g, m = self.delta, self.g, self.m
        ring = self.ring
        h = self.lattice.metric
        gammas = self.template.gammas

        # Precompute H_k = Gamma_k^T * h (g x delta over E_N) for each k in 0..R-1
        H_pre: list[list[list[RingElem]]] = []
        for gamma in gammas:
            Hk = [[ring.zero() for _ in range(delta)] for _ in range(g)]
            for a in range(g):
                for r in range(delta):
                    gr_a = gamma[r][a]
                    if gr_a == 0:
                        continue
                    hr = h[r]
                    if gr_a == 1:
                        for c in range(delta):
                            if not hr[c].is_zero():
                                Hk[a][c] = Hk[a][c] + hr[c]
                    elif gr_a == -1:
                        for c in range(delta):
                            if not hr[c].is_zero():
                                Hk[a][c] = Hk[a][c] - hr[c]
                    else:
                        for c in range(delta):
                            if not hr[c].is_zero():
                                Hk[a][c] = Hk[a][c] + gr_a * hr[c]
            H_pre.append(Hk)

        # Build symmetric G_flag[k, k'] = (det(Gamma_k^T h Gamma_{k'}))^m in E_N
        G_flag = [[ring.zero() for _ in range(R)] for _ in range(R)]
        for k in range(R):
            Hk = H_pre[k]
            for kp in range(k, R):
                gamma_kp = gammas[kp]
                # M = Hk * gamma_kp (g x g over E_N)
                M = [[ring.zero() for _ in range(g)] for _ in range(g)]
                for a in range(g):
                    hka = Hk[a]
                    for b in range(g):
                        acc = ring.zero()
                        for r in range(delta):
                            grb = gamma_kp[r][b]
                            if grb == 0:
                                continue
                            v = hka[r]
                            if v.is_zero():
                                continue
                            if grb == 1:
                                acc = acc + v
                            elif grb == -1:
                                acc = acc - v
                            else:
                                acc = acc + grb * v
                        M[a][b] = acc
                det_val = ring_mat_det(M)
                entry = det_val if m == 1 else (det_val ** m)
                G_flag[k][kp] = entry
                G_flag[kp][k] = entry

        # Exact integer-accelerated T = (C_inv_nums * G_flag * C_inv_nums^T) / C_inv_den^2
        # Clear common denominator D_g of G_flag first for pure integer arithmetic!
        D_g = 1
        for i in range(R):
            for j in range(i, R):
                d_ij = G_flag[i][j].den
                if d_ij != 1:
                    D_g = math.lcm(D_g, d_ij)

        N = ring.N
        # G_int_arr[i][j] = tuple of N ints representing D_g * G_flag[i][j]
        G_coords: list[list[list[int]]] = [[None] * R for _ in range(R)]  # type: ignore[list-item]
        for i in range(R):
            for j in range(i, R):
                elem = G_flag[i][j]
                mult = D_g // elem.den
                c_vec = [v * mult for v in elem.nums]
                G_coords[i][j] = c_vec
                G_coords[j][i] = c_vec

        C_inv = self.template.C_inv_nums
        C_den = self.template.C_inv_den
        # Step 1: A[i][j] = sum_k C_inv[i][k] * G_coords[k][j]  (per coordinate in 0..N-1)
        # Pre-extract sparse nonzeros of C_inv rows for speed
        C_inv_nz = [
            [(k, C_inv[i][k]) for k in range(R) if C_inv[i][k] != 0]
            for i in range(R)
        ]

        A_coords: list[list[list[int]]] = [
            [[0] * N for _ in range(R)] for _ in range(R)
        ]
        for i in range(R):
            nz_i = C_inv_nz[i]
            Ai = A_coords[i]
            for j in range(R):
                acc = Ai[j]
                for k, cik in nz_i:
                    gkj = G_coords[k][j]
                    for idx in range(N):
                        acc[idx] += cik * gkj[idx]

        # Step 2: T[i][j] = sum_l A[i][l] * C_inv[j][l] / (D_g * C_den^2)
        total_den = D_g * C_den * C_den
        T = [[ring.zero() for _ in range(R)] for _ in range(R)]
        for i in range(R):
            Ai = A_coords[i]
            for j in range(i, R):
                nz_j = C_inv_nz[j]
                acc = [0] * N
                for l, cjl in nz_j:
                    ail = Ai[l]
                    for idx in range(N):
                        acc[idx] += cjl * ail[idx]
                elem = RingElem(ring, tuple(acc), total_den)
                T[i][j] = elem
                T[j][i] = elem
        return T

    def as_lattice(self) -> FreeONLattice:
        if self._as_lattice_cache is None:
            self._as_lattice_cache = FreeONLattice(self.ring, self.metric, verify=False)
        return self._as_lattice_cache

    def embed_metric(self) -> np.ndarray:
        """Return (N, R, R) float64 array of T at all N real places."""
        return ring_mat_embed(self.metric)

    @property
    def plucker_basis(self) -> list[list[list[int]]]:
        return self.template.plucker_basis

    @property
    def plucker_dim(self) -> int:
        return len(self.template.plucker_basis)

    def flag_vector_from_on_basis(self, vecs: Sequence[Sequence[RingElem]]) -> list[RingElem]:
        r"""Compute exact pure flag vector (w_1 ^ ... ^ w_g)^{\otimes m} in tableau basis (y_Q)."""
        if len(vecs) != self.g:
            raise ValueError(f"Expected {self.g} vectors, got {len(vecs)}")
        ring = self.ring
        # Compute all Plucker coordinates p_A = det(vecs[0..g-1] restricted to rows A)
        minors: dict[tuple[int, ...], RingElem] = {}
        for A in self.template.g_subsets:
            sub = [[vecs[c][r] for c in range(self.g)] for r in A]
            minors[A] = ring_mat_det(sub)
        out: list[RingElem] = []
        for Q in self.template.tableaux:
            prod = ring.one()
            for A in Q:
                prod = prod * minors[A]
                if prod.is_zero():
                    break
            out.append(prod)
        return out

    def induced_gl_action(self, P: list[list[RingElem]]) -> list[list[RingElem]]:
        """Exact functorial action rho_{m,g}(P) in Mat_R(E_N) induced by P in Mat_delta(E_N).

        Satisfies rho(P) * v(gamma) = v(P * gamma) for every flag vector and
        T(P^T h P) = rho(P)^T * T(h) * rho(P). If P in GL_delta(O_N), then rho(P) in GL_R(O_N).
        """
        R = self.rank
        delta, g = self.delta, self.g
        ring = self.ring
        N = ring.N
        gammas = self.template.gammas

        # Build C_P[k, Q] = flag_vector(P * gamma_k)[Q]
        C_P: list[list[RingElem]] = []
        for gamma in gammas:
            # Compute the g columns of P * gamma (each length delta)
            cols_pg: list[list[RingElem]] = []
            for c in range(g):
                col = [ring.zero() for _ in range(delta)]
                for r_i in range(delta):
                    acc = ring.zero()
                    pr = P[r_i]
                    for k_i in range(delta):
                        g_kc = gamma[k_i][c]
                        if g_kc == 0 or pr[k_i].is_zero():
                            continue
                        if g_kc == 1:
                            acc = acc + pr[k_i]
                        elif g_kc == -1:
                            acc = acc - pr[k_i]
                        else:
                            acc = acc + g_kc * pr[k_i]
                    col[r_i] = acc
                cols_pg.append(col)
            C_P.append(self.flag_vector_from_on_basis(cols_pg))

        # rho^T = C^{-1} * C_P => rho[j][i] = sum_k C_inv[i][k] * C_P[k][j]
        D_cp = 1
        for row in C_P:
            for e in row:
                if e.den != 1:
                    D_cp = math.lcm(D_cp, e.den)
        CP_coords = [
            [[v * (D_cp // e.den) for v in e.nums] for e in row]
            for row in C_P
        ]
        C_inv = self.template.C_inv_nums
        C_den = self.template.C_inv_den
        total_den = D_cp * C_den
        C_inv_nz = [
            [(k, C_inv[i][k]) for k in range(R) if C_inv[i][k] != 0]
            for i in range(R)
        ]

        rho = [[ring.zero() for _ in range(R)] for _ in range(R)]
        for i in range(R):
            nz_i = C_inv_nz[i]
            for j in range(R):
                acc = [0] * N
                for k, cik in nz_i:
                    ckj = CP_coords[k][j]
                    for idx in range(N):
                        acc[idx] += cik * ckj[idx]
                rho[j][i] = RingElem(ring, tuple(acc), total_den)
        return rho

    def is_flag_vector(self, y: Sequence[RingElem]) -> bool:
        """Exact verification that y != 0 and y^T B_nu y == 0 in E_N for all B_nu in S^2."""
        if len(y) != self.rank:
            return False
        if all(e.is_zero() for e in y):
            return False
        ring = self.ring
        for B in self.template.plucker_basis:
            acc = ring.zero()
            for i in range(self.rank):
                yi = y[i]
                if yi.is_zero():
                    continue
                Bi = B[i]
                bii = Bi[i]
                if bii != 0:
                    acc = acc + bii * (yi * yi)
                for j in range(i + 1, self.rank):
                    bij = Bi[j]
                    if bij != 0 and not y[j].is_zero():
                        acc = acc + (2 * bij) * (yi * y[j])
            if not acc.is_zero():
                return False
        return True

    def z_vec_to_on_vec(self, z_vec: Sequence[int]) -> list[RingElem]:
        """Convert integer coordinate vector in Z^{R*N} into length-R vector over O_N."""
        N = self.ring.N
        if len(z_vec) != self.z_rank:
            raise ValueError(f"Expected length {self.z_rank}, got {len(z_vec)}")
        return [
            RingElem(self.ring, tuple(int(z_vec[a * N + j]) for j in range(N)), 1)
            for a in range(self.rank)
        ]

    def decode_W(self, y: Sequence[RingElem], check_plucker: bool = True) -> SaturatedSubmodule | None:
        r"""Exact algebraic decoder recovering rank-g submodule W <= U from pure flag vector y = z * xi^{\otimes m}.

        Works on ANY Grassmannian coordinate chart A* where y_{Q_{A*}} != 0 without taking
        m-th roots: for every r in {0..g-1} and b not in A*, B = A*(r -> b) is elementwise
        comparable to A*, so Q(A*, B) is a valid SSYT with y_{Q(A*, B)} / y_{Q_{A*}} = p_B / p_{A*}.
        Cross-checks full tableau consistency before saturating W = U cap W_{E_N}.
        """
        if len(y) != self.rank or all(e.is_zero() for e in y):
            return None
        if check_plucker and not self.is_flag_vector(y):
            return None

        ring = self.ring
        g, m, delta = self.g, self.m, self.delta
        t2i = self.template.tableau_to_idx

        # Find a pivot g-subset A* whose constant-column tableau Q_{A*} = (A*, ..., A*) has nonzero coord
        pivot_A: tuple[int, ...] | None = None
        pivot_val = ring.zero()
        for A in self.template.g_subsets:
            Q_const = (A,) * m
            val = y[t2i[Q_const]]
            if not val.is_zero():
                pivot_A = A
                pivot_val = val
                break
        if pivot_A is None:
            return None

        # Build g integral/scaled RREF basis vectors w'_0, ..., w'_{g-1} = pivot_val * w_r
        # Avoids E_N field inversion (which explodes denominators by Nm(pivot_val) ~ 10^(2N))!
        # Wait: w'_r has (w'_r)_{a_s*} = delta_{r,s} * pivot_val, (w'_r)_b = sgn * y_{Q(A*, B)}.
        pivot_set = set(pivot_A)
        w_scaled: list[list[RingElem]] = [
            [ring.zero() for _ in range(delta)] for _ in range(g)
        ]
        for r in range(g):
            w_scaled[r][pivot_A[r]] = pivot_val

        for b in range(delta):
            if b in pivot_set:
                continue
            for r in range(g):
                replaced = list(pivot_A)
                replaced[r] = b
                pos = r
                swaps = 0
                while pos > 0 and replaced[pos] < replaced[pos - 1]:
                    replaced[pos], replaced[pos - 1] = replaced[pos - 1], replaced[pos]
                    pos -= 1
                    swaps += 1
                while pos + 1 < g and replaced[pos] > replaced[pos + 1]:
                    replaced[pos], replaced[pos + 1] = replaced[pos + 1], replaced[pos]
                    pos += 1
                    swaps += 1
                B = tuple(replaced)
                if all(bi >= ai for bi, ai in zip(B, pivot_A)):
                    Q_ab = (B,) + (pivot_A,) * (m - 1)
                else:
                    Q_ab = (pivot_A,) * (m - 1) + (B,)
                val = y[t2i[Q_ab]]
                w_scaled[r][b] = -val if (swaps & 1) else val

        # Exact division-free full-vector cross-check:
        # flag(pivot_val * w) = pivot_val^(g*m) * flag(w) = pivot_val^(g*m - 1) * y!
        if m > 1 or not check_plucker:
            reconstructed = self.flag_vector_from_on_basis(w_scaled)
            scale_chk = pivot_val ** (g * m - 1)
            for yi, ri in zip(y, reconstructed):
                if scale_chk * yi != ri:
                    return None

        return self.lattice.submodule_from_on_vectors(w_scaled)
