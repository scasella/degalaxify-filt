"""Exact arithmetic in the maximal totally real cyclotomic ring O_N and field E_N.

For N = 2^l >= 1 and z = exp(i * pi / (2N)) (primitive 4N-th root of unity, z^(2N) = -1):
  - E_N = Q(z + z^-1), [E_N : Q] = N
  - O_N = Z[z + z^-1] with Chebyshev Z-basis theta_0 = 1, theta_j = z^j + z^-j (1 <= j < N).
  - Exact representation: RingElem(ring, nums, den) where element = sum_j (nums[j] / den) theta_j,
    with canonical den > 0 and gcd(*nums, den) = 1.
"""

from __future__ import annotations

from functools import lru_cache
from fractions import Fraction
import math
from typing import Iterable, Sequence

import numpy as np


def _gcd_list(vals: Sequence[int], extra: int = 0) -> int:
    g = abs(extra)
    for v in vals:
        if v:
            g = math.gcd(g, abs(v))
            if g == 1:
                return 1
    return g


def _bareiss_det_int(mat: list[list[int]]) -> int:
    """Exact fraction-free Bareiss determinant of a square integer matrix."""
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return mat[0][0]
    if n == 2:
        return mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]

    A = [row[:] for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            pivot_row = -1
            for r in range(k + 1, n):
                if A[r][k] != 0:
                    pivot_row = r
                    break
            if pivot_row == -1:
                return 0
            A[k], A[pivot_row] = A[pivot_row], A[k]
            sign = -sign
        pk = A[k][k]
        row_k = A[k]
        for i in range(k + 1, n):
            row_i = A[i]
            aik = row_i[k]
            for j in range(k + 1, n):
                row_i[j] = (pk * row_i[j] - aik * row_k[j]) // prev_pivot
            row_i[k] = 0
        prev_pivot = pk
    return sign * A[n - 1][n - 1]


def _exact_solve_int(A_in: list[list[int]], b_in: list[int]) -> tuple[list[int], int]:
    """Exact rational solve A x = b for nonsingular integer matrix A and integer vector b.

    Uses exact Bareiss elimination on the augmented matrix [A | b] followed by exact
    back-substitution, returning (nums, den) with den > 0 and gcd(*nums, den) = 1.
    """
    n = len(A_in)
    if n == 0:
        return [], 1
    if n == 1:
        if A_in[0][0] == 0:
            raise ZeroDivisionError("Singular matrix in exact_solve_int")
        num, den = b_in[0], A_in[0][0]
        if den < 0:
            num, den = -num, -den
        g = math.gcd(abs(num), den)
        return [num // g], den // g

    # Build augmented matrix [A | b]
    M = [A_in[i][:] + [b_in[i]] for i in range(n)]
    prev_pivot = 1
    for k in range(n):
        if M[k][k] == 0:
            pivot_row = -1
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    pivot_row = r
                    break
            if pivot_row == -1:
                raise ZeroDivisionError("Singular matrix in exact_solve_int")
            M[k], M[pivot_row] = M[pivot_row], M[k]
        pk = M[k][k]
        row_k = M[k]
        for i in range(k + 1, n):
            row_i = M[i]
            aik = row_i[k]
            for j in range(k + 1, n + 1):
                row_i[j] = (pk * row_i[j] - aik * row_k[j]) // prev_pivot
            row_i[k] = 0
        prev_pivot = pk

    # Back-substitution: M[n-1][n-1] is det (up to sign), M[k][k] divides into exact Fractions.
    # Actually in Bareiss, final determinant D = M[n-1][n-1], and x_i = y_i / D with y_i integer!
    D = M[n - 1][n - 1]
    if D == 0:
        raise ZeroDivisionError("Singular matrix in exact_solve_int")
    y = [0] * n
    y[n - 1] = M[n - 1][n]
    for i in range(n - 2, -1, -1):
        rhs = D * M[i][n]
        row_i = M[i]
        for j in range(i + 1, n):
            rhs -= row_i[j] * y[j]
        assert rhs % row_i[i] == 0, "Bareiss back-substitution divisibility failed"
        y[i] = rhs // row_i[i]

    if D < 0:
        D = -D
        y = [-v for v in y]
    g = _gcd_list(y, D)
    if g > 1:
        y = [v // g for v in y]
        D //= g
    return y, D


class RingElem:
    """Exact element of E_N = Q(z + z^-1) in the Chebyshev basis (theta_0, ..., theta_{N-1})."""

    __slots__ = ("ring", "nums", "den")

    def __init__(self, ring: RealCyclotomicRing, nums: tuple[int, ...], den: int = 1, _normalized: bool = False):
        self.ring = ring
        if _normalized:
            self.nums = nums
            self.den = den
            return
        if len(nums) != ring.N:
            raise ValueError(f"Expected {ring.N} coordinates, got {len(nums)}")
        if den == 0:
            raise ZeroDivisionError("Denominator cannot be zero")
        if den < 0:
            den = -den
            nums = tuple(-v for v in nums)
        if all(v == 0 for v in nums):
            self.nums = ring._zero_tuple
            self.den = 1
        else:
            if den == 1:
                self.nums = nums
                self.den = 1
            else:
                g = _gcd_list(nums, den)
                if g > 1:
                    self.nums = tuple(v // g for v in nums)
                    self.den = den // g
                else:
                    self.nums = nums
                    self.den = den

    @property
    def N(self) -> int:
        return self.ring.N

    def coeffs(self) -> tuple[Fraction, ...]:
        d = self.den
        return tuple(Fraction(v, d) for v in self.nums)

    def __getitem__(self, idx: int) -> Fraction:
        return Fraction(self.nums[idx], self.den)

    def is_zero(self) -> bool:
        return self.nums == self.ring._zero_tuple

    def is_integral(self) -> bool:
        return self.den == 1

    def tr(self) -> Fraction:
        """Normalized trace tr(x) = (1/N) Tr_{E_N/Q}(x) = c_0."""
        return Fraction(self.nums[0], self.den)

    def in_prime_ideal_p(self) -> bool:
        """Return True iff self in O_N and self in p = (2 - theta_1) O_N."""
        return self.den == 1 and (self.nums[0] & 1) == 0

    def mod_p(self) -> int:
        """Reduction O_N -> O_N / p ~= F_2: sum c_j theta_j |-> c_0 mod 2."""
        if self.den != 1:
            raise ValueError("mod_p is only defined for integral elements in O_N")
        return self.nums[0] & 1

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RingElem):
            return self.ring.N == other.ring.N and self.den == other.den and self.nums == other.nums
        if isinstance(other, (int, Fraction)):
            return self == self.ring.from_scalar(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.ring.N, self.den, self.nums))

    def __repr__(self) -> str:
        terms = []
        for j, v in enumerate(self.nums):
            if v != 0:
                c = Fraction(v, self.den)
                if j == 0:
                    terms.append(f"{c}")
                else:
                    terms.append(f"{c}*t{j}")
        inner = " + ".join(terms) if terms else "0"
        return f"E_{self.ring.N}({inner})"

    def __neg__(self) -> RingElem:
        if self.is_zero():
            return self
        return RingElem(self.ring, tuple(-v for v in self.nums), self.den, _normalized=True)

    def __add__(self, other: RingElem | int | Fraction) -> RingElem:
        if not isinstance(other, RingElem):
            if isinstance(other, (int, Fraction)):
                other = self.ring.from_scalar(other)
            else:
                return NotImplemented
        if self.ring.N != other.ring.N:
            raise ValueError("Cannot add elements from different rings")
        if self.is_zero():
            return other
        if other.is_zero():
            return self
        da, db = self.den, other.den
        if da == db:
            nums = tuple(a + b for a, b in zip(self.nums, other.nums))
            return RingElem(self.ring, nums, da)
        g = math.gcd(da, db)
        ma = db // g
        mb = da // g
        nums = tuple(a * ma + b * mb for a, b in zip(self.nums, other.nums))
        return RingElem(self.ring, nums, da * ma)

    def __radd__(self, other: int | Fraction) -> RingElem:
        return self.__add__(other)

    def __sub__(self, other: RingElem | int | Fraction) -> RingElem:
        if not isinstance(other, RingElem):
            if isinstance(other, (int, Fraction)):
                other = self.ring.from_scalar(other)
            else:
                return NotImplemented
        if self.ring.N != other.ring.N:
            raise ValueError("Cannot subtract elements from different rings")
        if other.is_zero():
            return self
        if self.is_zero():
            return -other
        da, db = self.den, other.den
        if da == db:
            nums = tuple(a - b for a, b in zip(self.nums, other.nums))
            return RingElem(self.ring, nums, da)
        g = math.gcd(da, db)
        ma = db // g
        mb = da // g
        nums = tuple(a * ma - b * mb for a, b in zip(self.nums, other.nums))
        return RingElem(self.ring, nums, da * ma)

    def __rsub__(self, other: int | Fraction) -> RingElem:
        return self.ring.from_scalar(other).__sub__(self)

    def __mul__(self, other: RingElem | int | Fraction) -> RingElem:
        if isinstance(other, int):
            if other == 0 or self.is_zero():
                return self.ring.zero()
            if other == 1:
                return self
            if other == -1:
                return -self
            return RingElem(self.ring, tuple(v * other for v in self.nums), self.den)
        if isinstance(other, Fraction):
            if other == 0 or self.is_zero():
                return self.ring.zero()
            return RingElem(
                self.ring,
                tuple(v * other.numerator for v in self.nums),
                self.den * other.denominator,
            )
        if not isinstance(other, RingElem):
            return NotImplemented
        if self.ring.N != other.ring.N:
            raise ValueError("Cannot multiply elements from different rings")
        if self.is_zero() or other.is_zero():
            return self.ring.zero()
        N = self.ring.N
        a = self.nums
        b = other.nums
        if N == 1:
            return RingElem(self.ring, (a[0] * b[0],), self.den * other.den)
        res = [0] * N
        # j = 0 term: a[0] * b
        a0 = a[0]
        if a0:
            for l in range(N):
                res[l] += a0 * b[l]
        # l = 0 term for j >= 1: b[0] * a[j]
        b0 = b[0]
        if b0:
            for j in range(1, N):
                res[j] += a[j] * b0
        # 1 <= j, l < N: theta_j * theta_l = tilde_theta_{j+l} + tilde_theta_{|j-l|}
        two_N = 2 * N
        for j in range(1, N):
            aj = a[j]
            if not aj:
                continue
            for l in range(1, N):
                bl = b[l]
                if not bl:
                    continue
                prod = aj * bl
                s = j + l
                if s < N:
                    res[s] += prod
                elif s > N:
                    res[two_N - s] -= prod
                # else s == N -> 0
                d = j - l
                if d == 0:
                    res[0] += 2 * prod
                elif d > 0:
                    res[d] += prod
                else:
                    res[-d] += prod
        return RingElem(self.ring, tuple(res), self.den * other.den)

    def __rmul__(self, other: int | Fraction) -> RingElem:
        return self.__mul__(other)

    def mult_matrix_int(self) -> tuple[list[list[int]], int]:
        """Return (M_int, den) where M_int / den is the exact N x N multiplication matrix M_mult(self).

        Column l of M_mult(a) holds the Chebyshev coordinates of a * theta_l.
        """
        N = self.ring.N
        a = self.nums
        if N == 1:
            return [[a[0]]], self.den
        M = [[0] * N for _ in range(N)]
        # Column 0: a * theta_0 = a
        for k in range(N):
            M[k][0] = a[k]
        # Columns l = 1 .. N-1: a * theta_l
        two_N = 2 * N
        for l in range(1, N):
            # j = 0 contribution: a[0] * theta_l
            M[l][l] += a[0]
            for j in range(1, N):
                aj = a[j]
                if not aj:
                    continue
                s = j + l
                if s < N:
                    M[s][l] += aj
                elif s > N:
                    M[two_N - s][l] -= aj
                d = j - l
                if d == 0:
                    M[0][l] += 2 * aj
                elif d > 0:
                    M[d][l] += aj
                else:
                    M[-d][l] += aj
        return M, self.den

    def mult_matrix(self) -> list[list[Fraction]]:
        M_int, den = self.mult_matrix_int()
        return [[Fraction(v, den) for v in row] for row in M_int]

    def norm(self) -> Fraction:
        """Exact field norm Nm_{E_N/Q}(self) = det(M_mult(self))."""
        if self.is_zero():
            return Fraction(0)
        M_int, den = self.mult_matrix_int()
        det_int = _bareiss_det_int(M_int)
        return Fraction(det_int, den ** self.ring.N)

    def inv(self) -> RingElem:
        """Exact multiplicative inverse in E_N via exact linear solve M_mult(self) x = e_0."""
        if self.is_zero():
            raise ZeroDivisionError("Cannot invert zero in E_N")
        N = self.ring.N
        if N == 1:
            return RingElem(self.ring, (self.den,), self.nums[0])
        M_int, den = self.mult_matrix_int()
        rhs = [0] * N
        rhs[0] = den
        x_nums, x_den = _exact_solve_int(M_int, rhs)
        return RingElem(self.ring, tuple(x_nums), x_den)

    def __truediv__(self, other: RingElem | int | Fraction) -> RingElem:
        if isinstance(other, int):
            if other == 0:
                raise ZeroDivisionError("Division by zero")
            return RingElem(self.ring, self.nums, self.den * other)
        if isinstance(other, Fraction):
            if other == 0:
                raise ZeroDivisionError("Division by zero")
            return RingElem(
                self.ring,
                tuple(v * other.denominator for v in self.nums),
                self.den * other.numerator,
            )
        if not isinstance(other, RingElem):
            return NotImplemented
        if self.ring.N != other.ring.N:
            raise ValueError("Cannot divide elements from different rings")
        if other.is_zero():
            raise ZeroDivisionError("Division by zero in E_N")
        if self.is_zero():
            return self.ring.zero()
        M_int, den_b = other.mult_matrix_int()
        # Solve (M_int / den_b) x = self.nums / self.den => M_int (self.den * x) = den_b * self.nums
        rhs = [v * den_b for v in self.nums]
        x_nums, x_den = _exact_solve_int(M_int, rhs)
        return RingElem(self.ring, tuple(x_nums), x_den * self.den)

    def __rtruediv__(self, other: int | Fraction) -> RingElem:
        return self.ring.from_scalar(other).__truediv__(self)

    def __pow__(self, exp: int) -> RingElem:
        if not isinstance(exp, int):
            raise TypeError("Exponent must be an integer")
        if exp == 0:
            return self.ring.one()
        if exp < 0:
            return self.inv().__pow__(-exp)
        result = self.ring.one()
        base = self
        e = exp
        while e > 0:
            if e & 1:
                result = result * base
            e >>= 1
            if e:
                base = base * base
        return result

    def embed(self) -> np.ndarray:
        """Evaluate self at all N real places v_0, ..., v_{N-1} in float64."""
        c = np.array(self.nums, dtype=np.float64) / float(self.den)
        return self.ring._W @ c

    def trace_gram_int(self) -> tuple[list[list[int]], int]:
        """Return (M_int, den) where (M_int / den)[j][l] = tr(theta_j * theta_l * self)."""
        N = self.ring.N
        a = self.nums
        if N == 1:
            return [[a[0]]], self.den
        M = [[0] * N for _ in range(N)]
        M[0][0] = a[0]
        for l in range(1, N):
            v = 2 * a[l]
            M[0][l] = v
            M[l][0] = v
        two_N = 2 * N
        for j in range(1, N):
            for l in range(j, N):
                # |j - l| contribution
                d = l - j
                val = 2 * a[0] if d == 0 else 2 * a[d]
                # j + l contribution
                s = j + l
                if s < N:
                    val += 2 * a[s]
                elif s > N:
                    val -= 2 * a[two_N - s]
                M[j][l] = val
                M[l][j] = val
        return M, self.den


class RealCyclotomicRing:
    """Maximal totally real cyclotomic ring O_N = Z[z + z^-1] and field E_N = Q(z + z^-1)."""

    def __init__(self, N: int):
        if N < 1 or (N & (N - 1)) != 0:
            raise ValueError(f"N must be a power of two >= 1, got {N}")
        self.N = N
        self._zero_tuple = (0,) * N
        self._zero = RingElem(self, self._zero_tuple, 1, _normalized=True)
        one_nums = (1,) + (0,) * (N - 1)
        self._one = RingElem(self, one_nums, 1, _normalized=True)

        # Precompute float64 real-place embedding matrix W[r, j] = (theta_j)_{v_r}
        # v_r(theta_0) = 1, v_r(theta_j) = 2 * cos(j * (2r + 1) * pi / (2N))
        W = np.ones((N, N), dtype=np.float64)
        if N > 1:
            r = np.arange(N, dtype=np.float64)[:, None]
            j = np.arange(1, N, dtype=np.float64)[None, :]
            W[:, 1:] = 2.0 * np.cos(j * (2.0 * r + 1.0) * math.pi / (2.0 * N))
        self._W = W
        # Inverse embedding matrix: (1/N) W^T W = diag(1, 2, ..., 2)
        weights = np.full(N, 2.0, dtype=np.float64)
        weights[0] = 1.0
        self._W_inv = (W.T / (float(N) * weights[:, None]))

        self._four_over_theta1_sq_cache: RingElem | None = None
        self._cyc_units_cache: tuple[list[RingElem], list[RingElem], list[RingElem], list[RingElem]] | None = None
        self._log_unit_matrix_cache: np.ndarray | None = None

    @classmethod
    @lru_cache(maxsize=16)
    def get(cls, N: int) -> RealCyclotomicRing:
        return cls(N)

    def zero(self) -> RingElem:
        return self._zero

    def one(self) -> RingElem:
        return self._one

    def theta(self, j: int) -> RingElem:
        if not (0 <= j < self.N):
            raise IndexError(f"Basis index j={j} out of range [0, {self.N})")
        nums = [0] * self.N
        nums[j] = 1
        return RingElem(self, tuple(nums), 1, _normalized=True)

    def from_scalar(self, c: int | Fraction) -> RingElem:
        if isinstance(c, int):
            if c == 0:
                return self._zero
            nums = (c,) + (0,) * (self.N - 1)
            return RingElem(self, nums, 1, _normalized=True)
        if isinstance(c, Fraction):
            if c == 0:
                return self._zero
            nums = (c.numerator,) + (0,) * (self.N - 1)
            return RingElem(self, nums, c.denominator)
        raise TypeError(f"Unsupported scalar type: {type(c)}")

    def from_int(self, k: int) -> RingElem:
        return self.from_scalar(int(k))

    def from_fraction(self, f: Fraction | int) -> RingElem:
        return self.from_scalar(Fraction(f))

    def from_coeffs(self, coeffs: Sequence[int | Fraction]) -> RingElem:
        if len(coeffs) != self.N:
            raise ValueError(f"Expected {self.N} coefficients, got {len(coeffs)}")
        if all(isinstance(c, int) for c in coeffs):
            return RingElem(self, tuple(int(c) for c in coeffs), 1)
        fracs = [Fraction(c) for c in coeffs]
        den = 1
        for f in fracs:
            den = math.lcm(den, f.denominator)
        nums = tuple(f.numerator * (den // f.denominator) for f in fracs)
        return RingElem(self, nums, den)

    def prime_generator(self) -> RingElem:
        """Generator of the unique prime ideal p above 2: 2 - theta_1 for N >= 2, 2 for N = 1."""
        if self.N == 1:
            return self.from_int(2)
        return self.from_int(2) - self.theta(1)

    def four_over_theta1_sq(self) -> RingElem:
        """Exact 4 / theta_1^2 in O_N for N >= 2."""
        if self.N < 2:
            raise ValueError("4 / theta_1^2 requires N >= 2")
        if self._four_over_theta1_sq_cache is None:
            t1_sq = self.theta(1) * self.theta(1)
            val = self.from_int(4) / t1_sq
            assert val.is_integral(), f"4 / theta_1^2 must be in O_{self.N}, got {val}"
            self._four_over_theta1_sq_cache = val
        return self._four_over_theta1_sq_cache

    def embed_matrix(self) -> np.ndarray:
        return self._W

    def inv_embed_matrix(self) -> np.ndarray:
        return self._W_inv

    def from_embeddings_float(self, vals: np.ndarray) -> np.ndarray:
        """Recover float64 Chebyshev coordinates from values at the N real places."""
        return self._W_inv @ np.asarray(vals, dtype=np.float64)

    def from_embeddings_rounded(self, vals: np.ndarray) -> RingElem:
        """Recover Chebyshev coordinates from real-place values and round to O_N."""
        coords = self.from_embeddings_float(vals)
        return RingElem(self, tuple(int(round(float(x))) for x in coords), 1)

    def from_embeddings_dyadic(self, vals: np.ndarray, bits: int = 24) -> RingElem:
        """Recover Chebyshev coordinates from real-place values as exact dyadic rationals."""
        coords = self.from_embeddings_float(vals)
        scale = 1 << bits
        nums = tuple(int(round(float(x) * scale)) for x in coords)
        return RingElem(self, nums, scale)

    def restrict_to_half(self, elem: RingElem) -> RingElem:
        """Exact relative half-trace (1/2) Tr_{E_N / E_{N/2}}(elem) in E_{N/2}.

        Retains even-indexed Chebyshev coordinates: sum c_{2k} theta'_k.
        """
        if self.N < 2:
            raise ValueError("Cannot restrict scalars when N = 1")
        if elem.ring.N != self.N:
            raise ValueError("Element ring mismatch")
        half_ring = RealCyclotomicRing.get(self.N // 2)
        even_nums = tuple(elem.nums[2 * k] for k in range(self.N // 2))
        return RingElem(half_ring, even_nums, elem.den)

    def lift_from_half(self, elem_half: RingElem) -> RingElem:
        """Exact inclusion E_{N/2} -> E_N mapping theta'_k |-> theta_{2k}."""
        if self.N < 2:
            raise ValueError("Cannot lift from half ring when N = 1")
        if elem_half.ring.N != self.N // 2:
            raise ValueError(f"Expected element of E_{self.N // 2}, got E_{elem_half.ring.N}")
        nums = [0] * self.N
        for k, v in enumerate(elem_half.nums):
            nums[2 * k] = v
        return RingElem(self, tuple(nums), elem_half.den)

    def spec_units(self) -> list[RingElem]:
        """Cyclotomic units u_k = (z^(2k+1) + z^-(2k+1)) / (z + z^-1) for 1 <= k < N/2.

        u_k = (-1)^k theta_0 + sum_{j=1}^k (-1)^(k-j) theta_{2j}, with Nm(u_k) = +-1
        and u_k^2 totally positive with Nm(u_k^2) = 1.
        """
        units: list[RingElem] = []
        for k in range(1, self.N // 2):
            nums = [0] * self.N
            nums[0] = -1 if (k & 1) else 1
            for j in range(1, k + 1):
                nums[2 * j] = -1 if ((k - j) & 1) else 1
            units.append(RingElem(self, tuple(nums), 1))
        return units

    def cyclotomic_units_bundle(self) -> tuple[list[RingElem], list[RingElem], list[RingElem], list[RingElem]]:
        """Full rank-(N-1) real cyclotomic unit basis eta_k = theta_0 + sum_{j=1}^k theta_j (1 <= k <= N-1).

        Returns (etas, eta_invs, tp_units, tp_unit_invs) where tp_units[k] = eta_k^2
        are strictly totally positive units with Nm(tp_units[k]) = 1 spanning the full
        (N-1)-dimensional log-embedding hyperplane.
        """
        if self._cyc_units_cache is None:
            etas: list[RingElem] = []
            eta_invs: list[RingElem] = []
            tp: list[RingElem] = []
            tp_invs: list[RingElem] = []
            for k in range(1, self.N):
                nums = tuple(1 if j <= k else 0 for j in range(self.N))
                u = RingElem(self, nums, 1, _normalized=True)
                u_inv = u.inv()
                assert u_inv.is_integral(), f"Cyclotomic unit eta_{k} inverse not integral"
                u2 = u * u
                u2_inv = u_inv * u_inv
                etas.append(u)
                eta_invs.append(u_inv)
                tp.append(u2)
                tp_invs.append(u2_inv)
            self._cyc_units_cache = (etas, eta_invs, tp, tp_invs)
        return self._cyc_units_cache

    def totally_positive_units(self) -> list[RingElem]:
        """Return full-rank basis of N-1 strictly totally positive units in O_N^x."""
        return self.cyclotomic_units_bundle()[2]

    def log_unit_matrix(self) -> np.ndarray:
        """N x (N-1) matrix L with L[r, k] = ln |eta_{k+1}|_{v_r}."""
        if self._log_unit_matrix_cache is None:
            if self.N == 1:
                self._log_unit_matrix_cache = np.zeros((1, 0), dtype=np.float64)
            else:
                etas = self.cyclotomic_units_bundle()[0]
                cols = [np.log(np.abs(u.embed())) for u in etas]
                self._log_unit_matrix_cache = np.column_stack(cols)
        return self._log_unit_matrix_cache

    def balance_unit(self, target_pos_vals: np.ndarray, max_exp: int = 8) -> tuple[RingElem, RingElem]:
        """Find exact unit (u, u^-1) in O_N^x minimizing max_v ln(u_v^2 * target_v) - min_v ln(u_v^2 * target_v).

        Uses least-squares in the (N-1)-dimensional log-embedding space of cyclotomic units.
        Returns (u, u_inv). Note u^2 is totally positive.
        """
        if self.N == 1:
            return self.one(), self.one()
        vals = np.asarray(target_pos_vals, dtype=np.float64)
        log_vals = np.log(np.maximum(vals, 1e-300))
        centered = log_vals - np.mean(log_vals)
        L = self.log_unit_matrix()  # N x (N-1), 2 * L @ e ~= -centered
        e_cont, *_ = np.linalg.lstsq(2.0 * L, -centered, rcond=None)
        e_int = np.clip(np.rint(e_cont).astype(int), -max_exp, max_exp)

        # Greedy 1-step coordinate polish in log-infinity norm (spread = max - min)
        cur = log_vals + 2.0 * (L @ e_int)
        cur_spread = float(np.max(cur) - np.min(cur))
        orig_spread = float(np.max(log_vals) - np.min(log_vals))
        for _ in range(2):
            improved = False
            for k in range(self.N - 1):
                for delta in (-1, 1):
                    cand_e = e_int[k] + delta
                    if abs(cand_e) > max_exp:
                        continue
                    cand = cur + (2.0 * delta) * L[:, k]
                    sp = float(np.max(cand) - np.min(cand))
                    if sp < cur_spread - 1e-12:
                        e_int[k] = cand_e
                        cur = cand
                        cur_spread = sp
                        improved = True
                        break
            if not improved:
                break

        if cur_spread >= orig_spread - 1e-12 or not np.any(e_int):
            return self.one(), self.one()

        etas, eta_invs, _, _ = self.cyclotomic_units_bundle()
        u = self.one()
        u_inv = self.one()
        for k, ek in enumerate(e_int):
            ek_i = int(ek)
            if ek_i > 0:
                u = u * (etas[k] ** ek_i)
                u_inv = u_inv * (eta_invs[k] ** ek_i)
            elif ek_i < 0:
                u = u * (eta_invs[k] ** (-ek_i))
                u_inv = u_inv * (etas[k] ** (-ek_i))
        return u, u_inv


def ring_mat_mul(A: list[list[RingElem]], B: list[list[RingElem]]) -> list[list[RingElem]]:
    """Exact matrix multiplication over E_N."""
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    ring = A[0][0].ring
    out = [[ring.zero() for _ in range(n)] for _ in range(m)]
    for i in range(m):
        row_a = A[i]
        out_i = out[i]
        for t in range(k):
            ait = row_a[t]
            if ait.is_zero():
                continue
            row_b = B[t]
            for j in range(n):
                btj = row_b[j]
                if not btj.is_zero():
                    out_i[j] = out_i[j] + ait * btj
    return out


def ring_mat_transpose(A: list[list[RingElem]]) -> list[list[RingElem]]:
    m = len(A)
    n = len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def ring_mat_add(A: list[list[RingElem]], B: list[list[RingElem]]) -> list[list[RingElem]]:
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def ring_mat_sub(A: list[list[RingElem]], B: list[list[RingElem]]) -> list[list[RingElem]]:
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def ring_mat_scale(c: RingElem | int | Fraction, A: list[list[RingElem]]) -> list[list[RingElem]]:
    return [[c * a for a in row] for row in A]


def ring_mat_det(A: list[list[RingElem]]) -> RingElem:
    """Exact determinant of a square matrix over E_N via Gaussian elimination over E_N."""
    n = len(A)
    ring = A[0][0].ring
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]
    M = [row[:] for row in A]
    det = ring.one()
    sign = 1
    for k in range(n):
        pivot = -1
        for r in range(k, n):
            if not M[r][k].is_zero():
                pivot = r
                break
        if pivot == -1:
            return ring.zero()
        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
            sign = -sign
        pk = M[k][k]
        det = det * pk
        if k == n - 1:
            break
        pk_inv = pk.inv()
        for i in range(k + 1, n):
            if M[i][k].is_zero():
                continue
            factor = M[i][k] * pk_inv
            for j in range(k + 1, n):
                M[i][j] = M[i][j] - factor * M[k][j]
            M[i][k] = ring.zero()
    return det if sign == 1 else -det


def ring_mat_inv(A: list[list[RingElem]]) -> list[list[RingElem]]:
    """Exact inverse of a nonsingular square matrix over E_N."""
    n = len(A)
    ring = A[0][0].ring
    if n == 1:
        return [[A[0][0].inv()]]
    if n == 2:
        d_inv = (A[0][0] * A[1][1] - A[0][1] * A[1][0]).inv()
        return [
            [A[1][1] * d_inv, -A[0][1] * d_inv],
            [-A[1][0] * d_inv, A[0][0] * d_inv],
        ]
    M = [A[i][:] + [ring.one() if i == j else ring.zero() for j in range(n)] for i in range(n)]
    for k in range(n):
        pivot = -1
        for r in range(k, n):
            if not M[r][k].is_zero():
                pivot = r
                break
        if pivot == -1:
            raise ZeroDivisionError("Singular matrix over E_N")
        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
        pk_inv = M[k][k].inv()
        for j in range(k, 2 * n):
            M[k][j] = M[k][j] * pk_inv
        for i in range(n):
            if i == k or M[i][k].is_zero():
                continue
            factor = M[i][k]
            for j in range(k, 2 * n):
                M[i][j] = M[i][j] - factor * M[k][j]
    return [row[n:] for row in M]


def ring_mat_embed(A: list[list[RingElem]]) -> np.ndarray:
    """Evaluate an r x c matrix over E_N at all N real places -> shape (N, r, c) float64."""
    r = len(A)
    c = len(A[0])
    ring = A[0][0].ring
    N = ring.N
    out = np.empty((N, r, c), dtype=np.float64)
    for i in range(r):
        for j in range(c):
            out[:, i, j] = A[i][j].embed()
    return out


def ring_mat_is_integral(A: list[list[RingElem]]) -> bool:
    return all(elem.is_integral() for row in A for elem in row)


def ring_mat_is_symmetric(A: list[list[RingElem]]) -> bool:
    n = len(A)
    if any(len(row) != n for row in A):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    return True
