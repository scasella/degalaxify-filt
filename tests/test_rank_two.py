"""Stage 0 Gate: Track A RankTwo_N exact contract tests across N in {1, 2, 4, 8, 16, 32}."""

from __future__ import annotations

from fractions import Fraction
import time

import pytest

from degalaxify.rank_two import (
    direct_rank_two,
    gauss_rank_two_n1,
    generate_rank_two_instance,
    tower_rank_two,
    verify_rank_two_output,
)


def test_gauss_n1_both_regimes():
    E_k = Fraction(4)
    # Planted submodule regime
    ring, G_p, _ = generate_rank_two_instance(1, r=64, E_kappa=E_k, regime="planted", seed=1)
    res_p = gauss_rank_two_n1(G_p, E_k)
    assert res_p.verified
    assert verify_rank_two_output(ring, G_p, E_k, res_p)
    assert res_p.kind == "submodule"

    # Semistable form regime
    ring, G_s, _ = generate_rank_two_instance(1, r=64, E_kappa=E_k, regime="semistable", seed=2)
    res_s = gauss_rank_two_n1(G_s, E_k)
    assert res_s.verified
    assert verify_rank_two_output(ring, G_s, E_k, res_s)
    if res_s.kind == "form":
        assert res_s.alpha_emp is not None and res_s.alpha_emp <= Fraction(6)


@pytest.mark.parametrize("N", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("regime", ["planted", "semistable"])
def test_direct_rank_two_exact_contract(N: int, regime: str):
    E_k = Fraction(4)
    r = 64 if N <= 16 else 256
    ring, G, _ = generate_rank_two_instance(N, r=r, E_kappa=E_k, regime=regime, seed=10 * N + (0 if regime == "planted" else 1))
    res = direct_rank_two(ring, G, E_k)
    assert res.verified, f"Direct RankTwo_{N} failed verification in regime={regime}"
    assert verify_rank_two_output(ring, G, E_k, res)
    if regime == "planted":
        assert res.kind == "submodule"


@pytest.mark.parametrize("N", [1, 2, 4])
@pytest.mark.parametrize("regime", ["planted", "semistable"])
def test_tower_rank_two_exact_contract(N: int, regime: str):
    E_k = Fraction(4)
    ring, G, _ = generate_rank_two_instance(N, r=64, E_kappa=E_k, regime=regime, seed=100 + 10 * N + (0 if regime == "planted" else 1))
    res = tower_rank_two(ring, G, E_k, deadline=time.perf_counter() + 25.0)
    assert res.kind != "timeout", f"Tower RankTwo_{N} timed out"
    assert res.verified, f"Tower RankTwo_{N} failed verification in regime={regime}"
    assert verify_rank_two_output(ring, G, E_k, res)
    if N >= 2:
        assert res.recursive_calls >= 1
