"""Find the two Gram weights numerically, then verify all quartic coefficients over Q."""
from itertools import combinations

import cvxpy as cp
import sympy as sp

from degalaxify.hitchin_arakelov import TRIPLES_6, hitchin_operator_exact


def check():
    w = sp.symbols("w:20")
    pairs = list(combinations(range(6), 2))
    contraction = sp.zeros(6, len(pairs))
    for coefficient, triple in zip(w, TRIPLES_6):
        for pos, i in enumerate(triple):
            pair = triple[:pos] + triple[pos+1:]
            contraction[i, pairs.index(pair)] = (-1)**pos * coefficient
    norm_sq = sum(x*x for x in w)
    gram = contraction * contraction.T - sp.eye(6)*norm_sq/2
    hitchin = sp.Matrix(hitchin_operator_exact(w))
    polynomials = [
        sum(gram[i, i]**2 for i in range(6)),
        sum(gram[i, j]**2 for i, j in pairs),
        3*norm_sq**2/2 - sum(x*x for x in hitchin),
    ]
    diagonal, off_diagonal, target = [sp.Poly(p, *w).as_dict() for p in polynomials]
    monomials = set(diagonal) | set(off_diagonal) | set(target)
    rows = {(diagonal.get(k, 0), off_diagonal.get(k, 0), target.get(k, 0)) for k in monomials}

    weights = cp.Variable(2)
    constraints = [cp.diag(weights) >> 0]
    constraints.extend(float(a)*weights[0] + float(b)*weights[1] == float(c) for a, b, c in rows)
    problem = cp.Problem(cp.Minimize(0), constraints)
    problem.solve(solver="CLARABEL")
    if problem.status != cp.OPTIMAL:
        raise ArithmeticError(problem.status)
    if any(a + 2*b != c for a, b, c in rows):
        raise ArithmeticError("rational Gram decomposition failed")
    print(f"{problem.status}: {weights.value}; exact weights (1, 2), "
          f"{len(target)} nonzero quartic coefficients, 21 weighted squares")


if __name__ == "__main__":
    check()
