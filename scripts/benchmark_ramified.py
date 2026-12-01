"""Compare the Phase 4 module certifier with the Phase 3 real-prime certifier."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from degalaxify.arakelov_plucker import precondition_module_full_unit, synthesize_filtration_field_semistable
from degalaxify.crypto_instances import generate_ntru_random
from degalaxify.lattice import from_cyclotomic_module
from degalaxify.lean_export import certify_ramified


def benchmark(n, m, seed, q=257):
    one, zero = [1] + [0]*(n-1), [0]*n
    basis = ([[one, zero], [zero, one]] if seed is None
             else generate_ntru_random(n, q, seed).basis_R)
    start = perf_counter()
    modifications = certify_ramified(n, basis, m)
    ramified_seconds = perf_counter() - start
    bounds = [w.norm_bound for _, w in modifications]

    parent = from_cyclotomic_module(n, basis)
    start = perf_counter()
    if seed is not None and m == 2:
        parent = precondition_module_full_unit(parent).lattice_pre
    old, _ = synthesize_filtration_field_semistable(parent, m, fast_mode=True)
    old_seconds = perf_counter() - start
    return dict(family="R_oplus_R" if seed is None else "NTRU", n=n, m=m, seed=seed,
                q=None if seed is None else q, ramified_cleared=sum(r <= 1 for r in bounds),
                ramified_s=ramified_seconds, ramified_bounds=list(map(str, bounds)),
                real_prime_cleared=old.subspaces_clearing, real_prime_total=old.num_subspaces,
                real_prime_s=old_seconds, speedup=old_seconds/ramified_seconds)


def tree_comparison(n, q, seed):
    from degalaxify.arakelov_plucker import witness_compression_stats
    from degalaxify.padic_tree import certify_tree, exact_line_minimum
    one, zero = [1] + [0]*(n-1), [0]*n
    basis = ([[one, zero], [zero, one]] if seed is None else generate_ntru_random(n, q, seed).basis_R)
    truth = None
    if seed is not None:
        start = perf_counter()
        minimum = exact_line_minimum(n, basis)
        truth = dict(**asdict(minimum), ratio=str(minimum.margin_ratio), seconds=perf_counter() - start)
    old = benchmark(n, 1, seed, q)

    def method(total, cleared, seconds, depth, tested):
        return dict(leaves=total, cleared=cleared, seconds=seconds, depth=depth, tested=tested)

    real_lines = old['real_prime_total']
    results = {
        'GL2_t1': method(3, old['ramified_cleared'], old['ramified_s'], 1, 3),
        'real_prime': method(real_lines, old['real_prime_cleared'], old['real_prime_s'], 1, real_lines),
    }
    for label, low, high in [('GL4_t1', 1, 1), ('GL4_t2', 2, 2), ('adaptive', 1, 6)]:
        start = perf_counter()
        leaves = certify_tree(n, basis, max_depth=high, min_depth=low)
        elapsed = perf_counter() - start
        tested = {leaf.path[:k] for leaf in leaves for k in range(low, len(leaf.path) + 1)}
        depth = max(len(leaf.path) for leaf in leaves)
        info = method(len(leaves), sum(leaf.cleared for leaf in leaves), elapsed, depth, len(tested))
        info['frontier'] = [{'path': list(leaf.path), 'bound': str(leaf.witness.norm_bound)} for leaf in leaves]
        results[label] = info
    return dict(n=n, q=q if seed is not None else None, seed=seed, truth=truth, methods=results,
                compression_per_leaf=witness_compression_stats(4, 2, n // 2, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tree", action="store_true", help="run the Phase 4.5 depth and preconditioner comparison")
    args = parser.parse_args()
    if args.tree:
        rows = [tree_comparison(n,q,s) for n,q,s in [(4,257,None),(8,257,None),(16,257,None),
                (4,257,910),(4,257,901),(4,769,902),(8,257,1106)]]
    else:
        rows = [benchmark(n, m, seed) for n, m, seed in
            [(4, 1, None), (8, 1, None), (16, 1, None), (4, 1, 910), (4, 2, 910)]]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
