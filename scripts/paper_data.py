"""Publication data derived from the four experiment ledgers. All times here are archival."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import tomllib

from audit_lean import ALLOWED, declarations

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
LEAN = ROOT / "lean" / "DeGalaxify"
METHODS = {
    "lll": "LLL",
    "plucker_scalar_bkz10": "Scalar 10",
    "bkz10": "Base 10",
    "plucker_bkz10": "Multi-place 10",
    "bkz16": "Base 16",
    "plucker_bkz16": "Multi-place 16",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def close(a, b, detail):
    require(math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12), detail)


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return dict(sorted(groups.items()))


def values(rows, col):
    return [x[col] for x in rows]


def theta(N):
    return (17 * N * math.sqrt(math.log(2 * N**2))) ** 4


def gaussian_count(d):
    row = [1]
    for n in range(1, d + 1):
        row = [1] + [row[j - 1] + 2**j * row[j] for j in range(1, n)] + [1]
    return sum(row[1:-1])


def author():
    with (ROOT / "pyproject.toml").open("rb") as f:
        names = [p["name"] for p in tomllib.load(f)["project"].get("authors", []) if p.get("name")]
    if names:
        return ", ".join(names)
    try:
        return (
            subprocess.check_output(
                ["git", "config", "user.name"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "Project contributors"
        )
    except (OSError, subprocess.CalledProcessError):
        return "Project contributors"


def verify_tree(frontier):
    leaves = {tuple(x["path"]): Fraction(x["bound"]) for x in frontier}
    require(len(leaves) == len(frontier), "duplicate tree leaf")
    require(
        all(p and p[0] in range(3) and all(b in (0, 1) for b in p[1:]) for p in leaves),
        "invalid residue digits",
    )
    require(
        all(p[:i] not in leaves for p in leaves for i in range(1, len(p))), "overlapping leaves"
    )
    require(
        sum(Fraction(1, 3 * 2 ** (len(p) - 1)) for p in leaves) == 1, "incomplete primitive cover"
    )
    return leaves


class PublicationData:
    def __init__(self):
        def ledger(stem):
            return json.loads((ROOT / "results" / (stem + ".json")).read_text())

        one, two, three, self.lean = map(
            ledger, ("metrics", "phase2_metrics", "phase3_metrics", "lean_metrics")
        )
        self._verification()
        self._rank_two(one["stage_1_track_a"], three["stage2_breakthrough2"])
        self._certificates(
            one["stage_2_1_certificates"], two["pillar1_plucker_sos"], three["stage1_breakthrough1"]
        )
        self._trees()
        self._bkz(two["pillar2_exterior_bkz"]["raw_tasks"])
        self._hunts(two["pillar3_arakelov_hunt"], three["stage3_breakthrough3"])

    def _verification(self):
        lean = self.lean
        audit = lean["axiom_audit"]
        self.sources = {}
        for f in sorted(LEAN.glob("*.lean")):
            for name in declarations([f])[1]:
                self.sources[name] = f
        require(
            set(self.sources) == set(audit["ledger"]),
            "named declarations differ from the source tree",
        )
        for key, count in [("ledger", "declarations"), ("kernel_ledger", "kernel_declarations")]:
            require(len(audit[key]) == audit[count] and set(audit["allowlist"]) == ALLOWED, key)
            require(
                all(set(ax) <= ALLOWED for ax in audit[key].values()), f"{key} has forbidden axioms"
            )
        require(
            set(self.sources) <= set(audit["kernel_ledger"]),
            "kernel audit omits named declarations",
        )
        for item in lean["phase4_5"]["theorems"]:
            require(item["statement"] in self.sources[item["name"]].read_text(), item["name"])
        for file, key in [
            ("ReferenceInstances", "reference_lean_sha256"),
            ("VerifiedInstances", "generated_lean_sha256"),
        ]:
            require(
                sha256((LEAN / (file + ".lean")).read_bytes()).hexdigest() == lean[key],
                file + " changed",
            )
        reference = (LEAN / "ReferenceInstances.lean").read_text()
        for row in lean["families"]:
            a, b = map(Fraction, row["gamma"])
            norm = a * a - 2 * b * b
            ratio = norm ** row["delta"] * Fraction(row["parent_norm"]) ** (row["m"] * row["g"])
            require(
                f"namespace {row['name']}\n" in reference
                and row["N"] == 2
                and a > 0
                and norm > 0
                and 0 < ratio == Fraction(row["ratio"]) <= 1,
                "invalid reference family " + row["name"],
            )
        sos = lean["hitchin_sos"]
        require(
            sos["exists"]
            and sos["rational_identity_checked_in_lean"]
            and sos["quadratic_monomials"] == math.comb(math.comb(6, 3) + 1, 2)
            and (sos["squares_diagonal"], sos["squares_off_diagonal"], sos["weights"])
            == (6, math.comb(6, 2), [1, 2]),
            "Hitchin contraction dimensions or SOS weights",
        )
        require(
            lean["toolchain"] == (LEAN.parent / "lean-toolchain").read_text().strip(),
            "toolchain drift",
        )
        dep = next(
            x
            for x in json.loads((LEAN.parent / "lake-manifest.json").read_text())["packages"]
            if x["name"] == "mathlib"
        )
        require(
            dep["rev"] == dep["inputRev"] == lean["mathlib_commit"]
            and lean["toolchain"].endswith(":" + lean["mathlib_tag"]),
            "Mathlib pin",
        )
        for s in lean["stages"].values():
            require(
                s["exit_code"] == 0 and s["seconds"] > 0 and s["peak_tree_rss_bytes"] > 0,
                "gate stage",
            )
        close(
            sum(s["seconds"] for s in lean["stages"].values()),
            lean["totals"]["seconds"],
            "gate time",
        )
        require(
            max(s["peak_tree_rss_bytes"] for s in lean["stages"].values())
            == lean["totals"]["peak_tree_rss_bytes"],
            "gate RSS",
        )
        check = lean["phase4_5"]["verification"]
        require(
            check["passed"]
            and not check["disallowed_axioms"]
            and all(
                check[k] == 0
                for k in ("unsafe_declarations", "proof_placeholders", "custom_axioms")
            )
            and lean["phase4_5"]["build_warnings"] == 0,
            "verification status",
        )

    def theorem(self, name):
        matches = [(n, f) for n, f in self.sources.items() if n == name or n.endswith("." + name)]
        require(len(matches) == 1, "missing or ambiguous Lean declaration " + name)
        full, file = matches[0]
        bare = full.split(".")[-1]
        match = re.search(
            r"^(?:theorem|lemma)\s+" + re.escape(bare) + r"\b([\s\S]*?)\s*:=\s*by",
            file.read_text(),
            re.M,
        )
        require(match is not None, "cited name has no theorem body " + full)
        return full, file, match.group(0).rsplit(":=", 1)[0].strip()

    def _rank_two(self, stage, large):
        self.direct = {}
        for (solver, N), rows in group(stage["raw"], "solver", "N").items():
            s = stage["summary"][solver][str(N)]
            require(
                len(rows) == s["total_instances"]
                and sum(values(rows, "verified")) == s["verified_count"],
                "direct/tower verification",
            )
            require(s["timeouts"] == 0, "unexpected timeout")
            forms = [r for r in rows if r["alpha_emp"] is not None]
            semi = [r for r in rows if r["regime"] == "semistable"]
            for key, value in [
                ("alpha_median", median(values(forms, "alpha_emp"))),
                ("alpha_max", max(values(forms, "alpha_emp"))),
                ("mean_time_ms", mean(values(rows, "runtime_ms"))),
                ("median_time_ms", median(values(rows, "runtime_ms"))),
                ("semistable_mean_time_ms", mean(values(semi, "runtime_ms"))),
                ("mean_recursive_calls", mean(values(rows, "recursive_calls"))),
                ("theta0_4_bound", theta(N)),
            ]:
                close(s[key], value, f"{solver} N={N} {key}")
            self.direct[solver, N] = s
        self.micro = {r["N"]: r for r in large["exact_primitives"]}
        self.nist, self.units = {}, {}
        for (N,), rows in group(large["rank_two_nist"], "N").items():
            require(
                all(r["verified_scalar"] and r["verified_field"] and r["n"] == 2 * N for r in rows),
                "rank two contract",
            )
            for row in rows:
                close(row["theta0_4_bound"], theta(N), "NIST comparator")
            mic = self.micro[N]
            require(
                mic["pd_exact_ok"]
                and mic["inv_exact_ok"]
                and mic["unit_log_rank"] == N - 1
                and mic["mat_dim"] == 2 * N,
                "exact primitives",
            )
            semi = [r for r in rows if r["regime"] == "semistable"]
            planted = [r for r in rows if r["regime"] == "planted"]
            require(
                all(r["kind"] == "form" for r in semi)
                and all(r["kind"] == "submodule" for r in planted),
                "output types",
            )
            self.nist[N] = dict(
                total=len(rows),
                semi=len(semi),
                planted=len(planted),
                seconds=median(values(rows, "runtime_ms")) / 1000,
                max_seconds=max(values(rows, "runtime_ms")) / 1000,
                semi_seconds=median(values(semi, "runtime_ms")) / 1000,
                scalar=median(values(semi, "alpha_emp")),
                scalar_max=max(values(semi, "alpha_emp")),
                field=median(values(semi, "alpha_arakelov")),
                field_max=max(values(semi, "alpha_arakelov")),
            )
            if N in (16, 32):
                for (skew,), samples in group(semi, "r").items():
                    paired = [s for s in samples if s.get("p1_alpha_emp") is not None]
                    require(
                        len(paired) == len(samples) and all(x["p1_verified"] for x in paired),
                        "unpaired unit comparison",
                    )
                    self.units[N, skew] = (
                        max(values(paired, "p1_alpha_emp")),
                        max(values(paired, "alpha_emp")),
                        max(values(paired, "alpha_arakelov")),
                        median(values(paired, "p1_runtime_ms")),
                        median(values(paired, "runtime_ms")),
                    )
        require(set(self.micro) == set(self.nist), "missing positivity timings")

    def _certificates(self, one, two, three):
        self.gaps = []
        for row in three["ntru_field_plucker"]:
            if (row["n"], row["m"]) != (16, 2):
                continue

            def matched(rows):
                hits = [r for r in rows if all(r[k] == row[k] for k in ("n", "q", "seed", "m"))]
                require(len(hits) == 1, "unpaired NTRU gap")
                return hits[0]

            p1 = matched(one["ntru_certs"])
            p2 = matched(two["ntru_plucker_sos"])
            require(
                p1["verified"] and p2["plucker_verified"] and row["verified_field"],
                "unverified certificate",
            )
            close(p2["eta_plucker_g2"], row["eta_scalar_p2"], "cross-phase scalar gap")
            self.gaps.append(
                (row["q"], row["seed"], p1["eta_cert_g2"], p2["eta_plucker_g2"], row["eta_field"])
            )
        self.gaps.sort()
        c = three["rank2_field_plucker"]
        self.generic = min(
            (x for x in c if x["family"] == "generic_semistable" and (x["N"], x["m"]) == (4, 4)),
            key=lambda x: x["eta_field"],
        )
        require(
            self.generic["clears_ln2_2N_exact"] and self.generic["verified_field"],
            "generic threshold",
        )
        close(
            self.generic["threshold_ln2_2N"],
            math.log(2) / (2 * self.generic["N"]),
            "generic cutoff",
        )
        self.hexagonal = next(
            x for x in c if x["family"] == "hexagonal_A2" and (x["N"], x["m"]) == (2, 2)
        )
        self.hexgap = self.lean["hexagonal_A2_log_gap_approx"]
        close(self.hexagonal["eta_field"], self.hexgap, "hexagonal gap")
        require(
            self.hexgap < Fraction(self.lean["hexagonal_A2_lean_strict_upper"]),
            "strict hexagonal bound",
        )
        self.legacy = next(
            x for x in three["ntru_filtration_65"] if x["seed"] == 910 and x["m"] == 1
        )

    def _trees(self):
        lean = self.lean
        self.counts = {r["dimension"]: r["proper_nonzero"] for r in lean["subspace_counts"]}
        require(all(gaussian_count(n) == v for n, v in self.counts.items()), "Gaussian counts")
        self.reduction = Fraction(self.counts[10], self.counts[5])
        require(self.reduction == Fraction(lean["rank_five_reduction_ratio"]), "rank-five ratio")
        self.bench = lean["phase4_5"]["benchmark"]
        self.seeds = {r["seed"]: r for r in self.bench if r["seed"] is not None}
        for row in self.bench:
            for method, result in row["methods"].items():
                require(
                    0 <= result["cleared"] <= result["leaves"] and result["seconds"] > 0,
                    "invalid tree counts",
                )
                if "frontier" in result:
                    bounds = verify_tree(result["frontier"])
                    require(
                        (len(bounds), sum(v <= 1 for v in bounds.values()), max(map(len, bounds)))
                        == (result["leaves"], result["cleared"], result["depth"]),
                        method + " tree mismatch",
                    )
            if row["truth"]:
                truth = row["truth"]
                require(
                    truth["parent_gram_det"] == row["q"] ** (2 * row["n"])
                    and Fraction(truth["ratio"])
                    == Fraction(truth["gram_det"] ** 2, truth["parent_gram_det"]),
                    "enumeration determinant mismatch",
                )
        row = self.seeds[910]
        self.leaves = verify_tree(row["methods"]["adaptive"]["frontier"])
        expected = {
            tuple(t["path"]): Fraction(t["exact_bound_fourth_power"])
            for t in lean["phase4_5"]["seed910_frontier"]
        }
        source = (LEAN / "VerifiedInstances.lean").read_text()
        require(
            self.leaves == expected
            and max(self.leaves.values()) <= 1
            and {"".join(map(str, p)) for p in self.leaves}
            == set(re.findall(r"^namespace Leaf([012]+)$", source, re.M)),
            "Lean/Python leaf frontier mismatch",
        )
        require(
            (self.legacy["subspaces_clearing"], self.legacy["num_subspaces"])
            == (row["methods"]["real_prime"]["cleared"], row["methods"]["real_prime"]["leaves"]),
            "legacy seed 910",
        )
        comp = row["compression_per_leaf"]

        def triangular(n):
            return n * (n + 1) // 2

        m = math.ceil(12 * 4**2 * 2 * math.log(8 * 4 * 2**2))
        rank = (m + 1) * (m + 2) ** 2 * (m + 3) // 12
        require(
            (comp["m_paper"], comp["RN_paper"], comp["RN_actual"]) == (m, 2 * rank, 12),
            "Weyl dimension",
        )
        self.compression = Fraction(triangular(2 * rank), triangular(comp["RN_actual"]))
        close(
            float(self.compression), comp["entry_compression_ratio"], "symmetric entry compression"
        )

    def _bkz(self, rows):
        self.recovery = group(rows, "n", "method")
        self.rho = group(rows, "n", "method", "target_rho")
        for (n, m), runs in self.recovery.items():
            require(
                m in METHODS and all(r["q"] == 3329 and r["N"] * 2 == n for r in runs),
                "unexpected BKZ setup",
            )
            seeds = set(values(runs, "seed"))
            require(
                len(seeds) == len(runs) and seeds <= set(values(self.recovery[n, "lll"], "seed")),
                "planted seed pairing",
            )
        self.inflation = {
            m: mean(values(self.recovery[64, m], "last_tau"))
            for m in ("plucker_scalar_bkz10", "plucker_bkz10")
        }

    def _hunts(self, two, three):
        self.orbits = three["hitchin_d6"]
        require(
            self.orbits["theorem_verified"] and self.orbits["exact_violations_of_half_ln2"] == 0,
            "Hitchin samples",
        )
        self.skew = two["hunt_3a"]["tightest_nontrivial_gap"]
        close(self.skew, -math.log(3) / 2, "rank-six bivector ceiling")
        self.hunts = []

        def add(label, starts, audited, maximum, found, top):
            require(
                not found and all(not r["exact_violates"] for r in top) and round(maximum, 6) == 0,
                label + " frontier",
            )
            self.hunts.append((label, starts, audited, maximum, [r["exact_gap"] for r in top]))

        for key, label in [
            ("hunt_3b", "Exterior square, rank 5"),
            ("hunt_3c", "Tensor, ranks 3 and 4"),
        ]:
            d = two[key]
            add(
                label,
                d["num_starts"],
                d["num_starts"],
                d["supremum_exact_gap"],
                d["counterexample_found"],
                d["top_audits"],
            )
        w = three["hunt_3a_wedge3"]
        for n in (6, 7):
            add(
                f"Exterior cube, rank {n}",
                w[f"starts_d{n}"],
                w[f"starts_d{n}"],
                w[f"d{n}_max_gap_all"],
                w["exact_counterexamples_found"],
                w[f"top_d{n}_audits"],
            )
        for key, label in [
            ("hunt_3b_bost_O2", "Two-place tensor"),
            ("hunt_3c_andre_O2", "Two-place exterior square"),
        ]:
            v = three[key]
            add(
                label,
                v["num_starts"],
                v["exact_audited"],
                v["max_gap_all"],
                v["exact_counterexamples_found"],
                v["top_audits"],
            )


def clearance(result):
    return f"{result['cleared']}/{result['leaves']}"


def score(rows):
    return f"{sum(values(rows, 'recovered'))}/{len(rows)}"


def margin(row):
    return math.log(Fraction(row["truth"]["ratio"])) / (2 * row["n"])


def witness_path(row):
    """Reduce a primitive generator down the recorded tree using exact division by 1-x."""
    n = row["n"]
    u = row["truth"]["generator"]
    a, b = u[:n], u[n:]
    if sum(a) % 2:
        digit = 2 if sum(b) % 2 else 0
    else:
        require(sum(b) % 2, "generator is imprimitive")
        a, b = b, a
        digit = 1
    path = (digit,)
    leaves = verify_tree(row["methods"]["adaptive"]["frontier"])
    diagonal = digit == 2
    while path not in leaves:
        c = [y - x if diagonal else y for x, y in zip(a, b)]
        double = c[0] - sum(c[1:])
        require(double % 2 == 0, "nonintegral residue lift")
        b = [double // 2]
        for z in c[1:]:
            b.append(b[-1] + z)
        diagonal = bool(sum(b) % 2)
        path += (int(diagonal),)
    require(leaves[path] > 1, "destabilizer in cleared leaf")
    return "".join(map(str, path))
