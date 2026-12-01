"""Check the publication against the archived experiments and build the preprint."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timezone
from fractions import Fraction
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from textwrap import wrap
import tomllib
from urllib.parse import unquote

from paper_data import (
    METHODS,
    PAPER,
    ROOT,
    PublicationData,
    author,
    clearance,
    margin,
    require,
    score,
    theta,
    witness_path,
)

TITLE = (
    "Concrete De-Galaxification, Arakelov–Plücker Certificates, and Machine-Checked "
    "Exterior Slope Bounds for Cyclotomic Module Lattices"
)
SIGNATURES = {
    "Pfaffian": "pfaffian_exterior_slope_unconditional",
    "Hitchin": "hitchin_exterior_slope_unconditional",
    "Seed": "NTRU_seed910_semistable",
}


def sci(x):
    a, b = f"{x:.2e}".split("e")
    return rf"{a}\times 10^{{{int(b)}}}"


def tex_escape(text):
    special = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(special.get(c, c) for c in str(text))


def tex_metrics(d):
    lean = d.lean
    N = max(d.nist)
    end = d.nist[N]
    s = d.seeds[910]
    a = s["methods"]["adaptive"]
    aus = lean["axiom_audit"]
    measured = lean["totals"]
    recovery_degrees = sorted({n for n, _ in d.recovery})
    high = recovery_degrees[-1]
    inputs = d.recovery[high, "bkz10"]
    vals = dict(
        Author=tex_escape(author()),
        Date=date.fromisoformat(lean["date"]).strftime("%d %B %Y").lstrip("0"),
        Degree=2 * N,
        Places=N,
        PD=f"{d.micro[N]['fast_exact_pd_ms']:.1f}",
        Theory=sci(theta(N)),
        Alpha=f"{end['field']:.1f}",
        Worst=f"{end['field_max']:,.1f}",
        Seconds=f"{end['seconds']:.2f}",
        Advantage=sci(theta(N) / end["field_max"]),
        Contracts=sum(r["total"] for r in d.nist.values()),
        Tests=lean["test_count"],
        Named=f"{aus['declarations']:,}",
        Kernel=f"{aus['kernel_declarations']:,}",
        Tag=lean["mathlib_tag"],
        Commit=lean["mathlib_commit"],
        Python=lean["python"],
        RSS=f"{measured['peak_tree_rss_bytes'] / 1e6:,.1f}",
        Gate=f"{measured['seconds']:.2f}",
        CountBig=f"{d.counts[10]:,}",
        CountSmall=d.counts[5],
        Reduction=f"{float(d.reduction):,.2f}",
        References=len(lean["families"]),
        Squares=lean["hitchin_sos"]["squares_diagonal"]
        + lean["hitchin_sos"]["squares_off_diagonal"],
        Hex=f"{d.hexgap:.5f}",
        Generic=f"{d.generic['eta_field']:.5f}",
        Cutoff=f"{d.generic['threshold_ln2_2N']:.5f}",
        Comp=sci(float(d.compression)),
        MPaper=s["compression_per_leaf"]["m_paper"],
        BigOrder=f"{s['compression_per_leaf']['RN_paper']:,}",
        LeafTime=f"{a['seconds']:.2f}",
        LeafCount=a["leaves"],
        Depth=a["depth"],
        Nodes=a["tested"],
        Paths=", ".join("".join(map(str, p)) for p in sorted(d.leaves)),
        Margin=f"{margin(s):+.4f}",
        Adaptive=clearance(a),
        Legacy=clearance(s["methods"]["real_prime"]),
        Horizon=clearance(d.seeds[1106]["methods"]["adaptive"]),
        MaxDepth=lean["phase4_5"]["benchmarked_max_depth"],
        ScalarTau=f"{d.inflation['plucker_scalar_bkz10']:.3f}",
        FieldTau=f"{d.inflation['plucker_bkz10']:.2f}",
        RecoveryLow=recovery_degrees[0],
        RecoveryHigh=high,
        RecoveryModulus=inputs[0]["q"],
        BaseDimension=4 * inputs[0]["N"],
        ExteriorDimension=math.comb(4, 2) * inputs[0]["N"],
        SmallBase=score(d.recovery[64, "bkz10"]),
        SmallWedge=score(d.recovery[64, "plucker_bkz10"]),
        BigBase=score(d.recovery[128, "bkz10"]),
        BigWedge=score(d.recovery[128, "plucker_bkz10"]),
        OrbitRuns=d.orbits["num_starts_audited"],
    )
    r = s["methods"]["real_prime"]
    vals["Missed"] = r["leaves"] - r["cleared"]
    return vals


def tables(d):
    # Only row bodies are generated. Captions and column semantics live with the tables.
    legacy = []
    for (method, N), s in d.direct.items():
        legacy.append(
            [
                N,
                method,
                f"{s['verified_count']}/{s['total_instances']}",
                f"{s['mean_time_ms']:.1f}",
                f"{s['semistable_mean_time_ms']:.1f}",
                f"{s['alpha_median']:.2f}",
                f"{s['alpha_max']:.2f}",
                f"{s['mean_recursive_calls']:.1f}",
            ]
        )
    large = []
    micro = []
    for N, s in d.nist.items():
        v = d.micro[N]
        large.append(
            [
                N,
                s["planted"],
                s["semi"],
                f"{s['seconds']:.2f}",
                f"{s['max_seconds']:.2f}",
                f"{s['scalar']:.2f}",
                f"{s['scalar_max']:.2f}",
                f"{s['field']:.2f}",
                f"{s['field_max']:.2f}",
            ]
        )
        micro.append(
            [
                N,
                v["mat_dim"],
                v["unit_log_rank"],
                f"{v['balancer_init_ms']:.2f}",
                f"{v['fast_exact_norm_ms']:.3f}",
                v["norm_bits"],
                f"{v['fast_exact_pd_ms']:.2f}",
            ]
        )
    unit = [
        [n, r, f"{a:.2f}", f"{b:.2f}", f"{c:.2f}", f"{t0:.0f}", f"{t1:.0f}", f"{t0 / t1:.2f}"]
        for (n, r), (a, b, c, t0, t1) in d.units.items()
    ]
    gap = [
        [q, seed, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{x / y:.1f}", f"{x / z:.1f}"]
        for q, seed, x, y, z in d.gaps
    ]
    tree = []
    timings = []
    truth = []
    for row in d.bench:
        m = row["methods"]
        a = m["adaptive"]
        label = row["seed"] or r"$R\oplus R$"
        methods = ("GL2_t1", "GL4_t1", "GL4_t2", "adaptive", "real_prime")
        tree.append([label, row["n"]] + [clearance(m[k]) for k in methods] + [a["depth"]])
        timings.append(
            [label, row["n"]] + [f"{m[k]['seconds']:.2f}" for k in methods] + [a["tested"]]
        )
        if row["truth"]:
            t = row["truth"]
            truth.append(
                [
                    row["seed"],
                    row["q"],
                    row["n"],
                    t["gram_det"],
                    t["radius_squared"],
                    t["vectors"],
                    f"{margin(row):+.6f}",
                ]
            )
    rec = []
    perrho = []
    for n in sorted({n for n, _ in d.recovery}):
        keys = [key for key in METHODS if (n, key) in d.recovery]
        for rho in sorted({rho for (dim, _, rho) in d.rho if dim == n}):
            perrho.append(
                [n, f"{rho:.2f}"]
                + [score(d.rho[n, key, rho]) if key in keys else "---" for key in METHODS]
            )
        rec.append(
            [n, "All"] + [score(d.recovery[n, key]) if key in keys else "---" for key in METHODS]
        )
    hunts = [
        [label, starts, checked, f"{abs(mx) if abs(mx) < 1e-12 else mx:.6f}", len(w)]
        for label, starts, checked, mx, w in d.hunts
    ]
    gate = [
        [
            k.replace("_", r"\_"),
            f"{v['seconds']:.2f}",
            f"{v['peak_tree_rss_bytes'] / 1e6:,.1f}",
            v["exit_code"],
        ]
        for k, v in d.lean["stages"].items()
    ]
    audit = d.lean["axiom_audit"]
    named, kernel = (
        Counter(tuple(sorted(deps)) for deps in audit[k].values())
        for k in ("ledger", "kernel_ledger")
    )
    axioms = [
        [
            ", ".join(r"\texttt{" + name + "}" for name in deps) or "None",
            f"{named[deps]:,}",
            f"{kernel[deps]:,}",
        ]
        for deps in sorted(kernel, key=lambda x: (len(x), x))
    ]
    families = [
        [
            tex_escape(x["name"]),
            x["N"],
            x["delta"],
            x["g"],
            x["m"],
            x["weyl_rank"],
            "$=1$" if Fraction(x["ratio"]) == 1 else "$<1$",
        ]
        for x in d.lean["families"]
    ]
    orbit = [
        (
            name,
            f"{d.orbits['max_gap_by_orbit'][key]:.6f}",
            d.orbits["best_witness_by_orbit"][key]["lambda"],
        )
        for key, name in [
            ("rank5", "Rank five"),
            ("hitchin_pos", "Positive stable"),
            ("nilpotent", "Full support, nilpotent"),
            ("hitchin_neg", "Negative stable"),
        ]
    ]
    generators = []
    for row in d.seeds.values():
        if Fraction(row["truth"]["ratio"]) < 1:
            coords = row["truth"]["generator"]
            n = row["n"]
            pair = ["$(" + ",".join(map(str, x)) + ")$" for x in (coords[:n], coords[n:])]
            generators.append([row["seed"], *pair, witness_path(row)])
    leaves = [
        ["".join(map(str, p)), len(p), math.ceil(1000 * bound)]
        for p, bound in sorted(d.leaves.items())
    ]
    return dict(
        Legacy=legacy,
        Large=large,
        Units=unit,
        Primitives=micro,
        Gaps=gap,
        Trees=tree,
        TreeTimes=timings,
        Truth=truth,
        Recovery=rec,
        Rhos=perrho,
        Hunts=hunts,
        Gate=gate,
        Axioms=axioms,
        Families=families,
        Orbits=orbit,
        Generators=generators,
        Leaves=leaves,
    )


def signature(d, name):
    _, _, sig = d.theorem(name)
    symbols = {
        "ℕ": "mathbb N",
        "ℤ": "mathbb Z",
        "ℝ": "mathbb R",
        "→": "to",
        "∀": "forall",
        "≤": "le",
        "≠": "ne",
        "ᵀ": "{}^{\\mathsf T}",
        "∧": "land",
        "₃": "{}_{3}",
        "₈": "{}_{8}",
        "ᵥ": "{}_{v}",
        "×": "times",
        "⇒": "Rightarrow",
        "∈": "in",
    }
    lines = []
    for line in sig.splitlines():
        for part in wrap(
            line,
            92,
            replace_whitespace=False,
            drop_whitespace=True,
            subsequent_indent="        ",
            break_long_words=False,
        ):
            val = "".join(
                (r"\ensuremath{" + ("\\" if sym[0] != "{" else "") + sym + "}")
                if (sym := symbols.get(c))
                else (r"\hspace*{.52em}" if c == " " else tex_escape(c))
                for c in part
            )
            lines.append(val)
    return (
        "\\par\\begingroup\\ttfamily\\scriptsize\\raggedright\n"
        + r"\\ ".join(lines)
        + "\\par\\endgroup"
    )


def macrofile(d, vals):
    parts = [
        "% Generated by scripts/build_paper_artifacts.py from the archived ledgers and Lean sources."
    ]
    for key, value in vals.items():
        parts.append(r"\expandafter\def\csname dgMetric" + key + r"\endcsname{" + str(value) + "}")
    for key, rows in tables(d).items():
        body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
        parts.append(r"\newcommand{\rows" + key + "}{%\n" + body + "\n}")
    for k, v in SIGNATURES.items():
        parts.append(r"\newcommand{\sig" + k + "}{%\n" + signature(d, v) + "\n}")
    return "\n".join(parts) + "\n"


def link(d, name):
    _, path, _ = d.theorem(name)
    number = next(
        i
        for i, line in enumerate(path.read_text().splitlines(), 1)
        if re.match(r"^(?:theorem|lemma) " + re.escape(name) + r"\b", line)
    )
    return f"[{chr(96)}{name}{chr(96)}]({path.relative_to(ROOT)}#L{number})"


def md_sections(d, v):
    seeds = d.seeds
    a = seeds[910]["methods"]["adaptive"]

    def code(name):
        return f"[{name}](src/degalaxify/{name}.py)"

    exponent = math.floor(math.log10(d.compression))
    superscript = str(exponent).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    title = (
        f"{d.lean['test_count']} Python tests pass. Lean {d.lean['mathlib_tag']} and Mathlib {d.lean['mathlib_tag']} check "
        f"{v['Named']} named declarations and {v['Kernel']} kernel declarations with zero `sorry` placeholders, custom axioms or build warnings."
    )
    pitch = (
        f"The direct rank-two routine reached ring degree **{v['Degree']}** on controlled inputs. "
        f"For the bounded-rank NP ∩ coNP semistability problem, the seed-910 proof uses **{a['leaves']} leaves**. "
        f"Each leaf cuts the symmetric trace-matrix entry count by a factor greater than **10{superscript}** "
        "relative to the published sufficient exponent."
    )
    table = [
        "| Finding | Evidence | Implementation and proof |",
        "|---|---|---|",
        f"| Direct rank-two reduction | At real degree {max(d.nist)}, the median field factor was {v['Alpha']} and the maximum was {v['Worst']}. Median wall time was {v['Seconds']} s. | {code('nist_rank_two')} · {link(d, 'fast_exact_pd_sound')} · {link(d, 'traceForm_posDef_iff')} |",
        f"| Field-multiplier certificates | A positive multiplier at each place yields a bound in terms of its geometric mean. The hexagonal log gap was {v['Hex']}. | {code('arakelov_plucker')} · {link(d, 'arakelov_plucker_weak_duality_log')} · [reference instances](lean/DeGalaxify/ReferenceInstances.lean) |",
        f"| Ramified localization | Seed 910 cleared {clearance(a)} adaptive leaves at exponent one, up from {clearance(seeds[910]['methods']['GL4_t1'])} at depth one. | {code('padic_tree')} · {link(d, 'padic_tree_soundness')} · {link(d, 'NTRU_seed910_semistable')} |",
        f"| Classical exterior reduction | At degree 64, shaped and base BKZ-10 recovered {v['SmallWedge']} and {v['SmallBase']} planted lines. At degree 128 the counts were {v['BigWedge']} and {v['BigBase']}. | {code('exterior_bkz')} · [recovery ledger](results/phase2_metrics.json) · exterior metric identity {link(d, 'compound₂_gram')} |",
        f"| Integral exterior slopes | Every nonzero integral bivector and every nonzero integral trivector in dimension six obey the parent polygon upper bound. A nonvertex example separates lines from maximal slope. | {code('hitchin_arakelov')} · {link(d, 'pfaffian_exterior_slope_unconditional')} · {link(d, 'hitchin_exterior_slope_unconditional')} · {link(d, 'maximal_exterior_slope_eq_polygon')} |",
    ]
    stamp = f"The archived four-command run took **{d.lean['totals']['seconds'] / 60:.2f} min** and peaked at **{d.lean['totals']['peak_tree_rss_bytes'] / 1e9:.2f} GB** of sampled aggregate RSS on an {d.lean['hardware']}, using a warm Mathlib cache. [Stage-by-stage measurements](results/lean_metrics.json)"
    scope = (
        f"The library checks {v['References']} quadratic-field reference certificates, both trace positivity equivalences, "
        f"the rationally weighted {v['Squares']}-square Hitchin identity and the complete random seed-910 certificate. "
        f"General number-field product-formula and filtration index laws are explicit hypotheses. "
        f"Exact enumeration gives seed 1106 a positive margin of {margin(seeds[1106]):+.6f}, "
        f"while its depth-{v['MaxDepth']} field-certificate frontier cleared {v['Horizon']}. "
        f"{link(d, 'traceForm_posSemidef_iff')} · {link(d, 'hitchin_sos')} · [Frontiers and witnesses](results/PHASE4_5_SUMMARY.md)"
    )
    fence = chr(96) * 3
    cite = f"{fence}bibtex\n@misc{{degalaxifyfilt,\n  author = {{{author()}}},\n  title = {{{TITLE}}},\n  year = {{{d.lean['date'][:4]}}},\n  note = {{Research preprint and accompanying reproducibility package}}\n}}\n{fence}"
    return dict(
        status=title, pitch=pitch, findings="\n".join(table), scope=scope, gate=stamp, citation=cite
    )


def rendered_readme(d, vals):
    text = (ROOT / "README.md").read_text()
    entries = md_sections(d, vals)
    pattern = r"<!-- ledger:(\w+) -->\n.*?\n<!-- /ledger -->"
    require(
        Counter(re.findall(r"<!-- ledger:(\w+) -->", text)) == Counter(entries.keys()),
        "README metric markers",
    )
    return re.sub(
        pattern,
        lambda m: f"<!-- ledger:{m[1]} -->\n{entries[m[1]]}\n<!-- /ledger -->",
        text,
        flags=re.S,
    )


def check_narrative_numbers(d, manuscript, readme):
    """Keep empirical quantities in generated blocks, tables or metric macros."""
    body = manuscript.partition(r"\maketitle")[2]
    # Equations contain mathematical constants. Check the surrounding sentences,
    # including captions, independently of the TeX engine.
    body = re.sub(
        r"\\begin\{(equation|tabular|Verbatim)\}.*?\\end\{\1\}|\\\[.*?\\\]|\\\(.*?\\\)"
        r"|\\cite(?:\[[^\]]*\])?\{[^}]+\}|\\(?:repofile|lean|label|[cC]ref|texttt)\{[^}]*\}"
        r"|\\includegraphics\[[^\]]*\]\{[^}]*\}",
        " ",
        body,
        flags=re.S,
    )

    def seed(match):
        for number in match.groups():
            require(
                number is None or int(number) in d.seeds, "unknown publication seed " + match[0]
            )
        return "seed"

    body = re.sub(r"\bseeds?[- ](\d+)(?: and (\d+))?", seed, body, flags=re.I)
    body = re.sub(
        r"(?:Remark|Proposition|Theorem|Corollary|Théorème|Definition)~\d+\.\d+", "", body
    )
    body = re.sub(r"\b(?:Paper[ ~]1|Phase [123]|BKZ-(?:10|16))\b", "", body)
    plain = re.sub(
        r"<!-- ledger:\w+ -->.*?<!-- /ledger -->|~~~.*?~~~|\x60{3}.*?\x60{3}|\x60[^\x60]+\x60|\]\([^)]+\)",
        " ",
        readme,
        flags=re.S,
    )
    python_spec = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["requires-python"]
    plain = plain.replace("Python " + python_spec.removeprefix(">=") + " or later", "Python")
    plain = plain.replace("Paper 1", "Paper")
    for where, text in (("manuscript", body), ("README", plain)):
        numbers = re.findall(r"(?<![\w.])\d+(?:[,.]\d+)*(?![\w.])", text)
        require(not numbers, f"unbound numerical claim in the {where}: {numbers}")


def lint(d, vals, macros, readme, artifact_root, compiled):
    main = (PAPER / "main.tex").read_text()
    bib = (PAPER / "references.bib").read_text()
    bibkeys = re.findall(r"^@\w+\{([\w-]+),", bib, re.M)
    require(len(bibkeys) == len(set(bibkeys)), "duplicate BibTeX keys")
    texts = [main, macros]
    clean = "\n".join(re.sub(r"(?<!\\)%[^\n]*", "", t) for t in texts)
    envs = []
    for which, name in re.findall(r"\\(begin|end)\{([^}]+)\}", clean):
        if which == "begin":
            envs.append(name)
        else:
            require(envs and envs.pop() == name, "unbalanced environment " + name)
    require(not envs, "unclosed environments")
    for name, text in [("main", clean), ("bibliography", bib)]:
        depth = 0
        for m in re.finditer(r"(?<!\\)[{}]", text):
            depth += 1 if m[0] == "{" else -1
            require(depth >= 0, name + " has an extra closing brace")
        require(depth == 0, name + " has unbalanced braces")
    cited = {
        k.strip()
        for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", main)
        for k in group.split(",")
    }
    require(cited == set(bibkeys), f"bibliography coverage mismatch {set(bibkeys) ^ cited}")
    labels = re.findall(r"\\label\{([^}]+)\}", clean)
    require(len(labels) == len(set(labels)), "duplicate LaTeX label")
    for group in re.findall(r"\\(?:[cC]ref|ref|eqref)\{([^}]+)\}", clean):
        require(set(group.split(",")) <= set(labels), "unknown label " + group)
    for m in re.findall(r"\\M\{(\w+)\}", main):
        require(m in vals, "unknown metric " + m)
    for m in re.findall(r"\\(?:rows|sig)[A-Z][A-Za-z]*", main):
        require("{" + m + "}" in macros, "undefined generated table/signature " + m)
    names = set(re.findall(r"\\lean\{([\w.₀-₉]+)\}", main))
    checked_theorems = {d.theorem(name)[0] for name in names}
    for name in re.findall(r"^#check (DeGalaxify\.[\w.₀-₉]+)", main, re.M):
        checked_theorems.add(d.theorem(name)[0])
    for p in re.findall(r"\\repofile\{([^}]+)\}", main):
        require((ROOT / p).is_file(), "missing source path " + p)
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        require((artifact_root / "paper" / f).is_file(), "missing graphic " + f)
    for p in re.findall(r"\\input\{([^}]+)\}", main):
        require(p == "generated_macros.tex" or (PAPER / p).is_file(), "missing input " + p)
    # Decimal observations must be represented by macros. The exceptions are external
    # theorem/remark numbers, checked in the bibliography during manuscript preparation.
    prose = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^}]+\}|\\repofile\{[^}]+\}", "", main)
    external = {
        "23.8",
        "23.9",
        "25.1",
        "25.4",
        "25.17",
        "15.13",
        "7.1",
        "7.17",
        "24.5",
        "17.7",
        "5.7",
    }
    require(
        set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", prose)) <= external,
        "unbound decimal observation in manuscript",
    )
    require(
        set(re.findall(r"(?<![\w.])\d+/\d+(?![\w.])", prose)) <= {"1/2", "2/3", "3/4"},
        "unbound fraction in manuscript",
    )
    check_narrative_numbers(d, main, readme)
    # Check example commands and file names in prose as well as linked paths.
    texts = [main, readme, (PAPER / "README.md").read_text()]
    for text in texts:
        for module in re.findall(r"python -m (degalaxify\.[a-z_]+)", text):
            require((ROOT / "src" / (module.replace(".", "/") + ".py")).is_file(), module)
        for path in re.findall(
            r"(?<![\w/])((?:scripts|src/degalaxify|lean/DeGalaxify|results|docs/figures|paper/figures)/[\w./-]+\.(?:py|lean|tex|bib|json|pdf|png|md))\b",
            text,
        ):
            require(
                (ROOT / path).is_file() or (artifact_root / path).is_file(), "missing file " + path
            )
    for path, text in [(ROOT, readme), (PAPER, (PAPER / "README.md").read_text())]:
        for name, target in re.findall(r"!?\[([^\]\n]+)\]\(([^)\s]+)\)", text):
            if target.startswith(("https://", "#")):
                continue
            f, _, line = unquote(target).partition("#")
            actual = (path / f).resolve()
            require(
                actual.is_relative_to(ROOT)
                and (
                    actual.exists()
                    or (artifact_root / actual.relative_to(ROOT)).is_file()
                    or (not compiled and actual == PAPER / "main.pdf")
                ),
                "missing repository link " + target,
            )
            if line:
                require(re.fullmatch(r"L\d+", line), "unexpected line anchor " + target)
                source = actual.read_text().splitlines()[int(line[1:]) - 1]
                bare = name.strip(chr(96))
                full, declaration_path, _ = d.theorem(bare)
                require(
                    declaration_path == actual
                    and re.search(r"\b" + re.escape(bare) + r"\b", source),
                    "stale theorem link " + target,
                )
                checked_theorems.add(full)
    return len(checked_theorems), len(cited), len(labels)


def engine(name):
    path = shutil.which(name)
    if path:
        return path
    for folder in ("/Library/TeX/texbin", "/opt/homebrew/bin"):
        f = Path(folder) / name
        if os.access(f, os.X_OK):
            return str(f)
    return None


def compile_pdf(d, temp):
    pdflatex, bibtex = engine("pdflatex"), engine("bibtex")
    latexmk, tectonic = engine("latexmk"), engine("tectonic")
    if not any([latexmk, pdflatex, tectonic]):
        print("No TeX engine installed. Checking the source bundle.")
        return None
    for f in ("main.tex", "references.bib"):
        shutil.copy2(PAPER / f, temp / f)
    env = os.environ.copy()
    epoch = int(datetime.fromisoformat(d.lean["date"]).replace(tzinfo=timezone.utc).timestamp())
    env.update(SOURCE_DATE_EPOCH=str(epoch), FORCE_SOURCE_DATE="1", TZ="UTC")
    opts = ["-halt-on-error", "-interaction=nonstopmode", "-file-line-error", "-no-shell-escape"]
    if latexmk and pdflatex:
        cmds = [[latexmk, "-pdf", *opts, "main.tex"]]
    elif pdflatex and bibtex:
        tex = [pdflatex, *opts, "main.tex"]
        cmds = [tex, [bibtex, "main"], tex, tex]
    elif tectonic:
        cmds = [[tectonic, "--keep-logs", "--keep-intermediates", "main.tex"]]
    else:
        raise RuntimeError("PDF generation needs BibTeX alongside pdfLaTeX.")
    for cmd in cmds:
        run = subprocess.run(
            cmd,
            cwd=temp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        require(run.returncode == 0, "TeX command failed:\n" + run.stdout[-3600:])
    log = (temp / "main.log").read_text(errors="replace")
    require(
        not re.search(
            r"undefined (?:references|citations)|(?:Citation|Reference).*undefined|LaTeX Error|multiply defined|Rerun to get",
            log,
            re.I,
        ),
        "TeX has unresolved citations, references or errors",
    )
    require(
        not re.search(r"Overfull \\[hv]box", log),
        "Overfull boxes in manuscript:\n"
        + "\n".join(k for k in log.splitlines() if "Overfull" in k),
    )
    warnings = re.findall(
        r"^(?:LaTeX(?: Font)? Warning:|Package \S+ Warning:|pdfTeX warning|Missing character:).*",
        log,
        re.M,
    )
    blg = temp / "main.blg"
    if blg.is_file():
        warnings.extend(re.findall(r"^Warning--.*", blg.read_text(errors="replace"), re.M))
    require(not warnings, "TeX or BibTeX warnings:\n" + "\n".join(warnings))
    require(
        (temp / "main.bbl").is_file() and "\\bibitem" in (temp / "main.bbl").read_text(),
        "missing processed bibliography",
    )
    output = temp / "main.pdf"
    require(output.is_file(), "missing compiled PDF")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate in temporary storage and check committed artifacts",
    )
    parser.add_argument(
        "--refresh-readme",
        action="store_true",
        help="update marked README blocks after a ledger change",
    )
    opts = parser.parse_args()
    require(not (opts.refresh_readme and opts.check), "choose check or refresh")
    d = PublicationData()
    collected = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    count = re.search(r"(\d+) tests? collected\b", collected.stdout)
    require(
        count and int(count[1]) == d.lean["test_count"],
        "pytest collection and verification ledger disagree",
    )
    v = tex_metrics(d)
    md = rendered_readme(d, v)
    if opts.refresh_readme:
        (ROOT / "README.md").write_text(md)
    require(
        md == (ROOT / "README.md").read_text(),
        "README disagrees with ledgers. Run with --refresh-readme.",
    )
    with tempfile.TemporaryDirectory(prefix="degalaxify-paper-") as tempdir:
        temp = Path(tempdir)
        os.environ.setdefault("MPLCONFIGDIR", str(temp / "mpl"))
        os.environ.setdefault("XDG_CACHE_HOME", str(temp / "cache"))
        from paper_figures import NAMES, render

        os.environ["SOURCE_DATE_EPOCH"] = str(
            int(datetime.fromisoformat(d.lean["date"]).replace(tzinfo=timezone.utc).timestamp())
        )
        render(d, temp)
        macros = macrofile(d, v)
        (temp / "paper/generated_macros.tex").write_text(macros)
        paths = [Path("paper/generated_macros.tex")]
        for name in NAMES:
            paths.extend(
                [Path("paper/figures") / (name + ".pdf"), Path("docs/figures") / (name + ".png")]
            )
        pdf = compile_pdf(d, temp / "paper")
        counts = lint(d, v, macros, md, temp, pdf is not None)
        if pdf:
            paths.append(Path("paper/main.pdf"))
        for path in paths:
            dest = ROOT / path
            if opts.check:
                require(
                    dest.is_file() and (temp / path).read_bytes() == dest.read_bytes(),
                    "stale publication artifact " + str(path),
                )
            elif not dest.exists() or (temp / path).read_bytes() != dest.read_bytes():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(temp / path, dest)
        print(
            f"Four ledgers validated. {counts[0]} cited Lean theorem names, {counts[1]} bibliography keys, {counts[2]} labels."
        )
        print(
            f"Three figures in PDF and PNG. {'PDF compiled; citations and references resolved.' if pdf else 'Source validation passed.'}"
        )
        if opts.check:
            print(f"All {len(paths)} regenerated files match byte for byte.")


if __name__ == "__main__":
    main()
