"""Check project declarations against Lean's transitive axiom report."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

LEAN = Path(__file__).resolve().parents[1] / "lean"
AUDIT = LEAN / "DeGalaxify/AxiomAudit.lean"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def declarations(sources=None):
    modules, names = [], []
    if sources is None:
        sources = sorted(AUDIT.parent.rglob("*.lean"))
    for source in sources:
        if source == AUDIT:
            continue
        modules.append(".".join(source.relative_to(LEAN).with_suffix("").parts))
        scopes = []
        for line in source.read_text().splitlines():
            line = re.sub(r"^(?:@\[[^\]]*\]\s*)+", "", line)
            if re.search(r"\b(sorry|admit|sorryAx|unsafe)\b|^\s*(?:public |private )?axiom\s", line):
                raise ValueError(f"unverified declaration or tactic in {source.name}: {line}")
            if match := re.match(r"^(namespace|section)\s+(\S+)", line):
                kind, name = match.groups()
                scopes.append(name if kind == "namespace" else "")
            elif re.match(r"^end(?:\s|$)", line):
                scopes.pop()
            elif match := re.match(r"^(?:noncomputable )?(theorem|lemma|def|abbrev|structure|inductive)\s+([^\s({:]+)", line):
                kind, name = match.groups()
                names.append(".".join(filter(None, [*scopes, name])))
        if scopes:
            raise ValueError(f"unclosed scope in {source}")
    return modules, names


def audit_source(modules, names):
    kernel_check = """open Lean in
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  for (modName, modData) in env.header.moduleNames.zip env.header.moduleData do
    if (`DeGalaxify).isPrefixOf modName then
      for ci in modData.constants do
        let deps ← collectAxioms ci.name
        if ci.isUnsafe || deps.any (fun a => !(#[`propext, `Classical.choice, `Quot.sound].contains a)) then
          throwError "forbidden declaration {ci.name} with dependencies {deps}"
        let ax := String.intercalate ", " (deps.toList.map Name.toString)
        logInfo m!"kernel-declaration {ci.name} [{ax}]"
        count := count+1
  logInfo m!"Checked {count} kernel declarations"
"""
    return ("module\n" + "".join(f"import all {module}\n" for module in modules) +
            "import Lean.Util.CollectAxioms\n\n" + kernel_check + "\n" +
            "".join(f"#print axioms {name}\n" for name in names))


def parse_ledger(output, expected):
    ledger = {}
    pattern = r"'([^']+)' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])"
    for name, deps in re.findall(pattern, output):
        axioms = [a.strip() for a in deps.split(",") if a.strip()]
        if name in ledger or set(axioms) - ALLOWED:
            raise ValueError(f"duplicate entry or unexpected axioms for {name}: {axioms}")
        ledger[name] = axioms
    if set(ledger) != set(expected):
        raise ValueError(f"audit coverage differs: {sorted(set(ledger) ^ set(expected))}")
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the Lean audit source")
    parser.add_argument("--json", type=Path, help="also write the checked ledger")
    parser.add_argument("--kernel-json", type=Path, help="write dependencies of every kernel declaration, including private definitions")
    args = parser.parse_args()
    modules, names = declarations()
    source = audit_source(modules, names)
    if args.write:
        AUDIT.write_text(source)
        return
    if AUDIT.read_text() != source:
        raise ValueError("audit source is stale, regenerate with --write")
    # The import-only umbrella re-exports the audit module. After the build we
    # can also inspect both compiled headers without creating an import cycle.
    root_modules, root_names = declarations([LEAN / "DeGalaxify.lean"])
    names.extend(root_names)
    complete = audit_source([*modules, *root_modules, "DeGalaxify.AxiomAudit"], names)
    run = subprocess.run(["lake", "env", "lean", "--stdin"], cwd=LEAN, input=complete,
                         env={**os.environ, "LEAN_NUM_THREADS": "8"}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(run.stdout)
    ledger = parse_ledger(run.stdout, names)
    coverage = re.search(r"Checked (\d+) kernel declarations",run.stdout)
    if not coverage or int(coverage[1]) < len(names):
        raise ValueError("incomplete kernel environment audit")
    all_decls = {
        name: [a.strip() for a in deps.split(",") if a.strip()]
        for name, deps in re.findall(r"kernel-declaration (.+?) \[([^\]]*)\]", run.stdout)
    }
    if len(all_decls) != int(coverage[1]) or any(set(deps) - ALLOWED for deps in all_decls.values()):
        raise ValueError("kernel ledger and declaration count differ")
    print(coverage[0])
    if args.kernel_json:
        args.kernel_json.write_text(json.dumps(all_decls, indent=2, ensure_ascii=False) + "\n")
    if args.json:
        args.json.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
    print(f"Verified {len(ledger)} declarations. Core axiom allowlist: {', '.join(sorted(ALLOWED))}.")


if __name__ == "__main__":
    main()
