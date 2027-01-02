"""Promote pending public contracts only after a full, matching run audit.

Usage: python verification/accept_public.py RUN.json JOBS.json LOGS.zip --revision SHA [--apply]
Supply files obtained directly from GitHub. This verifies consistency, not authenticity.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(test, message):
    if not test:
        raise ValueError(message)


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True)


def dump(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "jobs", "archive"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--binaries", type=Path, help="verified-binaries ZIP required for detect/nms")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{7,40}", args.revision), "Use a commit hash")
    revision = run("git", "rev-parse", "--verify", args.revision+"^{commit}").strip()
    run("git", "merge-base", "--is-ancestor", revision, "HEAD")
    evidence = json.loads(run(sys.executable, "verification/audit_run.py",
                              args.run.resolve(), args.jobs.resolve(), args.archive.resolve(),
                              "--revision", revision, *(["--binaries", args.binaries.resolve()] if args.binaries else [])))
    require(evidence["revision"] == revision, "Wrong audit revision")
    archived = json.loads(subprocess.check_output(
        ["git", "show", revision+":verification/obligations.json"], cwd=ROOT))["obligations"]
    current = run(sys.executable, "verification/check_coverage.py", "--check")
    doc = json.loads((HERE / "obligations.json").read_bytes())
    cov = json.loads((HERE / "coverage.json").read_bytes())
    pending = cov["public_complete_pending_symbols"]
    accepted = []
    updates = {}
    for name in pending:
        entry = doc["obligations"][name]
        ref = entry.get("public_spec_ref", entry["spec_ref"])
        backend = re.fullmatch(r"verification/(\w+)-contract\.md", ref)[1]
        if backend == "pipeline" and not evidence.get("cvpipe_sha256"):
            print("No verified-binaries archive, keeping pending:", name)
            continue
        digest = evidence.get(backend+"_digest")
        if not digest or entry != archived.get(name):
            continue
        markers = re.findall("^"+backend.upper()+r"_PROOF [^\n]* ([0-9a-f]{64})$", current, re.M)
        require(len(markers) == 1, "No unique current proof for "+name)
        if markers[0] != digest:
            print("Stale proof inputs, keeping pending:", name)
            continue
        if backend in ("rect42", "accum", "statskern", "borderinteg", "morphscharr", "mednzhist", "colorspace", "structpyrotsu", "hamharrisgauss", "codecrect", "decfast", "circbriefmed", "undistflowsobel", "pipeline", "mixed", "float", "fixed", "rect16", "array", "bitwise", "lookup", "gray", "planar", "conv", "gauss", "planes"):
            kernel = json.loads((HERE / "kernel_run.json").read_bytes())
            if backend == "accum" and entry["ci_status"] == "pending":
                controls = set(entry["negative_controls"])
                require(evidence["input_digest"] == kernel["input_digest"]
                        and name in cov["kernel_L4_pending_symbols"]
                        and controls and controls <= set(evidence["labels"]) & set(kernel["labels"]),
                        "Missing accumulation kernel evidence")
                entry["ci_status"] = "verified"
                entry["ci_verified_run"] = f"{kernel['run_id']} ({kernel['revision'][:7]})"
            else:
                require(evidence["input_digest"] == kernel["input_digest"]
                        and name in cov["kernel_L4_verified_symbols"], "Kernel not validated")
            entry["public_ci_status"] = "verified"
        else:
            entry["ci_status"] = "verified"
        entry.update(public_revision=revision, public_run_id=evidence["run_id"])
        updates[HERE / (backend+"_run.json")] = dump(evidence)
        accepted.append(name)
    print("Eligible:", len(accepted), ", ".join(accepted))
    if not args.apply or not accepted:
        return
    updates[HERE / "obligations.json"] = dump(doc)
    from progress_tables import FILES
    outputs = set(updates) | set(FILES) | {HERE / "coverage.json", HERE / "reports/latest.md", HERE / "class_inventory.json"}
    for path in outputs:
        require(not run("git", "status", "--porcelain", "--", str(path.relative_to(ROOT))).strip(),
                "Uncommitted evidence file "+path.name)
    original = {p: p.read_bytes() if p.exists() else None for p in outputs}
    try:
        for path, content in updates.items():
            path.write_bytes(content)
        run(sys.executable, "verification/check_coverage.py")
        run(sys.executable, "verification/check_coverage.py", "--check")
        result = json.loads((HERE / "coverage.json").read_bytes())
        require(set(result["public_complete_verified_symbols"]) ==
                set(cov["public_complete_verified_symbols"]) | set(accepted), "Unexpected coverage delta")
        print("Verified public total:", len(result["public_complete_verified_symbols"]))
    except BaseException:
        for path, content in original.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)
        raise


if __name__ == "__main__":
    main()
