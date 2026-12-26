"""Audit a GitHub full run against the checkout's committed negative controls.

Usage: python verification/audit_run.py RUN.json JOBS.json LOGS.zip
Use the Actions REST run, jobs (per_page=100) and log archive from one attempt.
Download these directly from GitHub. This checks consistency, not authenticity.
"""
import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(run, jobs, logs, revision, source):
    require(run["head_sha"] == revision, "Run does not match the requested revision")
    require(run["path"] == ".github/workflows/verify.yml", "Wrong workflow")
    require(run["conclusion"] == "success", "Workflow did not succeed")
    by_name = {j["name"]: j for j in jobs}
    require(len(jobs) == len(by_name), "Duplicate job names")
    for job in jobs:
        require(job["run_id"] == run["id"] and job["head_sha"] == revision
                and job["run_attempt"] == run["run_attempt"], "Mixed runs or attempts")
        require(job["conclusion"] == "success", f"Unsuccessful job: {job['name']}")

    expected = {
        "plan": ["Select verification scope", "Check versions, test inventory and planner"],
        "verify": ["Verify contracts and run affected tests", "Test native stream",
                   "Differential and precision tests",
                   "Verify optional nonfree isolation fixture (not uploaded)"],
        "wheel": ["Build sdist and manylinux x86-64 wheel", "Check archive contents and binary identity",
                  "Smoke-test installed wheel outside repository",
                  "Exercise packaged codecs, drawing and worker pool outside checkout"],
        "verify-x86-model": ["Execute verified binaries on Rattle x86-model"],
        "ci-result": ["Require all selected jobs to pass"],
    }
    labels = re.findall(r"^\s*reject\s+(\w+)\s+", source, re.M)
    require(labels and len(set(labels)) == len(labels), "Missing or duplicate controls")
    shards = sum(name.startswith("negative (") for name in by_name)
    require(shards > 0, "Missing negative matrix")
    for i in range(shards):
        name = f"negative ({i})"
        expected[name] = ["Reject invalid implementations"]
        log = logs.get(name, "")
        observed = re.findall(r"^\S+Z Expected rejection: (\w+)\s*$", log, re.M)
        require(observed == labels[i::shards], f"Missing, repeated or misplaced controls: {name}")
        summary = f"Negative shard {i}/{shards}: {len(observed)} of {len(labels)} controls"
        require(summary in log, f"Missing or inconsistent summary: {name}")
    for name, steps in expected.items():
        require(name in by_name, f"Missing job: {name}")
        passed = {s["name"] for s in by_name[name]["steps"] if s["conclusion"] == "success"}
        for step in steps:
            require(step in passed, f"Required step did not pass: {name} / {step}")
    return {"run_id": run["id"], "attempt": run["run_attempt"], "revision": revision,
            "shards": shards, "controls": len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "jobs", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "--verify", args.revision + "^{commit}"], text=True).strip()
    source = subprocess.check_output(["git", "show", revision + ":scripts/verify.sh"]).decode()
    run = json.loads(args.run.read_bytes())
    jobs = json.loads(args.jobs.read_bytes())
    require(len(jobs["jobs"]) == jobs["total_count"], "Incomplete jobs page")
    logs = {}
    with zipfile.ZipFile(args.archive) as archive:
        for path in archive.namelist():
            match = re.fullmatch(r"\d+_(negative \(\d+\))\.txt", path)
            if match:
                name = match[1]
                require(name not in logs, "Duplicate job log")
                logs[name] = archive.read(path).decode("utf-8-sig")
    print(json.dumps(audit(run, jobs["jobs"], logs, revision, source), indent=2))


if __name__ == "__main__":
    main()
