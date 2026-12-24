"""Check the repository's release and verification policy without publishing."""
from pathlib import Path

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(verify, release):
    # BaseLoader preserves GitHub's 'on' key and the original boolean spelling.
    for workflow in (verify, release):
        require(workflow["permissions"] == {"contents": "read"}, "Expected read-only default")
    require(set(verify["on"]) == {"push", "pull_request", "workflow_call", "workflow_dispatch"},
            "Unexpected verification triggers")
    require(all("permissions" not in job for job in verify["jobs"].values()),
            "Verification jobs must inherit read-only permissions")
    require(set(release["on"]) == {"release", "workflow_dispatch"}
            and release["on"]["release"]["types"] == ["published"], "Unexpected release triggers")
    inputs = release["on"]["workflow_dispatch"]["inputs"]
    require(inputs["version"]["required"] == "true" and inputs["version"]["type"] == "string",
            "Version must be required")
    require(inputs["dry_run"]["type"] == "boolean"
            and inputs["dry_run"]["default"] in {"true", "false"}, "Invalid dry-run input")
    jobs = release["jobs"]
    require(set(jobs) == {"validate", "source", "publish"}, "Review release jobs")
    require(jobs["validate"]["uses"] == "./.github/workflows/verify.yml"
            and "permissions" not in jobs["validate"], "Expected read-only reusable verification")
    source, publish = jobs["source"], jobs["publish"]
    require(source["needs"] == "validate" and set(publish["needs"]) == {"validate", "source"},
            "Publishing requires verified source and distributions")
    require(source["permissions"] == {"contents": "write"}
            and publish["permissions"] == {"contents": "read", "id-token": "write"},
            "Unexpected release privileges")
    guard = "github.event_name == 'release' || !inputs.dry_run"
    writers = [step for step in source["steps"] if "GH_TOKEN" in step.get("env", {})]
    require(len(writers) == 1 and writers[0].get("if") == guard and publish.get("if") == guard,
            "Dry runs must skip both GitHub and PyPI publication")


if __name__ == "__main__":
    check(*(yaml.load(Path(f".github/workflows/{name}.yml").read_text(encoding="utf-8"),
                      Loader=yaml.BaseLoader) for name in ("verify", "publish")))
    print("Release triggers, permissions and dry-run gates match repository policy.")
