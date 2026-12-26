"""Render release notes from the checked-out candidate, including direct pushes."""
import argparse
import os
import re
import subprocess
from pathlib import Path

from ci_plan import git
from release import key


def previous_tag(version):
    current = key(version)
    candidates = {}
    for tag in git("tag", "--merged", "HEAD", "--list", "v*").decode().splitlines():
        try:
            order = key(tag[1:])
        except ValueError:
            continue
        if order < current:
            candidates[order] = tag
    return candidates[max(candidates)] if candidates else None


def changes(base, community):
    groups = {}
    revision = f"{base}..HEAD" if base else "HEAD"
    log = git("log", "--no-merges", "--format=%h %s", revision).decode(errors="replace")
    for line in log.splitlines():
        sha, _, subject = line.partition(" ")
        if f"* {subject} by @" in community:
            continue
        match = re.match(r"([\w-]+)(?:\(([^)]+)\))?(!?):\s*(.*)", subject)
        kind, scope, breaking, text = match.groups() if match else ("", "", "", subject)
        if kind == "chore" and scope == "release" and not breaking:
            continue
        if breaking:
            group = "Breaking changes"
        elif kind == "proof" or scope in ("proof", "proofs", "verification"):
            group = "Formal verification"
        elif kind == "fix":
            group = "Bug fixes"
        elif kind == "perf":
            group = "Performance"
        elif kind in ("docs", "ci", "build", "test", "chore", "refactor"):
            group = "Documentation and maintenance"
        elif scope in ("gui", "debug"):
            group = "Visualization and debugging"
        elif scope and "vision" in scope:
            group = "Vision and image processing"
        else:
            group = "Other changes"
        # Keep commit text on one line and prevent Markdown links or mentions.
        label = (f"{scope}: " if scope else "") + text
        label = re.sub(r"([\\`*_<>\[\]~])", r"\\\1", label).replace("@", "@\u200b")
        groups.setdefault(group, []).append(f"- {label[:320]} ({sha})")
    return groups


def render(version, repo, base, community=""):
    tag = f"v{version}"
    url = f"https://github.com/{repo}"
    docs = f"{url}/blob/{tag}"
    groups = changes(base, community)
    heading = f"What's new since {base}" if base else "What's new"
    stage = "pre-release" if key(version)[3] < 3 else "release"
    topics = [name.lower() for name in ("Vision and image processing", "Visualization and debugging",
              "Formal verification", "Performance", "Bug fixes") if name in groups]
    intro = f"RattleCV {version} " + ("(pre-release) " if stage == "pre-release" else "")
    if topics:
        summary = ", ".join(topics[:-1]) + " and " + topics[-1] if len(topics) > 1 else topics[0]
        intro += f"includes updates to {summary}."
    else:
        intro += "is a new version of the Rattle and AnTT computer vision library."
    sections = [
        intro,
        "## Installation",
        f"Install from [PyPI](https://pypi.org/project/rattlecv/{version}/) with NumPy support:",
        f'```bash\npython -m pip install "rattlecv[numpy]=={version}"\n```',
        f"Base package: `python -m pip install rattlecv=={version}`.",
        "The wheel requires Linux x86-64 with AVX2, glibc 2.28+ and Python 3.9+. "
        "On Windows, install and run inside WSL2.",
        f"## {heading}",
    ]
    for group in ("Breaking changes", "Vision and image processing", "Visualization and debugging",
                  "Performance", "Bug fixes", "Other changes", "Documentation and maintenance"):
        if group in groups:
            sections.append(f"### {group}\n\n" + "\n".join(groups[group][:8]))
            if len(groups[group]) > 8:
                sections.append("See the full changelog for additional changes.")
    if not groups:
        sections.append("See the community contributions and full changelog below." if community
                        else "No additional non-merge commits were found.")
    sections.append("## Formal verification")
    if "Formal verification" in groups:
        sections.append("\n".join(groups["Formal verification"][:8]))
    sections.append(f"Proof coverage varies by operator. See the [verification guide]({docs}/docs/verification.en.md).")
    sections.append(f"[Python API overview]({docs}/README.md#feature-coverage) · [中文文档]({docs}/README.zh-CN.md)")
    community = re.sub(r"(?m)^\*\*Full Changelog\*\*:.*$", "", community).strip()
    if community:
        sections.append(community.replace("## What's Changed", "## Community contributions", 1))
    link = f"compare/{base}...{tag}" if base else f"commits/{tag}"
    sections.append(f"**Full Changelog**: {url}/{link}")
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--community", action="store_true", help="Fetch PRs and contributors via gh")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = os.getenv("GITHUB_REPOSITORY", "Sakiel2025/RattleCV")
    base = previous_tag(args.version)
    community = ""
    if args.community:
        cmd = ["gh", "api", f"repos/{repo}/releases/generate-notes", "-f",
               f"tag_name=v{args.version}", "--jq", ".body"]
        if base:
            cmd.extend(["-f", f"previous_tag_name={base}"])
        community = subprocess.check_output(cmd, encoding="utf-8")
    args.output.write_text(render(args.version, repo, base, community), encoding="utf-8")
