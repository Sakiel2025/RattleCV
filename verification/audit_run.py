"""Audit a GitHub full run against the checkout's committed negative controls.

Usage: python verification/audit_run.py RUN.json JOBS.json LOGS.zip
Use the Actions REST run, jobs (per_page=100) and log archive from one attempt.
Download these directly from GitHub. This checks consistency, not authenticity.
"""
import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("*.rt", "*.antt", "*.bzl", "BUILD.bazel", "*/BUILD.bazel", ".bazelrc",
          ".bazelversion", "MODULE.bazel", "MODULE.bazel.lock", "scripts/verify.sh",
          "scripts/setup-ci.sh", "scripts/check_theorem_rejection.py",
          ".github/workflows/verify.yml")


def input_digest(revision):
    """Bind kernel evidence to tracked proof sources, build rules and controls."""
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", revision], cwd=ROOT)
    from fnmatch import fnmatchcase
    records = [entry for entry in tree.split(b"\0") if entry and
               any(fnmatchcase(entry.split(b"\t", 1)[1].decode(), pat) for pat in INPUTS)]
    require(records, "Missing verification inputs")
    return hashlib.sha256(b"\0".join(records)).hexdigest()


def audit(run, jobs, logs, revision, source):
    require(run["repository"]["full_name"] == "Sakiel2025/RattleCV", "Wrong repository")
    require(run["event"] in ("push", "workflow_dispatch"), "Expected branch verification")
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


def binary_identity(path, revision, cvextra):
    """Check the exact single-revision verified-binaries artifact without extracting it."""
    with zipfile.ZipFile(path) as archive:
        names = ("cvpipe", "cvextra", "cvgui", "revision")
        require(sorted(archive.namelist()) == sorted((*names, "SHA256SUMS")), "Unexpected binary archive")
        require(archive.read("revision") == (revision + "\n").encode("ascii"), "Binary revision mismatch")
        sums = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in names}
        manifest = "".join(f"{sums[name]}  {name}\n" for name in names)
        require(archive.read("SHA256SUMS") == manifest.encode("ascii"), "Binary manifest mismatch")
        require(sums["cvextra"] == cvextra, "Different verify job artifacts")
        return sums["cvpipe"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "jobs", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--binaries", type=Path, help="verified-binaries ZIP for cvpipe acceptance")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "--verify", args.revision + "^{commit}"], text=True).strip()
    source = subprocess.check_output(["git", "show", revision + ":scripts/verify.sh"]).decode()
    run = json.loads(args.run.read_bytes())
    jobs = json.loads(args.jobs.read_bytes())
    require(len(jobs["jobs"]) == jobs["total_count"], "Incomplete jobs page")
    logs = {}
    with zipfile.ZipFile(args.archive) as archive:
        for path in archive.namelist():
            match = re.fullmatch(r"\d+_(negative \(\d+\)|verify)\.txt", path)
            if match:
                name = match[1]
                require(name not in logs, "Duplicate job log")
                logs[name] = archive.read(path).decode("utf-8-sig")
    evidence = audit(run, jobs["jobs"], logs, revision, source)
    evidence["input_digest"] = input_digest(revision)
    evidence["labels"] = re.findall(r"^\s*reject\s+(\w+)\s+", source, re.M)
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "verification/registry_proof.py"],
        cwd=ROOT)
    if tracked:
        markers = re.findall(r"^\S+Z REGISTRY_PROOF list_algorithms stable_filter 3 ([0-9a-f]{64})\s*$",
                             logs.get("verify", ""), re.M)
        require(len(markers) == 1, "Missing or repeated registry proof result")
        evidence["registry_digest"] = markers[0]
    if subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision,
                                "verification/gui_proof.py"], cwd=ROOT):
        markers = re.findall(r"^\S+Z GUI_PROOF local_state 4 ([0-9a-f]{64})\s*$",
                             logs.get("verify", ""), re.M)
        require(len(markers) == 1, "Missing or repeated GUI proof result")
        evidence["gui_digest"] = markers[0]
    if subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision,
                                "verification/transport_selectors.py"], cwd=ROOT):
        checks = (
            "twelve selector cases, sixteen Linux pairings and three mutations passed",
            "worker initialization, buffer provenance and seven mutations passed",
            "169 symbolic rectangle orders and three specification controls passed",
            "op 42 guards, dispatch, stream identity, bridge slices and twelve mutations passed",
            "op 42 Linux differential checks passed: 1352",
        )
        for message in checks:
            matches = re.findall(r"^\S+Z " + re.escape(message) + r"[ \t\r]*$",
                                 logs.get("verify", ""), re.M)
            require(len(matches) == 1, "Missing or repeated op 42 evidence: " + message)
        evidence["rect42_checks"] = list(checks)
    if subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision,
                                "verification/rect42_proof.py"], cwd=ROOT):
        artifact = re.findall(r"^\S+Z RECT42_ARTIFACTS ([0-9a-f]{40}) ([0-9a-f]{64}) ([0-9a-f]{64})\s*$",
                              logs.get("verify", ""), re.M)
        require(len(artifact) == 1 and artifact[0][0] == revision, "Missing or mismatched op 42 artifacts")
        require("inclusive_rect32_iou" in evidence["labels"], "Missing IoU mutation")
        require(len(evidence.get("rect42_checks", [])) == 5, "Missing op 42 evidence")
        evidence["cvextra_sha256"], evidence["bridge_sha256"] = artifact[0][1:]
    for backend, marker in [
        ("rect42", "RECT42_PROOF composition 1 2"),
        ("scalar", "SCALAR_PROOF radix_suffix 3 6"),
        ("capability", "CAPABILITY_PROOF query_handshake 2 7"),
        ("batch", "BATCH_PROOF command_encode 2 7"),
        ("records", "RECORDS_PROOF records 4 8"),
        ("palette", "PALETTE_PROOF preset_mapping 22 22"),
        ("imageopts", "IMAGEOPTS_PROOF selector 14 14"),
        ("colors", "COLORS_PROOF routes 27 27"),
        ("dictionaries", "DICTIONARIES_PROOF rotation 2 2"),
        ("morph", "MORPH_PROOF selectors 9 9"),
        ("clipline", "CLIPLINE_PROOF interval 1 4"),
        ("array", "ARRAY_PROOF byte_stream 2 7"),
        ("bitwise", "BITWISE_PROOF mask_layout 4 8"),
        ("lookup", "LOOKUP_PROOF table_address 2 5"),
        ("gray", "GRAY_PROOF luma_weights 1 7"),
        ("planar", "PLANAR_PROOF window_frames 4 16"),
        ("conv", "CONV_PROOF signed_taps 1 4"),
        ("gauss", "GAUSS_PROOF stencil 1 5"),
        ("planes", "PLANES_PROOF image_maps 4 8"),
        ("float", "FLOAT_PROOF binary64 7 10"),
        ("mixed", "MIXED_PROOF mixed_paths 7 12"),
        ("pipeline", "PIPELINE_PROOF single_frame 2 8"),
        ("accum", "ACCUM_PROOF rounded_expression 4 4"),
        ("statskern", "STATSKERN_PROOF stats_hist_ipc 3 3"),
        ("borderinteg", "BORDERINTEG_PROOF border_integral_ipc 2 4"),
        ("morphscharr", "MORPHSCHARR_PROOF morph_scharr_ipc 3 3"),
        ("mednzhist", "MEDNZHIST_PROOF med_nz_hist_ipc 3 3"),
        ("colorspace", "COLORSPACE_PROOF colorspace_ipc 3 3"),
        ("structpyrotsu", "STRUCTPYROTSU_PROOF struct_pyr_otsu_ipc 3 3"),
        ("hamharrisgauss", "HAMHARRISGAUSS_PROOF ham_harris_gauss_ipc 3 3"),
        ("codecrect", "CODECRECT_PROOF codec_rect_ipc 3 3"),
        ("decfast", "DECFAST_PROOF decode_fast_ipc 3 3"),
        ("circbriefmed", "CIRCBRIEFMED_PROOF circ_brief_med_ipc 3 3"),
        ("undistflowsobel", "UNDISTFLOWSOBEL_PROOF undist_flow_sobel_ipc 3 3"),
        ("layout", "LAYOUT_PROOF channel_maps 9 9"),
        ("order", "ORDER_PROOF axis_order 5 5"),
        ("flow", "FLOW_PROOF file_offsets 2 4"),
        ("geometry", "GEOMETRY_PROOF coordinate_rules 4 4"),
        ("stats", "STATS_PROOF reduction_maps 7 7"),
        ("signalgeom", "SIGNALGEOM_PROOF signal_contours 7 7"),
        ("calibgeom", "CALIBGEOM_PROOF camera_epipolar 6 6"),
        ("options", "OPTIONS_PROOF dispatch 13 13"),
        ("imgflags", "IMGFLAGS_PROOF selectors 23 23"),
        ("cvmodes", "CVMODES_PROOF selectors 23 23"),
        ("guiconsts", "GUICONSTS_PROOF selectors 14 14"),
        ("remconsts", "REMCONSTS_PROOF selectors 16 16"),
        ("guiwire", "GUIWIRE_PROOF wire_state 23 23"),
        ("debugcore", "DEBUGCORE_PROOF debug_bundle 5 6"),
        ("debugext", "DEBUGEXT_PROOF debug_inspect 4 4"),
        ("mlclasses", "MLCLASSES_PROOF ml_models 7 14"),
        ("featclasses", "FEATCLASSES_PROOF feat_models 9 18"),
        ("trackclasses", "TRACKCLASSES_PROOF track_models 9 18"),
        ("workerclasses", "WORKERCLASSES_PROOF worker_models 3 6"),
        ("localui", "LOCALUI_PROOF queue_snapshot 5 9"),
        ("rect16", "RECT16_PROOF optional_rect 2 4"),
        ("fixed", "FIXED_PROOF one_shot 5 11"),
    ]:
        if subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision,
                                    f"verification/{backend}_proof.py"], cwd=ROOT):
            markers = re.findall(r"^\S+Z " + re.escape(marker) + r" ([0-9a-f]{64})\s*$",
                                 logs.get("verify", ""), re.M)
            require(len(markers) == 1, f"Missing or repeated {backend} proof result")
            if backend == "array":
                require(logs["verify"].count("ARRAY_LINUX 72") == 1, "Missing byte array checks")
            if backend == "bitwise":
                test_src = subprocess.check_output(["git", "show", revision+":verification/bitwise_linux.py"], cwd=ROOT)
                expected_count = 184 if b"count, 184" in test_src else 168
                require(logs["verify"].count(f"BITWISE_LINUX {expected_count}") == 1, "Missing bitwise checks")
            if backend == "lookup":
                require(logs["verify"].count("LOOKUP_LINUX 114") == 1, "Missing lookup checks")
            if backend == "gray":
                require(logs["verify"].count("GRAY_LINUX 84") == 1, "Missing gray checks")
            if backend == "planar":
                require(logs["verify"].count("PLANAR_LINUX 345") == 1, "Missing planar checks")
            if backend == "conv":
                require(logs["verify"].count("CONV_LINUX 146") == 1, "Missing signed convolution checks")
            if backend == "gauss":
                require(logs["verify"].count("GAUSS_LINUX 216") == 1, "Missing Gaussian checks")
            if backend == "planes":
                require(logs["verify"].count("PLANES_LINUX 1440") == 1, "Missing image plane checks")
            if backend == "float":
                require(logs["verify"].count("FLOAT_LINUX 100") == 1, "Missing float checks")
            if backend == "mixed":
                require(logs["verify"].count("MIXED_LINUX 148") == 1, "Missing mixed checks")
            if backend == "pipeline":
                if args.binaries:
                    evidence["cvpipe_sha256"] = binary_identity(args.binaries, revision, evidence["cvextra_sha256"])
                require(logs["verify"].count("PIPELINE_LINUX 102") == 1, "Missing pipeline checks")
            if backend == "accum":
                require(logs["verify"].count("ACCUM_LINUX 84") == 1, "Missing accum checks")
            if backend == "statskern":
                require(logs["verify"].count("STATSKERN_LINUX 18") == 1, "Missing statskern checks")
            if backend == "borderinteg":
                require(logs["verify"].count("BORDERINTEG_LINUX 10") == 1, "Missing borderinteg checks")
            if backend == "morphscharr":
                require(logs["verify"].count("MORPHSCHARR_LINUX 20") == 1, "Missing morphscharr checks")
            if backend == "mednzhist":
                require(logs["verify"].count("MEDNZHIST_LINUX 12") == 1, "Missing mednzhist checks")
            if backend == "colorspace":
                require(logs["verify"].count("COLORSPACE_LINUX 10") == 1, "Missing colorspace checks")
            if backend == "structpyrotsu":
                require(logs["verify"].count("STRUCTPYROTSU_LINUX 14") == 1, "Missing structpyrotsu checks")
            if backend == "hamharrisgauss":
                require(logs["verify"].count("HAMHARRISGAUSS_LINUX 13") == 1, "Missing hamharrisgauss checks")
            if backend == "codecrect":
                require(logs["verify"].count("CODECRECT_LINUX 13") == 1, "Missing codecrect checks")
            if backend == "decfast":
                require(logs["verify"].count("DECFAST_LINUX 12") == 1, "Missing decfast checks")
            if backend == "circbriefmed":
                require(logs["verify"].count("CIRCBRIEFMED_LINUX 12") == 1, "Missing circbriefmed checks")
            if backend == "undistflowsobel":
                require(logs["verify"].count("UNDISTFLOWSOBEL_LINUX 12") == 1, "Missing undistflowsobel checks")
            if backend == "debugcore":
                require(logs["verify"].count("DEBUGCORE_LINUX 6") == 1, "Missing debugcore checks")
            if backend == "debugext":
                require(logs["verify"].count("DEBUGEXT_LINUX 6") == 1, "Missing debugext checks")
            if backend == "mlclasses":
                require(logs["verify"].count("MLCLASSES_LINUX 15") == 1, "Missing mlclasses checks")
            if backend == "featclasses":
                require(logs["verify"].count("FEATCLASSES_LINUX 12") == 1, "Missing featclasses checks")
            if backend == "trackclasses":
                require(logs["verify"].count("TRACKCLASSES_LINUX 12") == 1, "Missing trackclasses checks")
            if backend == "workerclasses":
                require(logs["verify"].count("WORKERCLASSES_LINUX 8") == 1, "Missing workerclasses checks")
            if backend == "layout":
                require(logs["verify"].count("LAYOUT_LINUX 92") == 1, "Missing layout checks")
            if backend == "order":
                require(logs["verify"].count("ORDER_LINUX 141") == 1, "Missing order checks")
            if backend == "flow":
                require(logs["verify"].count("FLOW_LINUX 35") == 1, "Missing flow checks")
            if backend == "geometry":
                require(logs["verify"].count("GEOMETRY_LINUX 28") == 1, "Missing geometry checks")
            if backend == "stats":
                require(logs["verify"].count("STATS_LINUX 123") == 1, "Missing stats checks")
            if backend == "signalgeom":
                require(logs["verify"].count("SIGNALGEOM_LINUX 31") == 1, "Missing signalgeom checks")
            if backend == "calibgeom":
                require(logs["verify"].count("CALIBGEOM_LINUX 44") == 1, "Missing calibgeom checks")
            if backend == "morph":
                require(logs["verify"].count("MORPH_LINUX 11907") == 1, "Missing morphology checks")
            if backend == "rect16":
                require(logs["verify"].count("RECT16_LINUX 512") == 1, "Missing rectangle differential run")
            evidence[backend + "_digest"] = markers[0]
    print(json.dumps(evidence, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
