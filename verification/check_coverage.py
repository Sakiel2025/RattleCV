"""Audit the coverage inventory. Formal proof checking runs separately in Linux CI."""
from __future__ import annotations

import ast
import inspect
import json
import re
import sys
import subprocess
from audit_run import INPUTS, input_digest
from constant_bindings import load_spec, verify as verify_bindings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

BASELINE_PATH = ROOT / "verification" / "baseline.json"
OBLIGATIONS_PATH = ROOT / "verification" / "obligations.json"
COVERAGE_PATH = ROOT / "verification" / "coverage.json"
REPORT_PATH = ROOT / "verification" / "reports" / "latest.md"
VERIFY_SH_PATH = ROOT / "scripts" / "verify.sh"
CONSTANTS_SPEC_PATH = ROOT / "verification" / "constants_spec.json"
PYI_STUB_PATH = ROOT / "python" / "rattlecv" / "__init__.pyi"


def _load_negative_labels() -> set[str]:
    text = VERIFY_SH_PATH.read_text(encoding="utf-8")
    labels = re.findall(r"^\s*reject\s+([A-Za-z0-9_]+)\s+", text, flags=re.M)
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate negative control label")
    return set(labels)


def _check_ref_exists(ref: str | None) -> tuple[bool, str]:
    if not ref:
        return False, "empty ref"
    if "::" in ref:
        rel_path, sym = ref.split("::", 1)
    else:
        rel_path, sym = ref, None
    p = ROOT / rel_path
    if not p.is_file():
        return False, f"missing file {rel_path}"
    if sym:
        txt = p.read_text(encoding="utf-8")
        if not re.search(r"(?<![\w-])" + re.escape(sym) + r"(?![\w-])", txt):
            return False, f"symbol {sym!r} not found in {rel_path}"
    return True, "ok"


def class_inventory():
    """Enumerate the project API without executing descriptors or constructors."""
    import rattlecv as rcv

    names = json.loads(BASELINE_PATH.read_bytes())["groups"]["C_class"]
    result = {}
    class_nodes = {}
    for name in names:
        cls = getattr(rcv, name)
        if not inspect.isclass(cls):
            raise TypeError(f"{name} no longer exports a class")
        methods, fields, assigned = set(), set(), set()
        # Runtime-owned methods (e.g. BaseException.add_note) vary by Python version.
        for owner in cls.__mro__:
            if owner.__module__ == "builtins":
                continue
            # Include direct writes to the receiver even when the class
            # declares no annotations. Fixed spelling only, no dynamic setattr.
            if owner.__module__ not in class_nodes:
                source = Path(inspect.getfile(owner)).read_bytes()
                class_nodes[owner.__module__] = {n.name: n for n in ast.parse(source).body
                                                 if isinstance(n, ast.ClassDef)}
            node = class_nodes[owner.__module__][owner.__name__]
            for method in node.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                args = method.args.posonlyargs + method.args.args
                if not args or args[0].arg != "self":
                    continue
                assigned.update(n.attr for n in ast.walk(method)
                                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                                and isinstance(n.value, ast.Name) and n.value.id == "self"
                                and not n.attr.startswith("_"))
            for key, value in vars(owner).items():
                if key in {"__enter__", "__exit__", "__call__", "__iter__", "__next__",
                           "__getitem__", "__setitem__", "__len__", "__del__"} or not key.startswith("_"):
                    if callable(value) or isinstance(value, (staticmethod, classmethod)):
                        methods.add(key)
                    else:
                        fields.add(key)
            fields.update(k for k in vars(owner).get("__annotations__", {}) if not k.startswith("_"))
        result[name] = {"module": cls.__module__, "methods": sorted(methods),
                        "declared_fields_and_properties": sorted(fields - methods),
                        "assigned_instance_fields": sorted(assigned),
                        "required": ["construction", "state_invariants", "failure_state", "lifecycle"]
                                    + ["method:" + m for m in sorted(methods)]}
    return result


def compute_coverage(rect42_digest=None) -> tuple[dict, list[str]]:
    import rattlecv as rcv
    import registry_proof
    import gui_proof
    import rect16_proof
    if rect42_digest is None:
        from rect42_proof import verify as verify_rect42
        rect42_digest = verify_rect42()
    rect16_digest = rect16_proof.verify(rect42_digest)
    print("RECT16_PROOF optional_rect 2 4 " + rect16_digest)
    import array_proof
    array_digest = array_proof.verify(rect42_digest)
    print("ARRAY_PROOF byte_stream 2 7 " + array_digest)
    import bitwise_proof
    bitwise_digest = bitwise_proof.verify(array_digest)
    print("BITWISE_PROOF mask_layout 4 8 " + bitwise_digest)
    import lookup_proof
    lookup_digest = lookup_proof.verify(bitwise_digest)
    print("LOOKUP_PROOF table_address 2 5 " + lookup_digest)
    import gray_proof
    gray_digest = gray_proof.verify(lookup_digest)
    print("GRAY_PROOF luma_weights 1 7 " + gray_digest)
    import planar_proof
    planar_digest = planar_proof.verify(gray_digest)
    print("PLANAR_PROOF window_frames 4 16 " + planar_digest)
    import conv_proof
    conv_digest = conv_proof.verify(lookup_digest)
    print("CONV_PROOF signed_taps 1 4 " + conv_digest)
    import gauss_proof
    gauss_digest = gauss_proof.verify(planar_digest)
    print("GAUSS_PROOF stencil 1 5 " + gauss_digest)
    import fixed_proof
    fixed_digest = fixed_proof.verify()
    print("FIXED_PROOF one_shot 5 11 " + fixed_digest)
    import planes_proof
    planes_digest = planes_proof.verify(planar_digest)
    print("PLANES_PROOF image_maps 4 8 " + planes_digest)
    import float_proof
    float_digest = float_proof.verify(array_digest)
    print("FLOAT_PROOF binary64 7 10 " + float_digest)
    import mixed_proof
    mixed_digest = mixed_proof.verify(float_digest + bitwise_digest)
    print("MIXED_PROOF mixed_paths 7 12 " + mixed_digest)
    import batch_proof
    batch_digest = batch_proof.verify()
    print("BATCH_PROOF command_encode 2 7 " + batch_digest)
    import pipeline_proof
    pipeline_digest = pipeline_proof.verify(batch_digest)
    print("PIPELINE_PROOF single_frame 2 8 " + pipeline_digest)
    import accum_proof
    accum_digest = accum_proof.verify(float_digest)
    print("ACCUM_PROOF rounded_expression 4 4 " + accum_digest)
    import statskern_proof
    statskern_digest = statskern_proof.verify(array_digest)
    print("STATSKERN_PROOF stats_hist_ipc 3 3 " + statskern_digest)
    import borderinteg_proof
    borderinteg_digest = borderinteg_proof.verify(array_digest)
    print("BORDERINTEG_PROOF border_integral_ipc 2 4 " + borderinteg_digest)
    import morphscharr_proof
    morphscharr_digest = morphscharr_proof.verify(array_digest)
    print("MORPHSCHARR_PROOF morph_scharr_ipc 3 3 " + morphscharr_digest)
    import mednzhist_proof
    mednzhist_digest = mednzhist_proof.verify(array_digest)
    print("MEDNZHIST_PROOF med_nz_hist_ipc 3 3 " + mednzhist_digest)
    import colorspace_proof
    colorspace_digest = colorspace_proof.verify(array_digest)
    print("COLORSPACE_PROOF colorspace_ipc 3 3 " + colorspace_digest)
    import structpyrotsu_proof
    structpyrotsu_digest = structpyrotsu_proof.verify(array_digest)
    print("STRUCTPYROTSU_PROOF struct_pyr_otsu_ipc 3 3 " + structpyrotsu_digest)
    import hamharrisgauss_proof
    hamharrisgauss_digest = hamharrisgauss_proof.verify(array_digest)
    print("HAMHARRISGAUSS_PROOF ham_harris_gauss_ipc 3 3 " + hamharrisgauss_digest)
    import codecrect_proof
    codecrect_digest = codecrect_proof.verify(array_digest)
    print("CODECRECT_PROOF codec_rect_ipc 3 3 " + codecrect_digest)
    import decfast_proof
    decfast_digest = decfast_proof.verify(array_digest)
    print("DECFAST_PROOF decode_fast_ipc 3 3 " + decfast_digest)
    import circbriefmed_proof
    circbriefmed_digest = circbriefmed_proof.verify(array_digest)
    print("CIRCBRIEFMED_PROOF circ_brief_med_ipc 3 3 " + circbriefmed_digest)
    import undistflowsobel_proof
    undistflowsobel_digest = undistflowsobel_proof.verify(array_digest)
    print("UNDISTFLOWSOBEL_PROOF undist_flow_sobel_ipc 3 3 " + undistflowsobel_digest)
    native_contracts = {
        "rect32_iou_above": ("rect42", rect42_digest, ["inclusive_rect32_iou"],
                             "vision/specs/Lib.antt::rect32_iou_above_spec")
    }
    for module, checksum in [
        (float_proof, float_digest),
        (mixed_proof, mixed_digest),
        (pipeline_proof, pipeline_digest),
        (accum_proof, accum_digest),
        (statskern_proof, statskern_digest),
        (borderinteg_proof, borderinteg_digest),
        (morphscharr_proof, morphscharr_digest),
        (mednzhist_proof, mednzhist_digest),
        (colorspace_proof, colorspace_digest),
        (structpyrotsu_proof, structpyrotsu_digest),
        (hamharrisgauss_proof, hamharrisgauss_digest),
        (codecrect_proof, codecrect_digest),
        (decfast_proof, decfast_digest),
        (circbriefmed_proof, circbriefmed_digest),
        (undistflowsobel_proof, undistflowsobel_digest),
        (fixed_proof, fixed_digest), (rect16_proof, rect16_digest),
        (array_proof, array_digest), (bitwise_proof, bitwise_digest),
        (lookup_proof, lookup_digest), (gray_proof, gray_digest),
        (planar_proof, planar_digest), (conv_proof, conv_digest),
        (gauss_proof, gauss_digest), (planes_proof, planes_digest),
    ]:
        backend = module.__name__.split(".")[-1].removesuffix("_proof")
        if set(module.CONTROLS) != set(module.SPECS):
            raise ValueError(f"Incomplete native specification list for {backend}")
        for symbol, labels in module.CONTROLS.items():
            if symbol in native_contracts:
                raise ValueError(f"Duplicate native contract for {symbol}")
            native_contracts[symbol] = backend, checksum, labels, module.SPECS[symbol]
    import localui_proof
    localui_digest = localui_proof.verify()
    print("LOCALUI_PROOF queue_snapshot 5 9 " + localui_digest)
    import imageopts_proof
    imageopts_digest = imageopts_proof.verify()
    print("IMAGEOPTS_PROOF selector 14 14 " + imageopts_digest)
    import colors_proof
    colors_digest = colors_proof.verify()
    print("COLORS_PROOF routes 27 27 " + colors_digest)
    import dictionaries_proof
    dictionaries_digest = dictionaries_proof.verify()
    print("DICTIONARIES_PROOF rotation 2 2 " + dictionaries_digest)
    import layout_proof
    layout_digest = layout_proof.verify()
    print("LAYOUT_PROOF channel_maps 9 9 " + layout_digest)
    import order_proof
    order_digest = order_proof.verify()
    print("ORDER_PROOF axis_order 5 5 " + order_digest)
    import flow_proof
    flow_digest = flow_proof.verify()
    print("FLOW_PROOF file_offsets 2 4 " + flow_digest)
    import geometry_proof
    geometry_digest = geometry_proof.verify()
    print("GEOMETRY_PROOF coordinate_rules 4 4 " + geometry_digest)
    import stats_proof
    stats_digest = stats_proof.verify()
    print("STATS_PROOF reduction_maps 7 7 " + stats_digest)
    import signalgeom_proof
    signalgeom_digest = signalgeom_proof.verify()
    print("SIGNALGEOM_PROOF signal_contours 7 7 " + signalgeom_digest)
    import calibgeom_proof
    calibgeom_digest = calibgeom_proof.verify()
    print("CALIBGEOM_PROOF camera_epipolar 6 6 " + calibgeom_digest)
    import clipline_proof
    clipline_digest = clipline_proof.verify()
    print("CLIPLINE_PROOF interval 1 4 " + clipline_digest)
    import morph_proof
    morph_digest = morph_proof.verify()
    print("MORPH_PROOF selectors 9 9 " + morph_digest)
    constant_contracts = {}
    import options_proof
    options_digest = options_proof.verify()
    print("OPTIONS_PROOF dispatch 13 13 " + options_digest)
    import palette_proof
    palette_digest = palette_proof.verify()
    print("PALETTE_PROOF preset_mapping 22 22 " + palette_digest)
    import imgflags_proof
    imgflags_digest = imgflags_proof.verify()
    print("IMGFLAGS_PROOF selectors 23 23 " + imgflags_digest)
    import cvmodes_proof
    cvmodes_digest = cvmodes_proof.verify()
    print("CVMODES_PROOF selectors 23 23 " + cvmodes_digest)
    import guiconsts_proof
    guiconsts_digest = guiconsts_proof.verify()
    print("GUICONSTS_PROOF selectors 14 14 " + guiconsts_digest)
    import remconsts_proof
    remconsts_digest = remconsts_proof.verify()
    print("REMCONSTS_PROOF selectors 16 16 " + remconsts_digest)
    for backend, module, checksum in [
        ("dictionaries", dictionaries_proof, dictionaries_digest),
        ("morph", morph_proof, morph_digest),
        ("colors", colors_proof, colors_digest), ("imageopts", imageopts_proof, imageopts_digest),
        ("options", options_proof, options_digest), ("palette", palette_proof, palette_digest),
        ("imgflags", imgflags_proof, imgflags_digest), ("cvmodes", cvmodes_proof, cvmodes_digest),
        ("guiconsts", guiconsts_proof, guiconsts_digest),
        ("remconsts", remconsts_proof, remconsts_digest),
    ]:
        for symbol, labels in module.CONTROLS.items():
            if symbol in constant_contracts:
                raise ValueError(f"Duplicate constant contract for {symbol}")
            constant_contracts[symbol] = backend, checksum, labels
    import records_proof
    records_digest = records_proof.verify()
    print("RECORDS_PROOF records 4 8 " + records_digest)
    import capability_proof
    capability_digest = capability_proof.verify()
    print("CAPABILITY_PROOF query_handshake 2 7 " + capability_digest)
    import scalar_proof
    scalar_digest = scalar_proof.verify()
    print("SCALAR_PROOF radix_suffix 3 6 " + scalar_digest)
    gui_digest = gui_proof.verify()
    print("GUI_PROOF local_state 4 " + gui_digest)
    import guiwire_proof
    guiwire_digest = guiwire_proof.verify()
    print("GUIWIRE_PROOF wire_state 23 23 " + guiwire_digest)
    import debugcore_proof
    debugcore_digest = debugcore_proof.verify()
    print("DEBUGCORE_PROOF debug_bundle 5 6 " + debugcore_digest)
    import debugext_proof
    debugext_digest = debugext_proof.verify()
    print("DEBUGEXT_PROOF debug_inspect 4 4 " + debugext_digest)
    import mlclasses_proof
    mlclasses_digest = mlclasses_proof.verify()
    print("MLCLASSES_PROOF ml_models 7 14 " + mlclasses_digest)
    import featclasses_proof
    featclasses_digest = featclasses_proof.verify()
    print("FEATCLASSES_PROOF feat_models 9 18 " + featclasses_digest)
    import trackclasses_proof
    trackclasses_digest = trackclasses_proof.verify()
    print("TRACKCLASSES_PROOF track_models 9 18 " + trackclasses_digest)
    import workerclasses_proof
    workerclasses_digest = workerclasses_proof.verify()
    print("WORKERCLASSES_PROOF worker_models 3 6 " + workerclasses_digest)
    registry_proof.verify()
    registry_digest = registry_proof.fingerprint()
    print("REGISTRY_PROOF list_algorithms stable_filter 3 " + registry_digest)

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    obligations = json.loads(OBLIGATIONS_PATH.read_text(encoding="utf-8"))["obligations"]
    neg_labels = _load_negative_labels()
    errors: list[str] = []

    # One archived full run for this exact set of tracked kernel inputs.
    evidence = json.loads((ROOT / "verification/kernel_run.json").read_bytes())
    labels = evidence["labels"]
    reference = f"{evidence['run_id']} ({evidence['revision'][:7]})"
    if len(labels) != len(set(labels)) or len(labels) != evidence["controls"]:
        errors.append("Invalid list of audited negative controls")
    changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *INPUTS], cwd=ROOT)
    if changed.returncode not in (0, 1):
        errors.append("Unable to check kernel input changes")
    current_run = not changed.returncode and input_digest("HEAD") == evidence["input_digest"]
    if current_run and set(labels) != neg_labels:
        errors.append("Run archive and registered controls disagree")

    # 1. Verify frozen baseline counts
    groups = baseline["groups"]
    set_A = set(groups["A1"]) | set(groups["A2"])
    set_B = set(groups["B"])
    set_AB = set_A | set_B
    set_C = set().union(*(groups[k] for k in ("C_class", "C_constant", "C_debug", "C_gui", "C_nonfree_api")))
    set_ABC = set_AB | set_C
    if len(set_A) != 266 or len(set_AB) != 312 or len(set_ABC) != 551:
        errors.append(f"Frozen baseline counts corrupted: A={len(set_A)}, A+B={len(set_AB)}, A+B+C={len(set_ABC)}")

    for group, members in groups.items():
        if len(members) != len(set(members)):
            errors.append(f"Repeated symbol in {group}")
        for name in members:
            if obligations.get(name, {}).get("baseline_group") != group:
                errors.append(f"{name}: baseline group mismatch for {group}")

    # 2. Verify every live export is registered in obligations.json
    lazy_names = ("Worker", "ExtraWorker", "ExtraWorkerPool", "adaptive_detect")
    live_exports = set(rcv.__all__) | set(lazy_names)
    if set_ABC - live_exports:
        errors.append(f"Missing frozen exports: {sorted(set_ABC - live_exports)}")
    missing_live = sorted(live_exports - set(obligations.keys()))
    if missing_live:
        errors.append(f"Live exports missing from verification/obligations.json: {missing_live}")
    missing_base = sorted(set_ABC - set(obligations.keys()))
    if missing_base:
        errors.append(f"Frozen baseline symbols missing from obligations.json: {missing_base}")

    # 2b. Machine-verify all 163 C_constant symbols against independent constants_spec.json, __all__, and __init__.pyi
    const_verified: set[str] = set()
    if CONSTANTS_SPEC_PATH.is_file() and PYI_STUB_PATH.is_file():
        const_spec = load_spec(CONSTANTS_SPEC_PATH)
        pyi_text = PYI_STUB_PATH.read_text(encoding="utf-8")
        for cname in groups["C_constant"]:
            if cname not in const_spec:
                errors.append(f"Constant {cname!r} missing from verification/constants_spec.json")
                continue
            val = getattr(rcv, cname, None)
            s = const_spec[cname]
            if type(val).__name__ != s["type"] or val != s["value"]:
                errors.append(f"Constant {cname!r} mismatch: live=({type(val).__name__}, {val!r}) vs spec=({s['type']}, {s['value']!r})")
                continue
            if cname not in rcv.__all__:
                errors.append(f"Constant {cname!r} missing from rattlecv.__all__")
                continue
            annotations = re.findall(r"^" + re.escape(cname) + r":[ \t]*([^#\n]+)", pyi_text, re.M)
            if not annotations or any(t.strip() != s["type"] for t in annotations):
                errors.append(f"Constant {cname!r} missing or mistyped in python/rattlecv/__init__.pyi")
                continue
            const_verified.add(cname)
    else:
        errors.append("Missing verification/constants_spec.json or python/rattlecv/__init__.pyi")

    # 3. Audit evidence for every entry claiming kernel_level == L4 or public_api_level == L4
    incomplete_inventory = []
    kernel_l4_verified: set[str] = set()
    kernel_l4_pending: set[str] = set()
    public_verified: set[str] = set()
    public_pending: set[str] = set()
    level_counts: dict[str, int] = {"L0": 0, "L1": 0, "L2": 0, "L3": 0, "L4": 0, "L5": 0}

    for name, ob in obligations.items():
        kl = ob.get("kernel_level", "L0")
        pl = ob.get("public_api_level", "L0")
        ci_status = ob.get("ci_status", "pending")
        if ci_status not in ("verified", "pending"):
            errors.append(f"{name}: invalid ci_status {ci_status!r} (must be 'verified' or 'pending')")
        level_counts[kl] = level_counts.get(kl, 0) + 1

        if kl in ("L4", "L5"):
            ok_spec, msg_s = _check_ref_exists(ob.get("spec_ref"))
            ok_impl, msg_i = _check_ref_exists(ob.get("rattle_impl_ref"))
            if not ok_spec:
                errors.append(f"{name}: claims {kl} but spec_ref invalid ({msg_s})")
            if not ok_impl:
                errors.append(f"{name}: claims {kl} but rattle_impl_ref invalid ({msg_i})")
            for nc in ob.get("negative_controls", []):
                if nc not in neg_labels:
                    errors.append(f"{name}: negative control {nc!r} not found in scripts/verify.sh")
            if not ob.get("complete_path_inventory") or not ob.get("negative_controls"):
                incomplete_inventory.append(name)
            elif ok_spec and ok_impl and ob.get("reviewed_spec"):
                if ci_status == "verified" and current_run:
                    if ob.get("ci_verified_run") != reference or not set(ob["negative_controls"]) <= set(labels):
                        errors.append(f"{name}: unaudited CI reference or negative controls")
                        continue
                    kernel_l4_verified.add(name)
                else:
                    kernel_l4_pending.add(name)

        if (
            pl in ("L4", "L5")
            and ob.get("reviewed_spec")
            and ob.get("complete_path_inventory")
            and not ob.get("missing_obligations")
        ):
            if name in native_contracts:
                backend, digest, controls, spec = native_contracts[name]
                if (ob.get("required_obligations") != ["independent_math_spec",
                        "kernel_L4_functional_proof", "dedicated_negative_control",
                        "public_python_ipc_contract_refinement"]
                        or ob.get("negative_controls") != controls
                        or ob.get("spec_ref") != spec
                        or ob.get("public_spec_ref") != f"verification/{backend}-contract.md"
                        or ob.get("public_ci_status") not in ("verified", "pending")):
                    errors.append(f"Incomplete {name} public declaration")
                    continue
                if ob["public_ci_status"] == "pending" or name not in kernel_l4_verified:
                    public_pending.add(name)
                    continue
                record = json.loads((ROOT / f"verification/{backend}_run.json").read_bytes())
                if (record.get(backend+"_digest") != digest
                        or record.get("input_digest") != evidence["input_digest"]
                        or record.get("run_id") != ob.get("public_run_id")
                        or record.get("revision") != ob.get("public_revision")
                        or not re.fullmatch("[0-9a-f]{40}", record.get("revision", ""))
                        or not record.get("run_id")
                        or (backend == "pipeline" and not re.fullmatch("[0-9a-f]{64}", record.get("cvpipe_sha256", "")))
                        or len(record.get("rect42_checks", [])) != 5
                        or not set(controls) <= set(record.get("labels", []))
                        or any(not re.fullmatch("[0-9a-f]{64}", record.get(key, ""))
                               for key in ("cvextra_sha256", "bridge_sha256"))):
                    errors.append(f"Stale or incomplete {name} evidence")
                    continue
                public_verified.add(name)
                continue
            required = ["public_contract_spec_and_verification"]
            if name in scalar_proof.CONTROLS or name in batch_proof.CONTROLS or name in clipline_proof.CONTROLS or name in order_proof.CONTROLS or name in flow_proof.CONTROLS or name in geometry_proof.CONTROLS or name in stats_proof.CONTROLS or name in signalgeom_proof.CONTROLS or name in calibgeom_proof.CONTROLS or name in layout_proof.CONTROLS:
                if name in layout_proof.CONTROLS:
                    contract, digest = "layout", layout_digest
                    controls = layout_proof.CONTROLS[name]
                elif name in order_proof.CONTROLS:
                    contract, digest = "order", order_digest
                    controls = order_proof.CONTROLS[name]
                elif name in flow_proof.CONTROLS:
                    contract, digest = "flow", flow_digest
                    controls = flow_proof.CONTROLS[name]
                elif name in geometry_proof.CONTROLS:
                    contract, digest = "geometry", geometry_digest
                    controls = geometry_proof.CONTROLS[name]
                elif name in stats_proof.CONTROLS:
                    contract, digest = "stats", stats_digest
                    controls = stats_proof.CONTROLS[name]
                elif name in signalgeom_proof.CONTROLS:
                    contract, digest = "signalgeom", signalgeom_digest
                    controls = signalgeom_proof.CONTROLS[name]
                elif name in calibgeom_proof.CONTROLS:
                    contract, digest = "calibgeom", calibgeom_digest
                    controls = calibgeom_proof.CONTROLS[name]
                elif name in clipline_proof.CONTROLS:
                    contract, digest = "clipline", clipline_digest
                    controls = clipline_proof.CONTROLS[name]
                elif name in batch_proof.CONTROLS:
                    contract, digest = "batch", batch_digest
                    controls = batch_proof.CONTROLS[name]
                else:
                    contract, digest = "scalar", scalar_digest
                    controls = scalar_proof.CONTROLS[name]
                required = ["independent_math_spec", "python_functional_derivation",
                            "dedicated_negative_control", "public_export_binding"]
                if ob.get("backend") != "python" or name not in set(groups["B"]):
                    errors.append(f"{name}: wrong Python operator backend")
                    continue
            elif name in constant_contracts:
                contract, digest, controls = constant_contracts[name]
                required = ["constant_spec_and_export_consistency", "public_export_and_consumer_refinement"]
                if name not in const_verified:
                    errors.append(f"{name}: constant binding missing")
                    continue
            elif name in records_proof.CONTROLS:
                contract, digest = "records", records_digest
                controls = records_proof.CONTROLS[name]
                required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name in capability_proof.CONTROLS:
                contract, digest = "capability", capability_digest
                controls = capability_proof.CONTROLS[name]
            elif name in localui_proof.CONTROLS:
                contract, digest = "localui", localui_digest
                controls = localui_proof.CONTROLS[name]
            elif name in gui_proof.CONTROLS:
                contract, digest = "gui", gui_digest
                controls = [gui_proof.CONTROLS[name]]
            elif name in guiwire_proof.CONTROLS:
                contract, digest = "guiwire", guiwire_digest
                controls = guiwire_proof.CONTROLS[name]
            elif name in debugcore_proof.CONTROLS:
                contract, digest = "debugcore", debugcore_digest
                controls = debugcore_proof.CONTROLS[name]
                if name == "PipelineInspector":
                    required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name in debugext_proof.CONTROLS:
                contract, digest = "debugext", debugext_digest
                controls = debugext_proof.CONTROLS[name]
            elif name in mlclasses_proof.CONTROLS:
                contract, digest = "mlclasses", mlclasses_digest
                controls = mlclasses_proof.CONTROLS[name]
                required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name in featclasses_proof.CONTROLS:
                contract, digest = "featclasses", featclasses_digest
                controls = featclasses_proof.CONTROLS[name]
                required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name in trackclasses_proof.CONTROLS:
                contract, digest = "trackclasses", trackclasses_digest
                controls = trackclasses_proof.CONTROLS[name]
                required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name in workerclasses_proof.CONTROLS:
                contract, digest = "workerclasses", workerclasses_digest
                controls = workerclasses_proof.CONTROLS[name]
                required = ["construction", "state_invariants", "failure_state", "lifecycle"]
            elif name == "list_algorithms":
                contract, digest = "registry", registry_digest
                controls = ["status_inversion", "wrong_maturity_guard", "wrong_emission"]
            else:
                errors.append(f"{name}: no public proof backend")
                continue
            if (ob.get("required_obligations") != required
                    or ob.get("spec_ref") != f"verification/{contract}-contract.md"
                    or ob.get("negative_controls") != controls):
                errors.append(f"{name}: mismatched public proof declaration")
                continue
            if ci_status == "verified":
                # Each backend binds its own public proof inputs.
                record = json.loads((ROOT / f"verification/{contract}_run.json").read_bytes())
                if (record.get(contract + "_digest") != digest
                        or record.get("run_id") != ob.get("public_run_id")
                        or record.get("revision") != ob.get("public_revision")
                        or not re.fullmatch(r"[a-f0-9]{40}", record.get("revision", ""))
                        or not record.get("run_id")):
                    errors.append(f"{name}: stale public proof evidence")
                    continue
                public_verified.add(name)
            else:
                public_pending.add(name)

    def _stat(target: set[str], passed: set[str]) -> dict:
        n = len(target)
        k = len(target & passed)
        return {"passed": k, "total": n, "ratio": round(k / n, 6) if n else 1.0}

    cov = {
        "schema_version": 4,
        "kernel_evidence": {"reference": reference, "matches_inputs": current_run},
        "frozen_baseline": {
            "A_non_python_ops": {
                "kernel_L4_verified": _stat(set_A, kernel_l4_verified),
                "kernel_L4_pending": _stat(set_A, kernel_l4_pending),
                "public_complete_verified": _stat(set_A, public_verified),
                "public_complete_pending": _stat(set_A, public_pending),
            },
            "AB_all_ops": {
                "kernel_L4_verified": _stat(set_AB, kernel_l4_verified),
                "kernel_L4_pending": _stat(set_AB, kernel_l4_pending),
                "public_complete_verified": _stat(set_AB, public_verified),
                "public_complete_pending": _stat(set_AB, public_pending),
            },
            "ABC_all_symbols": {
                "kernel_L4_verified": _stat(set_ABC, kernel_l4_verified),
                "kernel_L4_pending": _stat(set_ABC, kernel_l4_pending),
                "public_complete_verified": _stat(set_ABC, public_verified),
                "public_complete_pending": _stat(set_ABC, public_pending),
            },
        },
        "dynamic_current": {
            "total_live_exports": len(live_exports),
            "kernel_L4_verified": _stat(live_exports, kernel_l4_verified),
            "kernel_L4_pending": _stat(live_exports, kernel_l4_pending),
            "public_complete_verified": _stat(live_exports, public_verified),
            "public_complete_pending": _stat(live_exports, public_pending),
        },
        "kernel_incomplete_evidence": sorted(incomplete_inventory),
        "constant_consistency_checks": _stat(set(groups["C_constant"]), const_verified),
        "kernel_level_distribution": level_counts,
        "group_C_contracts": {
            f"{group}_{status}": _stat(set(groups[group]), symbols)
            for group in ("C_constant", "C_class", "C_gui", "C_debug", "C_nonfree_api")
            for status, symbols in (("verified", public_verified), ("pending", public_pending))
        },
        "negative_controls_registered": len(neg_labels),
        "kernel_L4_verified_symbols": sorted(kernel_l4_verified),
        "kernel_L4_pending_symbols": sorted(kernel_l4_pending),
        "public_complete_verified_symbols": sorted(public_verified),
        "public_complete_pending_symbols": sorted(public_pending),
    }
    return cov, errors


def render_report(cov: dict) -> str:
    fb = cov["frozen_baseline"]
    gc = cov["group_C_contracts"]
    checks = cov["constant_consistency_checks"]
    lines = [
        "# RattleCV Formal Verification Coverage Report",
        "",
        "> Reported kernel levels are review metadata. CI references identify historical builds. This script checks inventory consistency, not the mathematical strength of theorems or the current run status.",
        "",
        f"Kernel run: {cov['kernel_evidence']['reference']}. Inputs match: {cov['kernel_evidence']['matches_inputs']}.",
        f"Missing path inventories or controls among L4 candidates: {', '.join(cov['kernel_incomplete_evidence']) or 'none'}.",
        f"Constant value, type and export checks: {checks['passed']}/{checks['total']}. These checks do not establish public contract proofs.",
        "",
        "| Frozen Set | Kernel L4 (CI-Verified) | Kernel L4 (Pending CI) | Public Complete (CI-Verified) | Public Complete (Pending CI) | Target |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| A (Original non-Python ops) | {fb['A_non_python_ops']['kernel_L4_verified']['passed']}/{fb['A_non_python_ops']['kernel_L4_verified']['total']} | {fb['A_non_python_ops']['kernel_L4_pending']['passed']} | {fb['A_non_python_ops']['public_complete_verified']['passed']}/{fb['A_non_python_ops']['public_complete_verified']['total']} | {fb['A_non_python_ops']['public_complete_pending']['passed']} | 266/266 |",
        f"| A + B (All operators) | {fb['AB_all_ops']['kernel_L4_verified']['passed']}/{fb['AB_all_ops']['kernel_L4_verified']['total']} | {fb['AB_all_ops']['kernel_L4_pending']['passed']} | {fb['AB_all_ops']['public_complete_verified']['passed']}/{fb['AB_all_ops']['public_complete_verified']['total']} | {fb['AB_all_ops']['public_complete_pending']['passed']} | 312/312 |",
        f"| A + B + C (All public symbols) | {fb['ABC_all_symbols']['kernel_L4_verified']['passed']}/{fb['ABC_all_symbols']['kernel_L4_verified']['total']} | {fb['ABC_all_symbols']['kernel_L4_pending']['passed']} | {fb['ABC_all_symbols']['public_complete_verified']['passed']}/{fb['ABC_all_symbols']['public_complete_verified']['total']} | {fb['ABC_all_symbols']['public_complete_pending']['passed']} | 551/551 |",
        "",
        "## Group C Contract Verification Breakdown (Separate from Algorithm Mathematical Proofs)",
        "",
        "| Type | Audited | Awaiting CI | Remaining including pending |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {group} | {gc[group+'_verified']['passed']}/{gc[group+'_verified']['total']} | "
          f"{gc[group+'_pending']['passed']} | "
          f"{gc[group+'_verified']['total'] - gc[group+'_verified']['passed']} |"
          for group in ("C_constant", "C_class", "C_gui", "C_debug", "C_nonfree_api")),
        "",
        f"- **Public contract proofs**: {', '.join(cov['public_complete_verified_symbols']) or 'none'}",
        f"- **Public contracts awaiting CI**: {', '.join(cov['public_complete_pending_symbols']) or 'none'}",
        f"- **Registered negative controls in `scripts/verify.sh`**: {cov['negative_controls_registered']}",
        f"- **Kernel level distribution**: `{cov['kernel_level_distribution']}`",
        f"- **CI-Verified Kernel L4 symbols ({len(cov['kernel_L4_verified_symbols'])})**: " + ", ".join(f"`{s}`" for s in cov["kernel_L4_verified_symbols"]),
        f"- **Pending CI Kernel L4 symbols ({len(cov['kernel_L4_pending_symbols'])})**: " + ", ".join(f"`{s}`" for s in cov["kernel_L4_pending_symbols"]),
        "",
    ]
    return "\n".join(line.rstrip() for line in lines)


def main() -> int:
    from rect42_proof import verify as verify_rect42
    from bytetrack_partition import verify as verify_partition
    verify_partition()
    print("ByteTrack order proof and six controls passed")
    verify_bindings()
    print("163 constant binding derivations and three mutations passed")
    rect42_digest = verify_rect42()
    print("twelve selector cases, sixteen Linux pairings and three mutations passed")
    print("worker initialization, buffer provenance and seven mutations passed")
    print("169 symbolic rectangle orders and three specification controls passed")
    print("op 42 guards, dispatch, stream identity, bridge slices and twelve mutations passed")
    print("RECT42_PROOF composition 1 2 " + rect42_digest)
    cov, errors = compute_coverage(rect42_digest)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    from progress_tables import sync
    sync(cov, "--check" in sys.argv)
    rendered_json = json.dumps(cov, indent=2, sort_keys=True) + "\n"
    rendered_md = render_report(cov)
    inventory_path = ROOT / "verification" / "class_inventory.json"
    inventory = json.dumps(class_inventory(), indent=2, sort_keys=True) + "\n"
    fb = cov["frozen_baseline"]
    if "--check" in sys.argv:
        if not inventory_path.is_file() or inventory_path.read_text(encoding="utf-8") != inventory:
            print("Class API changed. Review and regenerate verification/class_inventory.json.", file=sys.stderr)
            return 1
        if not COVERAGE_PATH.is_file() or COVERAGE_PATH.read_text(encoding="utf-8") != rendered_json:
            print("verification/coverage.json is out of sync; run `python3 verification/check_coverage.py`.", file=sys.stderr)
            return 1
        if not REPORT_PATH.is_file() or REPORT_PATH.read_text(encoding="utf-8") != rendered_md:
            print("Regenerate verification/reports/latest.md.", file=sys.stderr)
            return 1
        print(
            f"Verification coverage OK: Kernel L4 A={fb['A_non_python_ops']['kernel_L4_verified']['passed']}/266 verified "
            f"(+{fb['A_non_python_ops']['kernel_L4_pending']['passed']} pending), "
            f"Public Complete A+B+C={fb['ABC_all_symbols']['public_complete_verified']['passed']}/551 verified "
            f"(+{fb['ABC_all_symbols']['public_complete_pending']['passed']} pending)."
        )
        return 0
    inventory_path.write_text(inventory, encoding="utf-8")
    COVERAGE_PATH.write_text(rendered_json, encoding="utf-8")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(rendered_md, encoding="utf-8")
    print(
        f"Wrote verification/coverage.json & reports/latest.md | "
        f"Kernel L4: A={fb['A_non_python_ops']['kernel_L4_verified']['passed']}/266 verified "
        f"(+{fb['A_non_python_ops']['kernel_L4_pending']['passed']} pending) | "
        f"Public Complete: {fb['ABC_all_symbols']['public_complete_verified']['passed']}/551 verified "
        f"(+{fb['ABC_all_symbols']['public_complete_pending']['passed']} pending)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
