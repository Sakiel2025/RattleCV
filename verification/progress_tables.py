"""Keep the bilingual public coverage tables tied to the generated inventory."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- public-coverage:start -->"
END = "<!-- public-coverage:end -->"
FILES = [ROOT / "docs/verification-100-plan.md", ROOT / "docs/verification-progress.md"]


def render(cov, zh):
    rows = [START, ""]
    rows += ["| 固定范围 | 已验收的完整契约 | 待验收 | 距目标还差 |" if zh else
             "| Frozen set | Accepted public contracts | Pending | Remaining |",
             "|---|---:|---:|---:|"]
    for key, label, en in [
        ("A_non_python_ops", "非 Python 组合算子", "Non-composite operators"),
        ("AB_all_ops", "全部算子", "All operators"),
        ("ABC_all_symbols", "全部公开符号", "All public symbols"),
    ]:
        group = cov["frozen_baseline"][key]
        ok, pending = group["public_complete_verified"], group["public_complete_pending"]
        n, total = ok["passed"], ok["total"]
        ratio = f"{n / total:.2%}"
        cell = f"{n}/{total}（{ratio}）" if zh else f"{n}/{total} ({ratio})"
        rows.append(f"| {label if zh else en} | {cell} | {pending['passed']} | {total-n} |")
    if zh:
        rows += ["", "三个范围逐层包含，不能相加。待验收项仍计入缺口。只有公开接口的完整契约通过验收，才计入已验收列。",
                 "", "## 待验收明细"]
    rows += ["", "| 契约类型 | 已验收 | 待验收 |" if zh else
             "| Contract family | Accepted | Pending |", "|---|---:|---:|"]
    obligations = json.loads((ROOT / "verification/obligations.json").read_bytes())["obligations"]
    accepted = set(cov["public_complete_verified_symbols"])
    awaiting = set(cov["public_complete_pending_symbols"])
    if accepted & awaiting:
        raise ValueError("An obligation cannot be both accepted and pending")
    names = {"A": ("非组合算子", "Non-composite operators"),
             "B": ("Python 组合算子", "Python operators"),
             "C_constant": ("常量", "Constants"), "C_class": ("类", "Classes"),
             "C_gui": ("图形界面", "GUI"), "C_debug": ("调试", "Debug"),
             "C_nonfree_api": ("管理接口", "Registry queries")}
    for key, labels in names.items():
        members = {n for n, ob in obligations.items() if ob["baseline_group"] in
                   (("A1", "A2") if key == "A" else (key,))}
        rows.append(f"| {labels[0 if zh else 1]} | {len(accepted & members)}/{len(members)} | {len(awaiting & members)} |")
    renewed = sorted(n for n in awaiting if obligations[n]["spec_ref"] in
                     ("verification/options-contract.md", "verification/scalar-contract.md"))
    if renewed:
        rows += ["", (f"其中 {len(renewed)} 项因排序修复涉及共享模块而重验，已包含在待验收数中。" if zh else
                     f"Pending includes {len(renewed)} rechecks after the shared sorting module changed."),
                 "", ", ".join(f"`{name}`" for name in renewed)]
    if zh:
        pending_ops = sorted(n for n in awaiting if obligations[n]["baseline_group"] in ("A1", "A2", "B"))
        if pending_ops:
            rows += ["", "**待验收算子**　" + "、".join(f"`{n}`" for n in pending_ops)]
        kernels = len(cov["kernel_L4_verified_symbols"])
        rows += ["", f"内核功能证明已验收 **{kernels}/266**。这项单独统计，不直接计入上方三个目标。"]
        remaining = sorted(set(cov["kernel_L4_verified_symbols"]) - accepted)
        rows += ["", f"**已有内核证明、尚未验收公开契约的算子共 {len(remaining)} 项**，其中 {len(set(remaining) & awaiting)} 项待验收。"]
        if remaining:
            rows += ["", "<details><summary>展开优先处理的算子名单</summary>", "",
                     "、".join(f"`{name}`" for name in remaining), "", "</details>"]
        return "\n".join(rows + ["", END])
    return "\n".join(rows + ["", evidence_links(accepted, obligations, zh), "", END])


def evidence_links(accepted, obligations, zh):
    runs = {}
    for name in accepted:
        run_id = obligations[name]["public_run_id"]
        runs[run_id] = runs.get(run_id, 0) + 1
    return (("" if zh else "Public evidence runs  ") +
                " · ".join(f"[{rid}](https://github.com/Sakiel2025/RattleCV/actions/runs/{rid}) "
                           + (f"（{count} 项）" if zh else f"({count})")
                           for rid, count in sorted(runs.items())))


def sync(cov, check):
    updates = {}
    for path in FILES:
        text = path.read_text(encoding="utf8")
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) >= text.index(END):
            raise ValueError(f"Invalid coverage markers in {path.name}")
        revised = text[:text.index(START)] + render(cov, path == FILES[0]) + text[text.index(END)+len(END):]
        if path == FILES[0]:
            begin, end = "<!-- evidence:start -->", "<!-- evidence:end -->"
            if revised.count(begin) != 1 or revised.count(end) != 1 or revised.index(begin) >= revised.index(end):
                raise ValueError("Invalid evidence markers")
            obs = json.loads((ROOT / "verification/obligations.json").read_bytes())["obligations"]
            links = evidence_links(cov["public_complete_verified_symbols"], obs, True)
            revised = "\n".join([revised[:revised.index(begin)+len(begin)], "", links, "", revised[revised.index(end):]])
        if text != revised:
            updates[path] = revised
    if check and updates:
        raise ValueError("Stale public progress tables. Run python verification/check_coverage.py")
    for path, data in updates.items():
        path.write_bytes(data.encode("utf8"))
