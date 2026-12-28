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
    runs = {}
    for name in accepted:
        run_id = obligations[name]["public_run_id"]
        runs[run_id] = runs.get(run_id, 0) + 1
    rows.append("")
    rows.append(("公开契约验收记录　" if zh else "Public evidence runs  ") +
                " · ".join(f"[{rid}](https://github.com/Sakiel2025/RattleCV/actions/runs/{rid}) "
                           + (f"（{count} 项）" if zh else f"({count})")
                           for rid, count in sorted(runs.items())))
    return "\n".join(rows + ["", END])


def sync(cov, check):
    updates = {}
    for path in FILES:
        text = path.read_text(encoding="utf8")
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) >= text.index(END):
            raise ValueError(f"Invalid coverage markers in {path.name}")
        revised = text[:text.index(START)] + render(cov, path == FILES[0]) + text[text.index(END)+len(END):]
        if text != revised:
            updates[path] = revised
    if check and updates:
        raise ValueError("Stale public progress tables. Run python verification/check_coverage.py")
    for path, data in updates.items():
        path.write_bytes(data.encode("utf8"))
