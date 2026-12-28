"""Source-linked decision tables for cvextra and the Linux bridge."""
import ast
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def function(source, name):
    found = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name]
    need(len(found) == 1 and not found[0].decorator_list
         and ast.dump(found[0].args) == ast.dump(ast.parse("def f(): pass").body[0].args), name)
    return found[0].body


def normalize(source, worker):
    body = function(source, "_lib_path" if worker else "_cmd")
    key = "RATTLECV_LIB" if worker else "RATTLECV_EXTRA_BIN"
    package = "rattlecv.__file__" if worker else "__file__"
    filename = "librcv.so" if worker else "cvextra"
    env = f'custom = os.environ.get("{key}")'
    bundle = f'bundled = Path({package}).resolve().parent / "_bin" / "{filename}"'
    need(ast.dump(body[0]) == ast.dump(ast.parse(env).body[0]), "override key")
    if worker:
        need(ast.dump(body[2]) == ast.dump(ast.parse("import rattlecv").body[0]), "package")
    need(ast.dump(body[3 if worker else 2]) == ast.dump(ast.parse(bundle).body[0]), "bundle")
    need(len(body) == 6, "selector length")
    # Lower all return paths to independent abstract source tags. Bundle
    # presence and override truth are free variables, never probed on disk.
    choices = {
        "custom" if worker else "[custom]": "override",
        "str(bundled)" if worker else "[str(bundled)]": "wheel",
        'str(Path(__file__).resolve().parents[1] / "build/librcv.so")' if worker else
        '[str(ROOT / "bazel-bin" / "extra_cli" / "cvextra")]': "checkout",
    }
    forms = {ast.dump(ast.parse(expr, mode="eval").body): tag for expr, tag in choices.items()}

    def returned(node):
        need(isinstance(node, ast.Return) and ast.dump(node.value) in forms, "selector target")
        return forms[ast.dump(node.value)]

    guards = [body[1], body[4 if worker else 3]]
    for node in guards:
        need(isinstance(node, ast.If) and len(node.body) == 1 and not node.orelse, "selector branch")
    if not worker:
        wsl = ast.parse("""
if os.name == "nt":
    distro = os.environ.get("RATTLECV_WSL", "Ubuntu-24.04")
    drive = ROOT.drive.rstrip(":").lower()
    rest = ROOT.as_posix().split(":", 1)[1]
    wsl_bin = f"/mnt/{drive}{rest}/bazel-bin/extra_cli/cvextra"
    return ["wsl", "-d", distro, "--", wsl_bin]
""").body[0]
        need(ast.dump(body[4]) == ast.dump(wsl), "WSL route")
        roots = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "ROOT" for t in n.targets)]
        need(len(roots) == 1 and ast.dump(roots[0]) ==
             ast.dump(ast.parse("ROOT = Path(__file__).resolve().parents[2]").body[0]), "source root")

    def predicate(node, env):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return all(predicate(child, env) for child in node.values)
        key = ast.dump(node)
        need(key in env, "selector predicate")
        return env[key]

    table = {}
    for override, present, windows in product((False, True), repeat=3):
        if worker and windows:
            continue
        env = {ast.dump(ast.parse(expr, mode="eval").body): value for expr, value in [
            ("custom", override), ("bundled.is_file()", present), ('os.name != "nt"', not windows)]}
        actual = "wsl" if windows else returned(body[-1])
        for node in guards:
            if predicate(node.test, env):
                actual = returned(node.body[0])
                break
        expected = "override" if override else "wsl" if windows else "wheel" if present else "checkout"
        need(actual == expected, "selection priority")
        table[override, present, windows] = actual
    return table


def verify():
    extra = (ROOT / "python/rattlecv/_extra.py").read_text(encoding="utf8")
    native = (ROOT / "python/native_worker.py").read_text(encoding="utf8")
    binary = normalize(extra, False)
    library = normalize(native, True)
    # A custom binary or library has no provenance from the project build.
    # Even mixing a wheel and a checkout requires a compatible artifact pair.
    for (custom_bin, bundled_bin, win), exe in binary.items():
        if win:
            continue
        for (custom_lib, bundled_lib, _), lib in library.items():
            provenance = ("external" if "override" in (exe, lib) else
                          "mixed" if exe != lib else "same-source")
            expected = ("external" if custom_bin or custom_lib else
                        "mixed" if bundled_bin != bundled_lib else "same-source")
            need(provenance == expected, "artifact pairing")
    for src, old, new, error in [
        (extra, 'os.name != "nt" and bundled.is_file()', 'bundled.is_file()', 'selection priority'),
        (extra, '"RATTLECV_EXTRA_BIN"', '"RATTLECV_LIB"', 'override key'),
        (native, "return str(bundled)", "return custom", "selection priority"),
    ]:
        need(src.count(old) == 1, "ambiguous selector mutation")
        try:
            normalize(src.replace(old, new), src is native)
        except ValueError as exc:
            need(str(exc) == error, "wrong selector rejection")
        else:
            raise ValueError("selector mutation survived")


if __name__ == "__main__":
    verify()
    print("twelve selector cases and three mutations passed")
