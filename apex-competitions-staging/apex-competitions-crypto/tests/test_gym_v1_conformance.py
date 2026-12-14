"""gym_v1 contract conformance check.

Catches the class of bug where a competition's Player subclass declares reset/act with
signatures gym_v1's server never calls — which TypeErrors in a real sandbox but is
invisible to tests/run_local.py, because run_local bypasses the HTTP layer entirely.

Static: compares each Player subclass's declared parameter names against the abstract
base in _shared/gym_v1/player.py. No imports of competition code, no Docker.
"""
import ast, pathlib, sys

def params(node):
    a = node.args
    return [p.arg for p in a.posonlyargs + a.args + a.kwonlyargs if p.arg != "self"]

def base_sigs(p):
    tree = ast.parse(p.read_text())
    out = {}
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Player"]:
        for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
            out[fn.name] = set(params(fn))
    return out

fails, checked = [], 0
for repo in sorted(pathlib.Path(".").glob("apex-competitions-*")):
    gp = repo / "_shared/gym_v1/player.py"
    if not gp.exists(): continue
    want = base_sigs(gp)
    for f in sorted(repo.glob("**/launch.py")) + sorted(repo.glob("_shared/**/*.py")):
        try: tree = ast.parse(f.read_text())
        except SyntaxError: continue
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            if not any(getattr(b, "id", getattr(b, "attr", "")) == "Player" for b in cls.bases): continue
            checked += 1
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
                if fn.name in want:
                    got = set(params(fn))
                    missing = want[fn.name] - got
                    if missing:
                        fails.append(f"{f}::{cls.name}.{fn.name} cannot accept {sorted(missing)}")
print(f"Player subclasses checked: {checked}")
print(f"CONTRACT VIOLATIONS: {len(fails)}")
for x in fails: print("  !!", x)
sys.exit(1 if fails else 0)
