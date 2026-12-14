import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
print("cwd", os.getcwd())
print("git on path", any(str(p).lower().endswith("git.exe") for d in os.environ.get("PATH", "").split(os.pathsep) for p in [Path(d) / "git.exe"] if p.exists()))
for args in (["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain"]):
    try:
        out = subprocess.check_output(args, cwd=ROOT, text=True)
        print(args, "ok", len(out), repr(out[:50]))
    except Exception as error:
        print(args, "fail", type(error).__name__, error)
