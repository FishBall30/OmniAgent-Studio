"""Record real test/lint commands, exit codes, source hashes, and unmodified output."""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    results = []
    for arguments in [["-m", "ruff", "check", "."], ["-m", "pytest", "-q"]]:
        completed = subprocess.run([sys.executable, *arguments], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        results.append({"command": ["python", *arguments], "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(completed.stdout, end="")
        print(completed.stderr, end="", file=sys.stderr)
    source_hashes = {
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ["agent", "memory", "tools", "prompts", "scripts", "tests"]
        for path in sorted((root / directory).glob("*.py"))
    }
    source_hashes["app.py"] = hashlib.sha256((root / "app.py").read_bytes()).hexdigest()
    report = {"recorded_utc": datetime.now(UTC).isoformat(), "python": platform.python_version(),
              "platform": platform.system(), "checks": results, "source_sha256": source_hashes,
              "scope": "Local CPU tools and scripted controller; not model/GPU validation"}
    output = root / "experiments" / "validation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(r["exit_code"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
