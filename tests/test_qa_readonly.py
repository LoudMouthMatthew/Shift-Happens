"""Regression: --skip-rebuild must be a read-only verification command."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QA_FILES = (
    ROOT / "manifests/qa/qa_summary.md",
    ROOT / "manifests/qa/qa_results.json",
    ROOT / "manifests/qa/prior_shift.csv",
    ROOT / "manifests/qa/split_counts.csv",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_skip_rebuild_does_not_modify_committed_qa_artifacts():
    before = {path: _sha256(path) for path in QA_FILES}
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.qa_splits", "--skip-rebuild"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "read-only; QA artifacts not rewritten" in completed.stdout
    after = {path: _sha256(path) for path in QA_FILES}
    assert after == before
