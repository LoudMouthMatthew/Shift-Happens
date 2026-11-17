"""Repository-level guardrails for shared post-midterm development.

These tests intentionally avoid Colab/GCS access. They protect portable source
code from machine-specific paths and prevent common credential material from
being committed to the repository.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".py", ".yml", ".yaml", ".json", ".md", ".txt", ".toml", ".sh", ".tex", ".bib"
}


def _tracked_paths():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [ROOT / item.decode("utf-8") for item in raw.split(b"\0") if item]


def _portable_python_paths():
    # A future scripts/orchestration/ area may intentionally contain Colab/GCS
    # bootstrap details. Normal library and experiment scripts must remain
    # portable and receive paths/devices through arguments or configuration.
    paths = list((ROOT / "src").rglob("*.py"))
    paths += [
        path
        for path in (ROOT / "scripts").rglob("*.py")
        if "orchestration" not in path.relative_to(ROOT / "scripts").parts
    ]
    return sorted(paths)


def test_core_source_has_no_machine_or_colab_specific_paths():
    forbidden = (
        "/content/",
        "gs://",
        "/Users/",
        "\\Users\\",
        "cuda:0",
        "NVIDIA A100",
        "NVIDIA H100",
    )
    offenders = []
    for path in _portable_python_paths():
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token!r}")
    assert not offenders, (
        "Portable source must not hardcode Colab/GCS/local-machine/hardware "
        "details; pass them through arguments/configuration instead:\n"
        + "\n".join(offenders)
    )


def test_no_tracked_credentials_or_secret_material():
    forbidden_names = {
        ".env",
        "credentials.json",
        "service-account.json",
        "service_account.json",
    }
    forbidden_fragments = (
        "gh" + "p_",
        "github_" + "pat_",
        "GOC" + "SPX-",
        "-----BEGIN " + "PRIVATE KEY-----",
        '"private_' + 'key"',
    )

    offenders = []
    for path in _tracked_paths():
        lower_name = path.name.lower()
        if lower_name in forbidden_names:
            offenders.append(str(path.relative_to(ROOT)))
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(fragment in text for fragment in forbidden_fragments):
            offenders.append(str(path.relative_to(ROOT)))

    assert not offenders, (
        "Credential-like material must never be committed; use runtime secrets "
        "or local credential stores instead: " + ", ".join(sorted(set(offenders)))
    )


def test_no_tracked_checkpoint_or_local_environment_files():
    forbidden_suffixes = {".pt", ".pth", ".ckpt"}
    offenders = []
    for path in _tracked_paths():
        name = path.name.lower()
        if path.suffix.lower() in forbidden_suffixes or name == ".env":
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, (
        "Generated checkpoints/local environment files do not belong in Git: "
        + ", ".join(offenders)
    )
