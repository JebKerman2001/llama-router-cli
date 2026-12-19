"""Configuration and Hugging Face cache helpers."""

import os
from pathlib import Path

_base_url = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")


def get_base_url() -> str:
    return _base_url


def set_base_url(url: str) -> None:
    global _base_url
    _base_url = url.strip().rstrip("/")


def _default_hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


HF_HUB_DIR = _default_hf_hub_dir()
HISTORY_FILE = (
    Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    / "llama_cli_history"
)


def conn_error(exc: Exception) -> str:
    return (
        f"Could not connect to llama-server at {get_base_url()}: {exc}\n"
        "Make sure llama-server is running (or set LLAMA_SERVER_URL / --url)."
    )


def extract_hf_repo(args_list: list[str]) -> str | None:
    for i, arg in enumerate(args_list):
        if arg == "--hf-repo" and i + 1 < len(args_list):
            return args_list[i + 1]
    return None


def hf_repo_dir(hf_repo: str | None) -> Path | None:
    if not hf_repo:
        return None
    repo_id = hf_repo.split(":", 1)[0].strip()
    if "/" not in repo_id:
        return None
    slug = repo_id.replace("/", "--")
    return HF_HUB_DIR / f"models--{slug}"


def hf_blobs_dir(hf_repo: str | None) -> Path | None:
    repo_dir = hf_repo_dir(hf_repo)
    return (repo_dir / "blobs") if repo_dir is not None else None


def hf_is_cached(hf_repo: str | None) -> bool:
    repo_dir = hf_repo_dir(hf_repo)
    if repo_dir is None or not repo_dir.exists():
        return False
    blobs_dir = repo_dir / "blobs"
    if not blobs_dir.exists() or any(blobs_dir.glob("*.downloadInProgress")):
        return False
    snapshots_dir = repo_dir / "snapshots"
    return snapshots_dir.exists() and any(snapshots_dir.glob("*/*.gguf"))


def dir_bytes(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    total = 0
    try:
        for entry in path.iterdir():
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def fmt_bytes(num_bytes: int, empty: str = "-") -> str:
    if num_bytes <= 0:
        return empty
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024**2)
    return f"{mb:.1f} MB"
