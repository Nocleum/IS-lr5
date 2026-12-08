from __future__ import annotations
import hashlib, json, os, random, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_json(value: Any, path: str | Path) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def append_jsonl(path: str | Path, value: Any) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        f.flush()


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists(): return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip(): rows.append(json.loads(line))
    return rows


def git_info(require_clean: bool = False) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        dirty = bool(status.strip())
        if require_clean and dirty:
            raise RuntimeError("Итоговый эксперимент запрещён: git working tree не чистый.")
        return {"commit": commit, "dirty": dirty}
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        if require_clean:
            raise RuntimeError("Перед итоговой серией нужен Git-коммит.") from e
        return {"commit": None, "dirty": None}


def package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def deterministic_seed(task_id: str, attempt_no: int) -> int:
    payload = f"{task_id}:{attempt_no}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def pass_metrics(successes: int, n: int, max_k: int = 5) -> list[dict]:
    """Finite-sample pass@k / pass^k estimators from the course specification."""
    import math
    if not (0 <= successes <= n) or n < 1:
        raise ValueError("Require 0 <= successes <= n and n >= 1")
    out = []
    for k in range(1, min(max_k, n) + 1):
        denom = math.comb(n, k)
        pass_all = math.comb(successes, k) / denom if successes >= k else 0.0
        fail_all = math.comb(n - successes, k) / denom if n - successes >= k else 0.0
        out.append({"k": k, "pass_power_k": pass_all, "pass_at_k": 1.0 - fail_all})
    return out


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0: return None, None
    p = successes / n
    den = 1.0 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * ((p*(1-p)/n + z*z/(4*n*n)) ** 0.5) / den
    return max(0.0, center-half), min(1.0, center+half)


def resolve_hf_revision(repo: str) -> str | None:
    slug = "models--" + repo.replace("/", "--")
    roots = []
    if os.getenv("HF_HUB_CACHE"): roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.getenv("HF_HOME"): roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache/huggingface/hub")
    for root in roots:
        ref = root / slug / "refs/main"
        if ref.exists():
            value = ref.read_text(encoding="utf-8").strip()
            if value: return value
    return None
