import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd


def _count_words(text):
    return len(str(text or "").split())


def _project_root() -> Path:
    hyper_root = Path(__file__).resolve().parents[2]
    outer_root = hyper_root.parent
    return outer_root if (outer_root / "paper_review.py").is_file() else hyper_root


def _import_paper_review():
    root = _project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from paper_review import run_review  # type: ignore

    return run_review


def _score_prompt_for_dir(dname: str) -> str:
    name = Path(dname).name
    if name.endswith("_val") or name.endswith("_test"):
        return os.getenv("PHILOSOPHY_BLIND_REVIEW_PROMPT", "review_system_blind.md")
    return os.getenv("PHILOSOPHY_REVIEW_PROMPT", "review_system.md")


def _review_model_for_dir(dname: str) -> str:
    name = Path(dname).name
    if name.endswith("_val") or name.endswith("_test"):
        return os.getenv("PHILOSOPHY_BLIND_REVIEW_MODEL") or os.getenv("PHILOSOPHY_REVIEW_MODEL") or os.getenv("REVIEW_MODEL", "gemini-3.1-flash-lite-preview")
    return os.getenv("PHILOSOPHY_REVIEW_MODEL") or os.getenv("REVIEW_MODEL", "gemini-3.1-flash-lite-preview")


def _safe_metric_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _parse_review_breakdown(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    scores: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or "Score" in stripped or "---" in stripped:
            continue
        cells = [cell.strip().strip("*") for cell in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        key = _safe_metric_key(cells[0])
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", cells[1])
        if key and match:
            scores[key] = float(match.group(1))
    return scores


def _run_scalar_reviews(dname: Path, completed_task_ids: list[str]) -> tuple[float | None, dict[str, dict]]:
    if os.getenv("PHILOSOPHY_SCALAR_EVAL", "1").lower() in {"0", "false", "no"}:
        return None, {}
    run_review = _import_paper_review()
    review_dir = dname / "scalar_reviews"
    review_dir.mkdir(parents=True, exist_ok=True)
    model = _review_model_for_dir(str(dname))
    prompt_name = _score_prompt_for_dir(str(dname))
    workers = max(1, int(os.getenv("PHILOSOPHY_SCALAR_WORKERS", "1")))

    def review_one(task_id: str) -> tuple[str, dict]:
        essay_path = dname / "agent_evals" / task_id / "essay.md"
        if not essay_path.is_file():
            return task_id, {"path": str(essay_path), "scalar_score_10": None, "error": "missing essay.md"}
        review_path = review_dir / f"{task_id}_review.md"
        try:
            review_md, score = run_review(essay_path, model=model, write_path=review_path, prompt_name=prompt_name)
            return task_id, {
                "path": str(essay_path),
                "review_path": str(review_path),
                "scalar_score_10": score,
                "review_chars": len(review_md),
                "breakdown": _parse_review_breakdown(review_path),
            }
        except Exception as exc:  # noqa: BLE001
            return task_id, {"path": str(essay_path), "scalar_score_10": None, "error": repr(exc)}

    with ThreadPoolExecutor(max_workers=min(workers, len(completed_task_ids) or 1)) as executor:
        rows = dict(executor.map(review_one, completed_task_ids))
    scores = [row["scalar_score_10"] for row in rows.values() if isinstance(row.get("scalar_score_10"), (int, float))]
    return (sum(scores) / len(scores) if scores else None), rows


def report(dname, suffix=""):
    path = os.path.join(dname, f"predictions{suffix}.csv")
    df = pd.read_csv(path, dtype=str)
    essays = df["prediction"].fillna("")
    word_counts = essays.map(_count_words)
    completed = word_counts > 0
    completed_task_ids = [str(x) for x in df.loc[completed, "task_id"].tolist()]
    scalar_score, scalar_tasks = _run_scalar_reviews(Path(dname), completed_task_ids)
    completion_score = float(completed.mean()) if len(completed) else 0.0
    overall_score = float(scalar_score) if scalar_score is not None else completion_score

    report_data = {
        "overall_score": overall_score,
        "scalar_score_10": scalar_score,
        "score_name": "direct_scalar_llm_review" if scalar_score is not None else "artifact_completion",
        "artifact_completion_rate": completion_score,
        "total": int(len(df)),
        "completed": int(completed.sum()),
        "average_word_count": float(word_counts.mean()) if len(word_counts) else 0.0,
        "task_ids_completed": df.loc[completed, "task_id"].tolist(),
        "task_ids_failed": df.loc[~completed, "task_id"].tolist(),
        "scalar_tasks": scalar_tasks,
        "note": "Philosophy writing report: overall_score is scalar peer-review score when available, else artifact completion.",
    }

    report_path = os.path.join(dname, f"report{suffix}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    return report_data, report_path
