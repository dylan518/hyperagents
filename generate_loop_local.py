#!/usr/bin/env python3
"""Docker-free HyperAgents generation loop.

This is a local backend for the upstream `generate_loop.py` algorithm. It keeps
the same archive, patch inheritance, meta-agent, parent-selection, and domain
evaluation mechanics, but replaces Docker container execution with an isolated
filesystem snapshot and subprocess calls.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.domain_utils import get_domain_eval_subset, get_domain_splits, get_domain_stagedeval_samples
from utils.git_utils import commit_repo, get_git_commit_hash
from utils.gl_utils import (
    get_patch_files,
    get_score,
    load_archive_data,
    select_parent,
    update_and_save_archive,
    update_node_metadata,
)


HYPER_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = HYPER_ROOT.parent
TASKS_REL_PATH = Path("hyperagents/domains/philosophy_writing/tasks.jsonl")


ROTATING_TOPICS = {
    "train": [
        "moral responsibility and manipulation",
        "testimony and understanding",
        "promising and practical reasons",
        "personal identity",
        "epistemic injustice",
        "moral luck",
        "perception and representation",
        "collective responsibility",
        "practical rationality",
        "meaning in life",
        "knowledge and luck",
        "reasons and rationality",
        "agency and weakness of will",
        "blame and forgiveness",
        "attention and value",
    ],
    "val": [
        "artistic meaning",
        "political legitimacy",
        "emotion and judgment",
        "privacy and autonomy",
        "scientific explanation",
        "trust and expertise",
        "punishment and desert",
        "language and social power",
        "democracy and knowledge",
        "death and harm",
    ],
    "test": [
        "artificial intelligence and moral status",
        "time and ethical obligation",
        "consciousness and value",
        "free speech and recognition",
        "memory and responsibility",
        "human enhancement",
    ],
}


EXCLUDE_FROM_COPY = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "outputs",
    "logs",
    "papers/elo_snapshots",
    "papers/evals",
    "papers/blind_evals",
}


def _excluded(rel_path: str) -> bool:
    norm = rel_path.replace(os.sep, "/")
    parts = Path(norm).parts
    if any(part in {".git", ".venv", "venv", "__pycache__"} for part in parts):
        return True
    return any(norm == prefix or norm.startswith(prefix.rstrip("/") + "/") for prefix in EXCLUDE_FROM_COPY)


def _copy_repo_snapshot(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src).as_posix()
        if rel_root and _excluded(rel_root):
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if not _excluded((Path(rel_root) / d).as_posix() if rel_root else d)]
        out_root = dst / rel_root if rel_root else dst
        out_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            rel_file = (Path(rel_root) / fname).as_posix() if rel_root else fname
            if not _excluded(rel_file):
                shutil.copy2(Path(root) / fname, out_root / fname)


def _ensure_philosophy_support_files(repo_dir: Path) -> None:
    """Make outer-project philosophy assets available inside the evolving repo."""
    support_files = [
        "philosophy_agent.py",
        "paper_review.py",
    ]
    for rel in support_files:
        src = PROJECT_ROOT / rel
        if src.is_file():
            dst = repo_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    prompt_src = PROJECT_ROOT / "prompts"
    prompt_dst = repo_dir / "prompts"
    if prompt_src.is_dir():
        prompt_dst.mkdir(parents=True, exist_ok=True)
        for name in (
            "planner_system.md",
            "actor_system.md",
            "review_system.md",
            "review_system_blind.md",
            "elo_pairwise.md",
            "elo_pairwise_blind.md",
        ):
            src = prompt_src / name
            if src.is_file():
                shutil.copy2(src, prompt_dst / name)


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str], log_path: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True) if log_path else None
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if log_path:
        with log_path.open("a", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.write(proc.stdout or "")
            f.write(proc.stderr or "")
            f.write(f"\n[exit {proc.returncode}]\n")
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc


def _env_for_snapshot(repo_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    pythonpath = [str(repo_dir / "hyperagents"), str(repo_dir)]
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(pythonpath + existing)
    if env.get("GEMINI_API_KEY") and not env.get("GOOGLE_API_KEY"):
        env["GOOGLE_API_KEY"] = env["GEMINI_API_KEY"]
    return env


def _init_repo(repo_dir: Path) -> str:
    _run(["git", "init", "-q"], cwd=repo_dir, env=os.environ.copy())
    return commit_repo(str(repo_dir), commit_message="snapshot base") or "HEAD"


def apply_diffs_local(repo_dir: Path, patch_files: list[str] | None, *, log_path: Path) -> str:
    for patch_file in patch_files or []:
        patch_path = Path(patch_file)
        if not patch_path.is_file() or not patch_path.read_text(encoding="utf-8", errors="ignore").strip():
            continue
        _run(["git", "apply", "--reject", str(patch_path)], cwd=repo_dir, env=os.environ.copy(), log_path=log_path)
    return commit_repo(str(repo_dir), commit_message="apply inherited patches") or "HEAD"


def _rotating_topics(split: str, generation: int, count: int) -> list[str]:
    pool = ROTATING_TOPICS.get(split, ROTATING_TOPICS["train"])
    start = (generation * count) % len(pool)
    return [pool[(start + idx) % len(pool)] for idx in range(count)]


def _write_rotating_philosophy_tasks(repo_dir: Path, gen_output_dir: Path, current_genid: int | str, eval_samples: list[int]) -> None:
    try:
        generation = int(current_genid)
    except Exception:
        generation = 0
    train_n = max(1, int(eval_samples[0])) if eval_samples else 3
    val_n = 2
    test_n = 2
    rows: list[dict[str, object]] = []
    split_specs = [
        ("train", "phil_train", "visible", train_n),
        ("val", "phil_val", "blind", val_n),
        ("test", "phil_test", "blind", test_n),
    ]
    for split, prefix, visibility, count in split_specs:
        for idx, topic in enumerate(_rotating_topics(split, generation, count), 1):
            rows.append(
                {
                    "task_id": f"{prefix}_g{generation:03d}_{idx:03d}",
                    "prompt": topic,
                    "source_packet": "",
                    "topic": topic,
                    "split": split,
                    "metadata": {
                        "visibility": visibility,
                        "target_length": "Write a complete analytical philosophy paper of roughly 4-12 pages.",
                        "allowed_tools": ["read_draft", "search_replace", "write_draft", "search_openalex"],
                        "rotating_topic": True,
                        "generation_id": current_genid,
                    },
                }
            )
    tasks_path = repo_dir / TASKS_REL_PATH
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    tasks_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    (gen_output_dir / "topics.json").write_text(
        json.dumps(
            {
                "generation": generation,
                "train": [row["topic"] for row in rows if row["split"] == "train"],
                "val": [row["topic"] for row in rows if row["split"] == "val"],
                "test": [row["topic"] for row in rows if row["split"] == "test"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _copy_visible_context(output_dir: Path, dest: Path, current_genid: int | str) -> Path:
    """Copy prior archive/eval context, excluding held-out eval folders and repo snapshots."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in output_dir.iterdir():
        name = item.name
        if name == f"gen_{current_genid}":
            continue
        if name.startswith("gen_") and item.is_dir():
            out_gen = dest / name
            out_gen.mkdir(parents=True, exist_ok=True)
            for child in item.iterdir():
                if child.name.endswith("_eval_val") or child.name.endswith("_eval_test"):
                    continue
                if child.name in {"repo", "agent_workspace"}:
                    continue
                if child.is_dir():
                    shutil.copytree(child, out_gen / child.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(child, out_gen / child.name)
        elif item.name == "archive.jsonl":
            shutil.copy2(item, dest / item.name)
    return dest


def _read_json_if_exists(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_archive_node_record_local(output_dir: Path, genid: int | str, domains: list[str]) -> dict:
    gen_dir = output_dir / f"gen_{genid}"
    metadata = _read_json_if_exists(gen_dir / "metadata.json") or {}
    record = {
        "genid": genid,
        "metadata_path": str(gen_dir / "metadata.json"),
        "parent_genid": metadata.get("parent_genid"),
        "run_eval": metadata.get("run_eval"),
        "run_full_eval": metadata.get("run_full_eval"),
        "valid_parent": metadata.get("valid_parent"),
        "curr_patch_files": metadata.get("curr_patch_files", []),
        "patch_metadata": metadata.get("patch_metadata", {}),
        "meta_rationale_path": metadata.get("meta_rationale_path"),
        "meta_rationale_json_path": metadata.get("meta_rationale_json_path"),
        "scores": {},
        "task_outputs": {},
    }
    for domain in domains:
        for split in get_domain_splits(domain) or ["train"]:
            score = get_score(domain, str(output_dir), genid, split=split)
            if score is not None:
                record["scores"][f"{domain}:{split}"] = score
        eval_dir = gen_dir / f"{domain}_eval"
        pred_path = eval_dir / "predictions.csv"
        report_path = eval_dir / "report.json"
        if pred_path.exists() or report_path.exists():
            record["task_outputs"][domain] = {
                "predictions_path": str(pred_path) if pred_path.exists() else None,
                "report_path": str(report_path) if report_path.exists() else None,
            }
    with (output_dir / "archive_records.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def _load_report(path: Path) -> dict:
    return _read_json_if_exists(path) or {}


def _flatten_metric(prefix: str, value: object, out: dict[str, object]) -> None:
    if isinstance(value, (str, int, float, bool)) or value is None:
        out[prefix] = value
    elif isinstance(value, dict):
        for key, nested in value.items():
            safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(key)).strip("_")
            if safe:
                _flatten_metric(f"{prefix}/{safe}", nested, out)


def _scalar_task_aggregate_metrics(prefix: str, report: dict, out: dict[str, object]) -> None:
    scalar_tasks = report.get("scalar_tasks") or {}
    if not isinstance(scalar_tasks, dict):
        return
    scores: list[float] = []
    review_chars: list[float] = []
    breakdowns: dict[str, list[float]] = {}
    for row in scalar_tasks.values():
        if not isinstance(row, dict):
            continue
        score = row.get("scalar_score_10")
        if isinstance(score, (int, float)):
            scores.append(float(score))
        chars = row.get("review_chars")
        if isinstance(chars, (int, float)):
            review_chars.append(float(chars))
        breakdown = row.get("breakdown")
        if isinstance(breakdown, dict):
            for key, value in breakdown.items():
                if isinstance(value, (int, float)):
                    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(key)).strip("_")
                    if safe:
                        breakdowns.setdefault(safe, []).append(float(value))
    if scores:
        out[f"{prefix}/scalar_task_mean/scalar_score_10"] = sum(scores) / len(scores)
    if review_chars:
        out[f"{prefix}/scalar_task_mean/review_chars"] = sum(review_chars) / len(review_chars)
    for key, values in breakdowns.items():
        if values:
            out[f"{prefix}/rubric_mean/{key}"] = sum(values) / len(values)


def _generation_metrics(output_dir: Path, genid: int | str, metadata: dict, domains: list[str]) -> dict[str, object]:
    metrics: dict[str, object] = {
        "generation": int(genid) if isinstance(genid, int) or str(genid).isdigit() else 0,
        "genid": str(genid),
        "parent_genid": str(metadata.get("parent_genid")),
        "run_eval": bool(metadata.get("run_eval")),
        "run_full_eval": bool(metadata.get("run_full_eval")),
        "valid_parent": bool(metadata.get("valid_parent")),
        "parent_agent_success": bool(metadata.get("parent_agent_success")),
        "num_curr_patch_files": len(metadata.get("curr_patch_files", [])),
    }
    elo_report = metadata.get("visible_elo_report")
    if isinstance(elo_report, dict):
        metrics["visible_elo/mean"] = elo_report.get("mean_elo")
        metrics["visible_elo/max"] = elo_report.get("max_elo")
        metrics["visible_elo/min"] = elo_report.get("min_elo")
        metrics["visible_elo/mean_sigma"] = elo_report.get("mean_sigma")
        metrics["visible_elo/mean_conservative_score"] = elo_report.get("mean_conservative_score")
        metrics["visible_elo/max_conservative_score"] = elo_report.get("max_conservative_score")
        metrics["visible_elo/n_papers"] = elo_report.get("n_papers")
        metrics["visible_elo/n_matches"] = elo_report.get("n_matches")
    gen_dir = output_dir / f"gen_{genid}"
    for domain in domains:
        for split in get_domain_splits(domain) or ["train"]:
            eval_dir = gen_dir / (f"{domain}_eval" if split == "train" else f"{domain}_eval_{split}")
            report = _load_report(eval_dir / "report.json")
            prefix = f"{domain}/{split}"
            for key in (
                "overall_score",
                "scalar_score_10",
                "artifact_completion_rate",
                "completed",
                "total",
                "average_word_count",
            ):
                if key in report:
                    metrics[f"{prefix}/{key}"] = report.get(key)
            _scalar_task_aggregate_metrics(prefix, report, metrics)
    return metrics


def _wandb_init_local(
    *,
    enabled: bool,
    project: str,
    mode: str,
    run_id: str,
    output_dir: Path,
    config: dict[str, object],
):
    if not enabled:
        return None
    try:
        import wandb  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"[wandb] disabled: import failed: {exc!r}", flush=True)
        return None
    try:
        return wandb.init(
            project=project,
            name=run_id,
            id=run_id,
            dir=str(output_dir),
            mode=mode,
            resume="allow",
            config=config,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[wandb] disabled: init failed: {exc!r}", flush=True)
        return None


def _wandb_log_local(wandb_run, output_dir: Path, genid: int | str, metadata: dict, domains: list[str]) -> None:
    if wandb_run is None:
        return
    metrics = _generation_metrics(output_dir, genid, metadata, domains)
    step = int(metrics.get("generation", 0) or 0)
    try:
        wandb_run.log(metrics, step=step)
    except Exception as exc:  # noqa: BLE001
        print(f"[wandb] log failed for gen_{genid}: {exc!r}", flush=True)


def backfill_wandb_run(
    output_dir: Path,
    *,
    domains: list[str],
    project: str = "subjective-papers",
    mode: str = "online",
    run_id: str | None = None,
) -> None:
    output_dir = output_dir.resolve()
    run_id = run_id or output_dir.name.removeprefix("generate_")
    wandb_run = _wandb_init_local(
        enabled=True,
        project=project,
        mode=mode,
        run_id=f"{run_id}_backfill",
        output_dir=output_dir,
        config={"domains": domains, "source_run": str(output_dir), "backfill": True},
    )
    try:
        for metadata_path in sorted(output_dir.glob("gen_[0-9]*/metadata.json"), key=lambda p: int(p.parent.name.split("_")[1])):
            genid = int(metadata_path.parent.name.split("_")[1])
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            _wandb_log_local(wandb_run, output_dir, genid, metadata, domains)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def eval_produced_agent_local(
    *,
    repo_dir: Path,
    gen_output_dir: Path,
    domain: str,
    eval_samples: int,
    eval_workers: int,
    eval_subset: str,
    eval_test: bool,
    env: dict[str, str],
    log_path: Path,
) -> None:
    splits = get_domain_splits(domain, eval_test=eval_test) or ["train"]
    for split in splits:
        eval_run_id = f"{domain}_eval" if split == "train" else f"{domain}_eval_{split}"
        subset = eval_subset.replace("_train", f"_{split}") if "_train" in eval_subset else split
        _run(
            [
                sys.executable,
                "-m",
                "domains.harness",
                "--agent_path",
                "./task_agent.py",
                "--output_dir",
                str(gen_output_dir),
                "--run_id",
                eval_run_id,
                "--domain",
                domain,
                "--num_samples",
                str(eval_samples),
                "--num_workers",
                str(eval_workers),
                "--subset",
                subset,
            ],
            cwd=repo_dir / "hyperagents",
            env=env,
            log_path=log_path,
        )
        _run(
            [
                sys.executable,
                "-m",
                "domains.report",
                "--domain",
                domain,
                "--dname",
                str(gen_output_dir / eval_run_id),
            ],
            cwd=repo_dir / "hyperagents",
            env=env,
            log_path=log_path,
        )


def _run_visible_elo_for_generation(gen_output_dir: Path, current_genid: int | str, *, rounds: int, active_pool_size: int, model: str | None) -> dict[str, object]:
    if rounds <= 0:
        return {}
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from elo_bank import calibrate_paper  # type: ignore
    finally:
        if sys.path and sys.path[0] == str(PROJECT_ROOT):
            sys.path.pop(0)

    eval_dir = gen_output_dir / "philosophy_writing_eval" / "agent_evals"
    results: dict[str, object] = {
        "n_papers": 0,
        "n_matches": 0,
        "papers": {},
    }
    elos: list[float] = []
    sigmas: list[float] = []
    conservative_scores: list[float] = []
    if not eval_dir.is_dir():
        return results
    for task_dir in sorted(eval_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        essay = task_dir / "essay.md"
        task_json = _read_json_if_exists(task_dir / "task.json") or {}
        if not essay.is_file() or not essay.read_text(encoding="utf-8", errors="ignore").strip():
            continue
        topic = str(task_json.get("topic") or task_json.get("prompt") or task_dir.name)
        calibrated = calibrate_paper(
            essay,
            topic=topic,
            rounds=rounds,
            model=model,
            metadata={
                "source": "generate_loop_local",
                "generation_id": str(current_genid),
                "task_id": task_dir.name,
                "split": "train",
                "run_dir": str(gen_output_dir.parent),
            },
            active_pool_size=active_pool_size,
        )
        elo = float(calibrated.get("elo", 1500.0))
        sigma = float(calibrated.get("sigma", 350.0))
        cons = float(calibrated.get("conservative_score", elo - 2 * sigma))
        elos.append(elo)
        sigmas.append(sigma)
        conservative_scores.append(cons)
        matches = calibrated.get("matches") or []
        results["papers"][task_dir.name] = {
            "paper_id": calibrated.get("paper_id"),
            "elo": elo,
            "sigma": sigma,
            "conservative_score": cons,
            "active": calibrated.get("active"),
            "n_matches": len(matches),
        }
        results["n_papers"] = int(results["n_papers"]) + 1
        results["n_matches"] = int(results["n_matches"]) + len(matches)
    if elos:
        results["mean_elo"] = sum(elos) / len(elos)
        results["max_elo"] = max(elos)
        results["min_elo"] = min(elos)
    if sigmas:
        results["mean_sigma"] = sum(sigmas) / len(sigmas)
    if conservative_scores:
        results["mean_conservative_score"] = sum(conservative_scores) / len(conservative_scores)
        results["max_conservative_score"] = max(conservative_scores)
    out = gen_output_dir / "visible_elo_report.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _check_compilable(repo_dir: Path, env: dict[str, str], log_path: Path) -> None:
    checks = [
        "from meta_agent import MetaAgent",
        "from task_agent import TaskAgent",
    ]
    for code in checks:
        _run([sys.executable, "-c", code], cwd=repo_dir / "hyperagents", env=env, log_path=log_path)


def generate_local(
    *,
    domains: list[str],
    output_dir: Path,
    run_id: str,
    current_genid: int | str,
    parent_genid: int | str | None,
    root_dir: Path,
    root_commit: str,
    eval_samples: list[int],
    eval_workers: int,
    eval_subsets: list[str],
    meta_patch_files: list[str] | None = None,
    run_meta_agent: bool = True,
    optimize_option: str = "only_agent",
    eval_test: bool = False,
    skip_staged_eval: bool = False,
    max_generation: int | None = None,
    meta_model: str | None = None,
    rotate_topics: bool = False,
    visible_elo: bool = False,
    visible_elo_rounds: int = 5,
    visible_elo_active_pool_size: int = 24,
    visible_elo_model: str | None = None,
) -> dict:
    gen_output_dir = output_dir / f"gen_{current_genid}"
    gen_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = gen_output_dir / "generate.log"
    repo_dir = gen_output_dir / "repo"
    metadata = {
        "gen_output_dir": str(gen_output_dir),
        "current_genid": current_genid,
        "parent_genid": parent_genid,
        "prev_patch_files": [],
        "curr_patch_files": [],
        "parent_agent_success": not run_meta_agent,
        "optimize_option": optimize_option,
        "can_select_next_parent": True,
        "run_eval": not run_meta_agent,
        "run_full_eval": False,
    }

    try:
        _copy_repo_snapshot(root_dir, repo_dir)
        _ensure_philosophy_support_files(repo_dir)
        env = _env_for_snapshot(repo_dir)
        commit_hash = _init_repo(repo_dir)

        if parent_genid is not None:
            patch_files = get_patch_files(str(output_dir), parent_genid)
            metadata["prev_patch_files"].extend(patch_files)
            commit_hash = apply_diffs_local(repo_dir, patch_files, log_path=log_path)
        if current_genid in {"initial", 0} or current_genid == "0":
            metadata["prev_patch_files"].extend(meta_patch_files or [])
            commit_hash = apply_diffs_local(repo_dir, meta_patch_files, log_path=log_path)

        if run_meta_agent:
            prev_eval_path = _copy_visible_context(output_dir, gen_output_dir / "prev_eval_context", current_genid)
            agent_out = gen_output_dir / "agent_output"
            agent_out.mkdir(parents=True, exist_ok=True)
            chat_history = agent_out / "meta_agent_chat_history.md"
            cmd = [
                sys.executable,
                str(repo_dir / "hyperagents" / "run_meta_agent.py"),
                "--chat_history_file",
                str(chat_history),
                "--repo_path",
                str(repo_dir),
                "--evals_folder",
                str(prev_eval_path),
                "--git_dir",
                str(repo_dir),
                "--base_commit",
                commit_hash,
                "--outdir",
                str(agent_out),
                "--iterations_left",
                str((max_generation - int(current_genid)) if isinstance(current_genid, int) and max_generation is not None else 0),
                "--reset_paths",
                "",
            ]
            if meta_model:
                cmd.extend(["--model", meta_model])
            proc = _run(cmd, cwd=repo_dir, env=env, log_path=log_path, check=False)
            metadata["parent_agent_success"] = proc.returncode == 0
            if proc.returncode != 0:
                raise RuntimeError(f"Meta-agent failed with exit code {proc.returncode}")

            local_patch_file = agent_out / "model_patch.diff"
            metadata["curr_patch_files"].append(str(local_patch_file))
            rationale = agent_out / "meta_rationale.md"
            rationale_json = agent_out / "meta_rationale.json"
            if rationale.exists():
                metadata["meta_rationale_path"] = str(rationale)
            if rationale_json.exists():
                metadata["meta_rationale_json_path"] = str(rationale_json)
                metadata["patch_metadata"] = json.loads(rationale_json.read_text(encoding="utf-8"))
            metadata["run_eval"] = local_patch_file.is_file() and bool(local_patch_file.read_text(encoding="utf-8").strip())
            _check_compilable(repo_dir, env, log_path)

        if metadata["run_eval"] and "agent" in optimize_option:
            if rotate_topics and "philosophy_writing" in domains:
                _write_rotating_philosophy_tasks(repo_dir, gen_output_dir, current_genid, eval_samples)
            if not skip_staged_eval:
                staged = [get_domain_stagedeval_samples(domain) for domain in domains]
                with ThreadPoolExecutor() as executor:
                    futures = [
                        executor.submit(
                            eval_produced_agent_local,
                            repo_dir=repo_dir,
                            gen_output_dir=gen_output_dir,
                            domain=domain,
                            eval_samples=n,
                            eval_workers=eval_workers,
                            eval_subset=subset,
                            eval_test=False,
                            env=env,
                            log_path=log_path,
                        )
                        for domain, subset, n in zip(domains, eval_subsets, staged)
                    ]
                    for future in futures:
                        future.result()
                run_next_eval = all(get_score(domain, str(output_dir), current_genid) is not None for domain in domains)
            else:
                run_next_eval = True

            if run_next_eval:
                with ThreadPoolExecutor() as executor:
                    futures = [
                        executor.submit(
                            eval_produced_agent_local,
                            repo_dir=repo_dir,
                            gen_output_dir=gen_output_dir,
                            domain=domain,
                            eval_samples=n,
                            eval_workers=eval_workers,
                            eval_subset=subset,
                            eval_test=eval_test,
                            env=env,
                            log_path=log_path,
                        )
                        for domain, subset, n in zip(domains, eval_subsets, eval_samples)
                    ]
                    for future in futures:
                        future.result()
                metadata["run_full_eval"] = True
                if visible_elo and "philosophy_writing" in domains:
                    try:
                        metadata["visible_elo_report"] = _run_visible_elo_for_generation(
                            gen_output_dir,
                            current_genid,
                            rounds=visible_elo_rounds,
                            active_pool_size=visible_elo_active_pool_size,
                            model=visible_elo_model,
                        )
                    except Exception as exc:  # noqa: BLE001
                        metadata["visible_elo_error"] = repr(exc)
    except Exception as exc:  # noqa: BLE001
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\nError in generate_local: {exc!r}\n")
        metadata["run_eval"] = False
    finally:
        eval_successful = all(get_score(domain, str(output_dir), current_genid) is not None for domain in domains)
        metadata["valid_parent"] = bool(metadata["run_eval"] and eval_successful)
        with (gen_output_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
        save_archive_node_record_local(output_dir, current_genid, domains)
    return metadata


def setup_initial_gen_local(output_dir: Path, *, copy_root_dir: Path | None = None) -> tuple[Path, str]:
    root_dir = output_dir / "gen_initial" / "repo"
    _copy_repo_snapshot(copy_root_dir or PROJECT_ROOT, root_dir)
    root_commit = _init_repo(root_dir)
    return root_dir, root_commit


def generate_loop_local(
    *,
    domains: list[str],
    run_id: str | None = None,
    max_generation: int = 3,
    eval_samples: list[int] | None = None,
    eval_workers: int = 5,
    eval_subsets: list[str] | None = None,
    parent_selection: str = "score_child_prop",
    resume_from: str | None = None,
    output_dir_parent: str | None = None,
    meta_patch_files: list[str] | None = None,
    optimize_option: str = "only_agent",
    eval_test: bool = False,
    skip_staged_eval: bool = False,
    copy_root_dir: str | None = None,
    meta_model: str | None = None,
    rotate_topics: bool = False,
    wandb_enabled: bool = False,
    wandb_project: str = "subjective-papers",
    wandb_mode: str = "online",
    visible_elo: bool = False,
    visible_elo_rounds: int = 5,
    visible_elo_active_pool_size: int = 24,
    visible_elo_model: str | None = None,
) -> str:
    if resume_from:
        output_dir = Path(resume_from).resolve()
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Cannot resume missing output dir: {output_dir}")
        run_id = run_id or output_dir.name.removeprefix("generate_")
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") if run_id is None else run_id
        output_parent = Path(output_dir_parent or PROJECT_ROOT / "outputs").resolve()
        output_dir = output_parent / f"generate_{run_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
    eval_samples = eval_samples or [-1] * len(domains)
    eval_subsets = eval_subsets or [get_domain_eval_subset(domain) for domain in domains]
    wandb_run = _wandb_init_local(
        enabled=wandb_enabled,
        project=wandb_project,
        mode=wandb_mode,
        run_id=run_id,
        output_dir=output_dir,
        config={
            "domains": domains,
            "max_generation": max_generation,
            "eval_samples": eval_samples,
            "eval_workers": eval_workers,
            "eval_subsets": eval_subsets,
            "parent_selection": parent_selection,
            "meta_model": meta_model,
            "rotate_topics": rotate_topics,
            "visible_elo": visible_elo,
            "visible_elo_rounds": visible_elo_rounds,
            "visible_elo_active_pool_size": visible_elo_active_pool_size,
            "visible_elo_model": visible_elo_model,
            "local_backend": True,
        },
    )

    if resume_from:
        root_dir = output_dir / "gen_initial" / "repo"
        root_commit = get_git_commit_hash(str(root_dir)) or "HEAD"
        archive = load_archive_data(str(output_dir / "archive.jsonl"), last_only=True)["archive"]
    else:
        root_dir, root_commit = setup_initial_gen_local(output_dir, copy_root_dir=Path(copy_root_dir) if copy_root_dir else None)
        archive = update_and_save_archive(str(output_dir), [], new_node="initial")
        gen_initial = output_dir / "gen_initial"
        initial_metadata = {
            "gen_output_dir": str(gen_initial),
            "current_genid": "initial",
            "parent_genid": None,
            "prev_patch_files": meta_patch_files or [],
            "curr_patch_files": [],
            "run_eval": True,
            "run_full_eval": False,
            "valid_parent": True,
        }
        (gen_initial / "metadata.json").write_text(json.dumps(initial_metadata, indent=4), encoding="utf-8")
        save_archive_node_record_local(output_dir, "initial", domains)

    with (output_dir / "generate_loop.log").open("a", encoding="utf-8") as f:
        f.write(
            "Args: "
            + json.dumps(
                {
                    "domains": domains,
                    "run_id": run_id,
                    "resume_from": resume_from,
                    "max_generation": max_generation,
                    "eval_samples": eval_samples,
                    "eval_workers": eval_workers,
                    "eval_subsets": eval_subsets,
                    "parent_selection": parent_selection,
                    "local_backend": True,
                },
                default=str,
            )
            + "\n"
        )

    try:
        parent_genid = select_parent(archive, str(output_dir), domains, method=parent_selection)
        for current_genid in range(len(archive), max_generation + 1):
            metadata = generate_local(
                domains=domains,
                output_dir=output_dir,
                run_id=run_id,
                current_genid=current_genid,
                parent_genid=parent_genid,
                root_dir=root_dir,
                root_commit=root_commit,
                eval_samples=eval_samples,
                eval_workers=eval_workers,
                eval_subsets=eval_subsets,
                meta_patch_files=meta_patch_files,
                run_meta_agent=True,
                optimize_option=optimize_option,
                eval_test=eval_test,
                skip_staged_eval=skip_staged_eval,
                max_generation=max_generation,
                meta_model=meta_model,
                rotate_topics=rotate_topics,
                visible_elo=visible_elo,
                visible_elo_rounds=visible_elo_rounds,
                visible_elo_active_pool_size=visible_elo_active_pool_size,
                visible_elo_model=visible_elo_model,
            )
            archive = update_and_save_archive(str(output_dir), archive, new_node=current_genid)
            if not metadata.get("parent_agent_success"):
                update_node_metadata(str(output_dir), parent_genid, {"valid_parent": False})
            _wandb_log_local(wandb_run, output_dir, current_genid, metadata, domains)
            parent_genid = select_parent(archive, str(output_dir), domains, method=parent_selection)
            print(f"generate_loop_local: generation {current_genid} completed, parent {parent_genid}", flush=True)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    return str(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HyperAgents locally without Docker.")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--domains", nargs="+", required=True, choices=["philosophy_writing"])
    parser.add_argument("--max_generation", type=int, default=3)
    parser.add_argument("--eval_samples", type=int, nargs="+", default=None)
    parser.add_argument("--eval_workers", type=int, default=5)
    parser.add_argument("--parent_selection", default="score_child_prop", choices=["random", "latest", "best", "score_prop", "score_child_prop"])
    parser.add_argument("--resume_from", default=None)
    parser.add_argument("--output_dir_parent", default=None)
    parser.add_argument("--meta_patch_files", nargs="+", default=[])
    parser.add_argument("--copy_root_dir", default=None)
    parser.add_argument("--meta_model", default=None)
    parser.add_argument("--rotate_topics", action="store_true", help="Rotate philosophy train/val/test topics each generation")
    parser.add_argument("--visible_elo", action="store_true", help="Run visible/train Elo calibration after full eval")
    parser.add_argument("--visible_elo_rounds", type=int, default=5, help="Pairwise matches per visible paper")
    parser.add_argument("--visible_elo_active_pool_size", type=int, default=24, help="Max active visible Elo pool size")
    parser.add_argument("--visible_elo_model", default=None, help="Optional model override for visible Elo judging")
    parser.add_argument("--wandb", action="store_true", help="Log generation metrics to Weights & Biases")
    parser.add_argument("--wandb_project", default="subjective-papers")
    parser.add_argument("--wandb_mode", default=os.getenv("WANDB_MODE", "online"))
    parser.add_argument("--backfill_wandb_from", default=None, help="Existing generate_* output dir to sync to W&B and exit")
    parser.add_argument("--eval_test", action="store_true")
    parser.add_argument("--skip_staged_eval", action="store_true")
    args = parser.parse_args()

    eval_samples = args.eval_samples
    if eval_samples is None:
        eval_samples = [-1] * len(args.domains)
    elif len(eval_samples) != len(args.domains):
        parser.error("--eval_samples must provide one value per domain")

    if args.backfill_wandb_from:
        backfill_wandb_run(
            Path(args.backfill_wandb_from),
            domains=args.domains,
            project=args.wandb_project,
            mode=args.wandb_mode,
        )
        return

    output_dir = generate_loop_local(
        domains=args.domains,
        run_id=args.run_id,
        max_generation=args.max_generation,
        eval_samples=eval_samples,
        eval_workers=args.eval_workers,
        parent_selection=args.parent_selection,
        resume_from=args.resume_from,
        output_dir_parent=args.output_dir_parent,
        meta_patch_files=args.meta_patch_files,
        copy_root_dir=args.copy_root_dir,
        meta_model=args.meta_model,
        rotate_topics=args.rotate_topics,
        visible_elo=args.visible_elo,
        visible_elo_rounds=args.visible_elo_rounds,
        visible_elo_active_pool_size=args.visible_elo_active_pool_size,
        visible_elo_model=args.visible_elo_model,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
        eval_test=args.eval_test,
        skip_staged_eval=args.skip_staged_eval,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
