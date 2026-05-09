import json
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from domains.harness import load_task_agent
from domains.philosophy_writing.utils import MODEL, QUESTION_ID, format_input_dict, load_tasks


def _dataset_for_subset(subset):
    split = (subset or "train").lstrip("_")
    if split in {"visible", "train_visible"}:
        split = "train"
    if split in {"blind_val", "validation", "validation_blind"}:
        split = "val"
    if split in {"blind_test", "test_blind"}:
        split = "test"
    return pd.DataFrame(load_tasks(split=split))


def _write_artifact_files(evals_folder, task_id, result):
    task_dir = os.path.join(evals_folder, str(task_id))
    os.makedirs(task_dir, exist_ok=True)

    if not isinstance(result, dict):
        result = {"essay": str(result), "raw_result": result}
    else:
        result = dict(result)
    result["artifact_dir"] = task_dir

    for key in ("essay", "plan", "critique", "revision", "actor_summary", "log"):
        value = result.get(key)
        if value is not None:
            with open(os.path.join(task_dir, f"{key}.md"), "w", encoding="utf-8") as f:
                f.write(str(value))

    with open(os.path.join(task_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(result.get("metadata", {}), f, indent=2)

    with open(os.path.join(task_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def run_agent(TaskAgent, model, row, evals_folder):
    task_id = row[QUESTION_ID]
    chat_history_path = os.path.join(evals_folder, f"chat_history_{task_id}.md")
    task_dir = os.path.join(evals_folder, str(task_id))
    os.makedirs(task_dir, exist_ok=True)
    agent = TaskAgent(model=model, chat_history_file=chat_history_path)
    inputs = format_input_dict(row)
    inputs["artifact_dir"] = task_dir
    result, _ = agent.forward(inputs)
    _write_artifact_files(evals_folder, task_id, result)
    if isinstance(result, dict):
        return result.get("essay", "")
    return str(result)


def harness(
    agent_path="./task_agent.py",
    output_dir="./outputs",
    run_id=None,
    num_samples=-1,
    save_interval=1,
    num_workers=1,
    resume_from=None,
    subset="train",
):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") if run_id is None else run_id
    output_folder = os.path.abspath(resume_from) if resume_from else os.path.join(os.getcwd(), output_dir, run_id)
    evals_folder = os.path.join(output_folder, "agent_evals")
    os.makedirs(evals_folder, exist_ok=True)
    output_path = os.path.join(output_folder, "predictions.csv")

    dataset = _dataset_for_subset(subset)
    # num_samples == -1 means all rows; 0 means run zero tasks (useful for smoke tests).
    if num_samples >= 0:
        dataset = dataset.iloc[:num_samples].copy()

    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path, dtype=str)
        completed_ids = set(existing_df[~existing_df["prediction"].isna()][QUESTION_ID])
        dataset = dataset.merge(existing_df[[QUESTION_ID, "prediction"]], on=QUESTION_ID, how="left")
    else:
        completed_ids = set()
        dataset["prediction"] = None

    pending_items = [
        (idx, row)
        for idx, row in dataset.iterrows()
        if pd.isna(row["prediction"]) and row[QUESTION_ID] not in completed_ids
    ]
    TaskAgent = load_task_agent(agent_path) if pending_items else None

    predictions = dataset["prediction"].tolist()
    # The wrapped planner/actor uses module-level logging, so run tasks serially for clean per-task logs.
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = []
        for idx, row in pending_items:
            futures.append((idx, executor.submit(run_agent, TaskAgent, MODEL, row, evals_folder)))

        for idx, future in futures:
            predictions[idx] = future.result()
            if (idx + 1) % save_interval == 0:
                dataset["prediction"] = predictions
                dataset.to_csv(output_path, index=False)

    dataset["prediction"] = predictions
    dataset.to_csv(output_path, index=False)
    return output_folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the philosophy-writing harness.")
    parser.add_argument("--agent_path", default="./domains/philosophy_writing/task_agent.py")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--save_interval", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--resume_from", default=None)
    parser.add_argument(
        "--subset",
        default="train",
        help="Task split: train, val, test, visible, blind_val, or blind_test.",
    )
    args = parser.parse_args()

    print(
        harness(
            agent_path=args.agent_path,
            output_dir=args.output_dir,
            run_id=args.run_id,
            num_samples=args.num_samples,
            save_interval=args.save_interval,
            num_workers=args.num_workers,
            resume_from=args.resume_from,
            subset=args.subset,
        ),
        flush=True,
    )
