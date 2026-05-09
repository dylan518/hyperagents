import json
from pathlib import Path


QUESTION_ID = "task_id"
GROUND_TRUTH_KEY = "reference_score"
MODEL = "gemini/gemini-2.5-flash"

DOMAIN_DIR = Path(__file__).resolve().parent
TASKS_PATH = DOMAIN_DIR / "tasks.jsonl"


def load_tasks(split=None):
    tasks = []
    with TASKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            task = json.loads(line)
            if split is None or task["split"] == split:
                tasks.append(task)
    return tasks


def format_input_dict(row):
    metadata = row.get("metadata", {})
    if isinstance(metadata, str):
        metadata = json.loads(metadata) if metadata.strip() else {}
    return {
        "domain": "philosophy_writing",
        "task_id": row["task_id"],
        "prompt": row["prompt"],
        "source_packet": row["source_packet"],
        "topic": row["topic"],
        "split": row["split"],
        "metadata": metadata,
    }
