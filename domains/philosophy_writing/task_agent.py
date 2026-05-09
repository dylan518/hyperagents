import importlib.util
import json
import os
import shutil
from pathlib import Path

from agent.base_agent import AgentSystem
from agent.llm import GEMINI_FLASH_MODEL
from agent.llm_withtools import chat_with_agent


DOMAIN_ROOT = Path(__file__).resolve().parent
HYPERAGENTS_ROOT = DOMAIN_ROOT.parents[1]
PROJECT_ROOT = HYPERAGENTS_ROOT.parent
REPO_ROOT = HYPERAGENTS_ROOT
if (PROJECT_ROOT / "philosophy_agent.py").is_file():
    REPO_ROOT = PROJECT_ROOT
PROMPT_FILES = {
    "planner": REPO_ROOT / "prompts" / "planner_system.md",
    "actor": REPO_ROOT / "prompts" / "actor_system.md",
}


def _null_log(_message):
    return None


def _load_project_philosophy_agent():
    module_path = REPO_ROOT / "philosophy_agent.py"
    spec = importlib.util.spec_from_file_location("project_philosophy_agent", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_prompt(path, fallback):
    return path.read_text(encoding="utf-8").strip() if path.exists() else fallback


def _run_self_contained_planner_actor(inputs, draft_path):
    planner_system = _read_prompt(
        PROMPT_FILES["planner"],
        "Plan a novel analytical philosophy paper. Output a numbered plan only.",
    )
    actor_system = _read_prompt(
        PROMPT_FILES["actor"],
        "Write analytical philosophy in Markdown. If the idea is not publishable yet, write a research memo.",
    )
    topic = inputs.get("topic") or inputs.get("prompt", "")
    plan_instruction = f"{planner_system}\n\nTopic:\n{topic}\n\nOutput the numbered plan only."
    model = inputs.get("model") or GEMINI_FLASH_MODEL
    plan_history = chat_with_agent(plan_instruction, model=model, msg_history=[], logging=_null_log)
    plan = plan_history[-1]["text"] if plan_history else ""

    actor_instruction = (
        f"{actor_system}\n\n"
        f"Topic:\n{topic}\n\n"
        f"Plan:\n{plan}\n\n"
        "Write the final complete analytical philosophy paper in Markdown."
    )
    actor_history = chat_with_agent(actor_instruction, model=model, msg_history=[], logging=_null_log)
    essay = actor_history[-1]["text"] if actor_history else ""
    draft_path.write_text(essay, encoding="utf-8")
    return {
        "plan": plan,
        "actor_summary": "Self-contained planner/actor fallback completed.",
        "log": "\n\n".join(msg.get("text", "") for msg in plan_history + actor_history),
    }


class TaskAgent(AgentSystem):
    """HyperAgents wrapper around the planner/actor philosophy writer."""

    def forward(self, inputs):
        task_id = inputs["task_id"]
        artifact_dir = Path(inputs.get("artifact_dir") or Path("outputs") / "philosophy_writing" / task_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        draft_path = artifact_dir / "essay.md"
        log_path = artifact_dir / "run.log"
        source_packet_path = artifact_dir / "source_packet.md"
        task_path = artifact_dir / "task.json"
        prompts_dir = artifact_dir / "prompts"
        prompts_dir.mkdir(exist_ok=True)

        source_packet_path.write_text(inputs.get("source_packet", ""), encoding="utf-8")
        task_path.write_text(json.dumps(inputs, indent=2, default=str), encoding="utf-8")
        for name, path in PROMPT_FILES.items():
            if path.exists():
                shutil.copyfile(path, prompts_dir / path.name)

        metadata = dict(inputs.get("metadata") or {})
        length_note = metadata.get(
            "target_length",
            "Write a complete analytical philosophy paper of roughly 4-12 pages.",
        )
        topic = inputs.get("topic") or inputs.get("prompt", "")

        try:
            philosophy_agent = _load_project_philosophy_agent()
            philosophy_agent.configure_logging(log_path)
            # Env override lets smoke tests/CI cap the actor loop without editing tasks.jsonl.
            max_rounds = int(
                os.getenv("PHILOSOPHY_MAX_ACTOR_ROUNDS")
                or metadata.get("max_actor_rounds", 40)
            )
            result = philosophy_agent.run_agent(
                topic=topic,
                length_note=length_note,
                draft_path=draft_path,
                max_actor_rounds=max_rounds,
                mode="full",
                instruction="",
            )
        except FileNotFoundError:
            fallback_inputs = dict(inputs)
            fallback_inputs["model"] = self.model
            result = _run_self_contained_planner_actor(fallback_inputs, draft_path)
            log_path.write_text(result.get("log", ""), encoding="utf-8")

        essay = draft_path.read_text(encoding="utf-8") if draft_path.exists() else ""
        plan = result.get("plan", "") if isinstance(result, dict) else ""
        actor_summary = result.get("actor_summary", "") if isinstance(result, dict) else ""
        output = {
            "task_id": task_id,
            "essay": essay,
            "plan": plan,
            "critique": "",
            "revision": essay,
            "actor_summary": actor_summary,
            "log": log_path.read_text(encoding="utf-8") if log_path.exists() else "",
            "metadata": {
                "domain": "philosophy_writing",
                "split": inputs.get("split"),
                "topic": inputs.get("topic"),
                "prompt_files": {name: str(path) for name, path in PROMPT_FILES.items()},
                "editable_components": [
                    "domains/philosophy_writing/task_agent.py",
                    "prompts/planner_system.md",
                    "prompts/actor_system.md",
                    "philosophy_agent.py",
                ],
                "evaluation_tools": metadata.get("allowed_tools", ["read_draft", "search_replace", "write_draft", "search_openalex"]),
            },
        }
        return output, []
