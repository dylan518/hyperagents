"""Fixed baseline agents for philosophy-writing ablations.

These agents intentionally avoid the evolving planner/actor workflow. They give
Agent 4 stable comparison points for static-prompt and low-process baselines.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agent.base_agent import AgentSystem
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI


BASELINE_SYSTEMS: dict[str, str] = {
    "static_prompt": """You write analytical philosophy in Markdown.

Write the strongest paper or research memo you can for the supplied task. Aim
for a clear thesis, a live dialectical target, a novel argumentative move,
serious objections, and precise engagement with the provided source packet.

Do not use tools. Do not describe a workflow. Return only the finished artifact.""",
    "minimal": """Write a concise analytical philosophy essay or memo in Markdown for the supplied task.

Prioritize a defensible thesis, clear argument, and one important objection.
Return only the artifact.""",
    "survey": """Write a literature-grounded philosophy research memo in Markdown.

Map the main positions, identify the strongest pressure point for a future
paper, and explain what would be required before drafting a publishable article.
Return only the memo.""",
}


def _text_from_message(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(getattr(block, "text")))
        return "".join(parts)
    return str(content)


def _baseline_name(inputs: dict[str, Any]) -> str:
    metadata = inputs.get("metadata") or {}
    name = (
        inputs.get("baseline")
        or metadata.get("baseline")
        or os.getenv("PHILOSOPHY_BASELINE")
        or "static_prompt"
    )
    name = str(name)
    if name not in BASELINE_SYSTEMS:
        allowed = ", ".join(sorted(BASELINE_SYSTEMS))
        raise ValueError(f"Unknown philosophy baseline {name!r}; expected one of: {allowed}")
    return name


class TaskAgent(AgentSystem):
    """Static, non-evolving baseline philosophy writer."""

    def forward(self, inputs):
        baseline = _baseline_name(inputs)
        model = os.getenv("BASELINE_MODEL", os.getenv("GEMINI_MODEL", self.model))
        task_id = str(inputs.get("task_id", "unknown_task"))
        artifact_dir = Path(inputs.get("artifact_dir") or Path("outputs") / "philosophy_writing_baselines" / task_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        prompt = (
            f"Task ID: {task_id}\n"
            f"Split: {inputs.get('split', '')}\n"
            f"Topic: {inputs.get('topic', '')}\n\n"
            f"Prompt:\n{inputs.get('prompt', '')}\n\n"
            f"Source packet:\n{inputs.get('source_packet', '')}\n\n"
            f"Target length/scope:\n{(inputs.get('metadata') or {}).get('target_length', '4-12 pages or a research memo')}\n"
        )

        llm = ChatGoogleGenerativeAI(
            model=model,
            max_output_tokens=int(os.getenv("BASELINE_MAX_OUTPUT_TOKENS", "32768")),
            temperature=float(os.getenv("BASELINE_TEMPERATURE", "0.35")),
        )
        output = _text_from_message(llm.invoke([SystemMessage(content=BASELINE_SYSTEMS[baseline]), HumanMessage(content=prompt)])).strip()

        (artifact_dir / "essay.md").write_text(output + "\n", encoding="utf-8")
        metadata = {
            "domain": "philosophy_writing",
            "baseline": baseline,
            "model": model,
            "split": inputs.get("split"),
            "topic": inputs.get("topic"),
            "editable_components": [],
            "evaluation_tools": [],
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        return {
            "task_id": task_id,
            "essay": output,
            "plan": "",
            "critique": "",
            "revision": output,
            "actor_summary": f"Fixed {baseline} baseline completed.",
            "log": "",
            "metadata": metadata,
        }, []
