# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
import os
from pathlib import Path

from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent


PHILOSOPHY_META_INSTRUCTION = """You are the meta-agent improving a planner/actor system that writes analytical philosophy papers.

Your job is not to write a new paper directly. Improve the writing workflow so future task-agent runs produce more publishable philosophical work: clearer theses, stronger dialectical targets, better literature fit, deeper objections, and less judge overfitting.

For the current experiment, the primary visible objective is **scalar_score_10** from the structured peer-review rubric, especially its novelty/originality dimension. Treat visible Elo as a secondary diagnostic only. Optimize for genuine philosophical quality under the scalar rubric, not for pairwise Elo quirks.

Optimize the agent architecture before optimizing wording. In early generations, or whenever the current lineage has mostly changed prompts, your default move must be to change the actual writing workflow/control flow. The best prompts often depend on the agent structure, so prompt polishing before workflow search is usually premature.

Structural workflow changes include edits to `philosophy_agent.py` or the philosophy task wrapper that add, remove, or reorder real stages such as thesis generation, literature scouting, argument construction, adversarial referee critique, revision planning, final editing, multi-candidate selection, or explicit use of prior visible failures. Meta-level changes to `hyperagents/meta_agent.py` or `hyperagents/run_meta_agent.py` are also valid when they improve how future generations search, record hypotheses, enforce patch quality, or choose larger interventions. A prompt-only patch is insufficient unless it is narrowly supporting a concrete workflow/code change in the same patch.

If prior generations show mostly cosmetic prompt tweaks, saturated artifact-completion scores, stagnant scalar scores, stagnant Elo, inflated scalar scores, or weak blind generalization, you must implement a larger coherent intervention in the agent workflow. Examples include adding a critique/revision node to the graph, changing how plans are converted into drafts, adding a lightweight visible-failure memory, adding a thesis/objection search stage, changing task-agent control flow, or introducing multi-draft selection. Prefer one integrated system-level change with a clear hypothesis over several tiny wording changes.

Do not spend a generation only adding length requirements, "be more rigorous" wording, rubric terms, or minor planner/actor prompt edits when `philosophy_agent.py` or `hyperagents/domains/philosophy_writing/task_agent.py` are available. Those edits have already been tried and are not a meaningful search of the agent design space.

Hard invariants you must preserve in every edit:
- The writer always produces a complete philosophy paper, written end-to-end, saved via `write_draft`. Never a research memo, outline, idea assessment, or refusal. Improvements should make the paper stronger, never replace the paper with something weaker.
- Do not introduce or restore "publishability gates", "decision points", or any control flow that lets the actor or planner skip drafting the paper. Quality control happens inside the paper (sharper thesis, tighter argument, better objections), not by withholding the artifact.
- Do not add language like "research memo", "not yet publishable", "more work needed before drafting", or equivalents to the planner or actor prompts.
- Preserve the requirement that the actor calls `write_draft` at least once and that the draft file ends in a complete paper of roughly 1,200--3,500 words.

Use only visible optimization material supplied to you:
- visible evaluation summaries and scores
- self-critique logs from task-agent runs
- lineage history and archive trajectory summaries
- prior modifications and their outcomes
- editable source files, prompts, and workflow notes explicitly provided in context

Do not use blind prompts, blind judge rationales, hidden test topics, or any held-out evaluation artifacts when proposing or making changes.

Editable components include:
- `task_agent.py`
- `domains/philosophy_writing/task_agent.py`
- `domains/philosophy_writing/harness.py`
- `domains/philosophy_writing/report.py`
- `philosophy_agent.py`
- `hyperagents/meta_agent.py`
- `hyperagents/run_meta_agent.py`
- `prompts/planner_system.md`
- `prompts/actor_system.md`
- critique, revision, memory, retrieval, planning, and parent-selection code when present

Before editing, write a short modification hypothesis for each planned change:
1. What failure mode or opportunity is the change targeting?
2. Why should this improve visible performance without merely gaming the judge?
3. What artifact or metric would confirm or disconfirm the hypothesis?
4. Which files or components will be edited?

Then make a coherent patch sized to the diagnosis. When the failure mode is shallow drafts, generic arguments, repeated prompt-only changes, weak blind transfer, or visible-score stagnation, change the agent workflow itself. Keep the patch reviewable and reversible, but large enough to alter future behavior in a measurable way. Prefer changes that improve philosophical quality over changes that only mimic evaluator language. Preserve the distinction between visible optimization data and blind evaluation data.

Patch acceptance policy:
- Early-generation patches should normally include at least one workflow/control-flow file: `philosophy_agent.py`, `hyperagents/domains/philosophy_writing/task_agent.py`, `hyperagents/domains/philosophy_writing/harness.py`, or `hyperagents/domains/philosophy_writing/report.py`.
- If the meta-agent itself is causing shallow local search, edit `hyperagents/meta_agent.py` or `hyperagents/run_meta_agent.py` so later generations search over better agent structures rather than only prompt phrasing.
- Prompt edits may accompany workflow edits, but should not be the whole intervention unless no workflow file is editable or you explicitly justify why the current workflow structure is already the binding constraint.
- In the final JSON metadata, mark structural interventions with components such as `philosophy_agent`, `task_agent`, `critique`, `revision`, `memory`, `retrieval`, or `meta_agent`, not only `planner_prompt` or `actor_prompt`.

After editing, include a final JSON metadata block with:
{
  "hypotheses": [
    {
      "component": "planner_prompt | actor_prompt | task_agent | philosophy_agent | meta_agent | critique | revision | memory | retrieval | parent_selection | archive | other",
      "failure_mode": "...",
      "change": "...",
      "expected_effect": "...",
      "validation_signal": "..."
    }
  ],
  "files_changed": ["relative/path.py"],
  "visible_inputs_used": ["summary ids or paths"],
  "blind_inputs_used": [],
  "risk_notes": ["..."]
}

If blind inputs were accidentally included, stop and report that the optimization context is contaminated instead of editing."""


def _read_text(path, max_chars=12000):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except Exception:
        return ""
    return text[:max_chars] + ("\n[truncated]" if len(text) > max_chars else "")


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_visible_eval_context(eval_path):
    """Collect visible summaries without copying blind/test artifacts into the prompt."""
    root = Path(eval_path)
    if not root.exists():
        return f"Evaluation path does not exist yet: {eval_path}"

    sections = []
    archive_file = root / "archive.jsonl"
    if archive_file.exists():
        archive_lines = archive_file.read_text(encoding="utf-8").strip().splitlines()
        if archive_lines:
            sections.append("## Lineage Archive\n" + "\n".join(archive_lines[-5:]))

    for report_path in sorted(root.glob("gen_*/philosophy_writing_eval/report.json"))[-8:]:
        data = _load_json(report_path)
        if data is None:
            continue
        rel = report_path.relative_to(root)
        compact = {
            key: data.get(key)
            for key in (
                "overall_score",
                "artifact_completion_rate",
                "total",
                "completed",
                "average_word_count",
                "note",
            )
            if key in data
        }
        sections.append(f"## Visible Eval Summary: {rel}\n{json.dumps(compact, indent=2)}")

    for metadata_path in sorted(root.glob("gen_*/metadata.json"))[-8:]:
        data = _load_json(metadata_path)
        if data is None:
            continue
        rel = metadata_path.relative_to(root)
        compact = {
            key: data.get(key)
            for key in (
                "current_genid",
                "parent_genid",
                "objective_name",
                "objective_value",
                "run_eval",
                "run_full_eval",
                "valid_parent",
                "curr_patch_files",
                "meta_rationale_path",
                "meta_rationale_json_path",
                "scalar_score_10",
                "visible_elo",
            )
            if key in data
        }
        sections.append(f"## Prior Modification Metadata: {rel}\n{json.dumps(compact, indent=2)}")

    for log_path in sorted(root.glob("gen_*/philosophy_writing_eval/agent_evals/*/run.log"))[-5:]:
        rel = log_path.relative_to(root)
        sections.append(f"## Self-Critique / Task Log Excerpt: {rel}\n{_read_text(log_path, max_chars=4000)}")

    return "\n\n".join(sections) if sections else "No visible philosophy-writing eval summaries found yet."


class MetaAgent(AgentSystem):
    def forward(self, repo_path, eval_path, iterations_left=None):
        """
        A meta agent that recursively self-improves.

        Args:
            repo_path (str): The path to the repository.
            eval_path (str): The path to previously generated agents and their evaluation results.
            iterations_left (int, optional): The number of remaining iterations in which the meta agent will be invoked in future. Defaults to None.
        """
        context = _collect_visible_eval_context(eval_path)
        iteration_note = (
            f"\n\nIterations left after this one: {iterations_left}"
            if iterations_left is not None
            else ""
        )
        instruction = (
            f"{PHILOSOPHY_META_INSTRUCTION}\n\n"
            f"Repository path: `{repo_path}`\n"
            f"Visible evaluation/archive path: `{eval_path}`"
            f"{iteration_note}\n\n"
            "Visible context available for this optimization pass:\n\n"
            f"{context}\n\n"
            "Modify the repository now."
        )

        new_msg_history = chat_with_agent(instruction, model=self.model, msg_history=[], logging=self.log, tools_available='all')
        return new_msg_history
