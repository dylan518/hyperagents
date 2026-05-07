import argparse
import json
import os
import re

from agent.llm import CLAUDE_MODEL
from meta_agent import MetaAgent
from utils.git_utils import diff_versus_commit, reset_paths_to_commit


def _extract_final_json_block(text):
    """Pull the last ```json {...} ``` block out of the meta-agent transcript.

    Robust against three failure modes seen in the wild:
    - escaped newlines (text came from `repr(msg)` instead of msg["text"]),
    - extra whitespace between the fence and the brace,
    - the final block being inside a quoted Python repr (`'```json\\n{...}```'`).
    """
    if not text:
        return None
    candidates = []
    candidates.append(text)
    # Unescape \n / \t / \" if the transcript was written via repr().
    try:
        candidates.append(text.encode("utf-8").decode("unicode_escape"))
    except Exception:
        pass
    patterns = [
        r"```json\s*(\{.*?\})\s*```",
        r"```\s*json\s*(\{.*?\})\s*```",
        r"```json[^\{]*?(\{[\s\S]*?\})[\s]*?```",
    ]
    for variant in candidates:
        for pat in patterns:
            for raw in reversed(re.findall(pat, variant, flags=re.DOTALL)):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and any(
                    key in parsed for key in ("hypotheses", "files_changed", "visible_inputs_used")
                ):
                    return parsed
    return None


def _readable_rationale(msg_history):
    """Render the message history as readable Markdown rather than dict reprs."""
    lines = []
    for i, msg in enumerate(msg_history or []):
        if isinstance(msg, dict):
            role = msg.get("role", "?")
            text = msg.get("text") or msg.get("content") or ""
        else:
            role, text = "?", str(msg)
        lines.append(f"## Message {i} — {role}\n\n{text}\n")
    return "\n".join(lines)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=CLAUDE_MODEL,
        help="Model to use for the agent",
    )
    parser.add_argument(
        "--chat_history_file",
        type=str,
        default="./outputs/chat_history.md",
        help="Path to chat history file",
    )
    parser.add_argument(
        "--repo_path", type=str, default="./", help="Path to the agent file"
    )
    parser.add_argument(
        "--evals_folder",
        type=str,
        default="./outputs/",
        help="Path to the folder containing the evaluation files",
    )
    parser.add_argument(
        "--iterations_left",
        type=int,
        default=None,
        help="The number of remaining iterations in which the meta agent will be invoked in future.",
    )
    parser.add_argument(
        "--git_dir", required=True, help="Path to git repository directory"
    )
    parser.add_argument(
        "--base_commit", required=True, help="Base commit hash to compare against"
    )
    parser.add_argument(
        "--outdir", required=False, default="./outputs/", help="Output directory"
    )
    parser.add_argument(
        "--reset_paths",
        type=str,
        nargs="+",
        default=["domains/"],
        help=(
            "Paths to reset to the base commit after the meta-agent finishes "
            "(prevents accidental edits to non-editable code). Pass an empty "
            "value (e.g. --reset_paths '') to skip the reset entirely; useful "
            "for domains like philosophy_writing where the editable surface "
            "lives under domains/."
        ),
    )
    args = parser.parse_args()

    # Run meta agent
    meta_agent = MetaAgent(
        model=args.model,
        chat_history_file=args.chat_history_file,
    )
    msg_history = meta_agent.forward(
        repo_path=args.repo_path,
        eval_path=args.evals_folder,
        iterations_left=args.iterations_left,
    )

    # Reset unwanted diffs unless caller explicitly opted out (--reset_paths "" or none).
    reset_paths = [p for p in (args.reset_paths or []) if p]
    if reset_paths:
        reset_paths_to_commit(
            git_dname=args.git_dir, commit=args.base_commit, paths=reset_paths
        )

    # Save git diff
    model_patch = diff_versus_commit(args.git_dir, args.base_commit)
    model_patch_outfile = (
        os.path.join(args.outdir, "model_patch.diff")
        if args.outdir
        else "model_patch.diff"
    )
    with open(model_patch_outfile, "w") as f:
        f.write(model_patch)

    rationale_text = _readable_rationale(msg_history)
    rationale_outfile = os.path.join(args.outdir, "meta_rationale.md")
    with open(rationale_outfile, "w", encoding="utf-8") as f:
        f.write(rationale_text)

    # Search both the readable form and the raw transcript so escaped \n in
    # repr-style messages still matches.
    raw_blob = "\n\n".join(str(m) for m in (msg_history or []))
    rationale_json = (
        _extract_final_json_block(rationale_text)
        or _extract_final_json_block(raw_blob)
        or {
            "hypotheses": [],
            "files_changed": [],
            "visible_inputs_used": [],
            "blind_inputs_used": [],
            "risk_notes": ["No parseable final JSON metadata block found in meta-agent transcript."],
        }
    )
    rationale_json_outfile = os.path.join(args.outdir, "meta_rationale.json")
    with open(rationale_json_outfile, "w", encoding="utf-8") as f:
        json.dump(rationale_json, f, indent=2)


if __name__ == "__main__":
    main()
