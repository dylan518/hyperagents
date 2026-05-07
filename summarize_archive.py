import argparse
import json
import os


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _latest_records(output_dir):
    records = _load_jsonl(os.path.join(output_dir, "archive_records.jsonl"))
    latest = {}
    for record in records:
        latest[str(record.get("genid"))] = record
    return list(latest.values())


def _best_score(record):
    scores = record.get("scores") or {}
    numeric = [float(v) for v in scores.values() if isinstance(v, (int, float))]
    return max(numeric) if numeric else None


def summarize_archive(output_dir):
    records = _latest_records(output_dir)
    rows = []
    child_counts = {str(r.get("genid")): 0 for r in records}
    for record in records:
        parent = record.get("parent_genid")
        if parent is not None and str(parent) in child_counts:
            child_counts[str(parent)] += 1

    for record in records:
        genid = record.get("genid")
        patch_meta = record.get("patch_metadata") or {}
        hypotheses = patch_meta.get("hypotheses") or []
        rows.append(
            {
                "genid": genid,
                "parent": record.get("parent_genid"),
                "best_score": _best_score(record),
                "valid_parent": record.get("valid_parent"),
                "children": child_counts.get(str(genid), 0),
                "patch_files": len(record.get("curr_patch_files") or []),
                "hypotheses": len(hypotheses),
                "changed_files": patch_meta.get("files_changed", []),
            }
        )
    return rows


def print_markdown(rows):
    print("| genid | parent | best_score | valid | children | patches | hypotheses | changed_files |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | --- |")
    for row in rows:
        score = "" if row["best_score"] is None else f"{row['best_score']:.4f}"
        changed = ", ".join(row["changed_files"]) if row["changed_files"] else ""
        print(
            f"| {row['genid']} | {row['parent']} | {score} | {row['valid_parent']} | "
            f"{row['children']} | {row['patch_files']} | {row['hypotheses']} | {changed} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Summarize HyperAgents archive trajectories.")
    parser.add_argument("output_dir", help="Path to a generate_* output directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = parser.parse_args()

    rows = summarize_archive(args.output_dir)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print_markdown(rows)


if __name__ == "__main__":
    main()
