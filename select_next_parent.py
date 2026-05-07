import math
import os
import random

import numpy as np

from utils.gl_utils import (
    get_node_metadata_key,
    is_starting_node,
    get_saved_score,
    get_parent_genid,
)
from utils.domain_utils import get_domain_splits


def _lineage_depth(output_dir, genid):
    depth = 0
    seen = set()
    parent = get_parent_genid(output_dir, genid)
    while parent is not None and parent not in seen:
        seen.add(parent)
        depth += 1
        parent = get_parent_genid(output_dir, parent)
    return depth


def select_next_parent(archive, output_dir, domains):
    """
    Selects the next parent to continue open-ended exploration.

    Args:
        archive (list): List of generations in the archive.
        output_dir (str): Output directory for the generation.
        domains (list): List of domains to consider.
    
    Returns:
        str: The selected parent.
    """
    # Get candidate scores (averaged across domains)
    candidates = {}
    for genid in archive:
        # Skip non-valid parents
        valid_parent = (
            get_node_metadata_key(output_dir, genid, "valid_parent")
            if not is_starting_node(genid)
            else True
        )
        if not valid_parent:
            continue
        # Get per-domain scores
        per_domain_scores = []
        for dom in domains:
            split = "val" if "val" in get_domain_splits(dom) else "train"
            score = get_saved_score(dom, output_dir, genid, split=split, type="max")
            per_domain_scores.append(score)
        if per_domain_scores and all(score is not None for score in per_domain_scores):
            candidates[genid] = sum(per_domain_scores) / len(per_domain_scores)

    if not candidates:
        raise ValueError("No evaluation results found in archive.")

    # Build child counts from metadata
    child_counts = {genid: 0 for genid in candidates}
    for genid in archive:
        parent = get_parent_genid(output_dir, genid)
        if parent in child_counts:
            child_counts[parent] += 1

    commits = list(candidates.keys())
    scores = [candidates[commit] for commit in commits]
    top_scores = sorted(scores, reverse=True)[: min(3, len(scores))]
    midpoint = sum(top_scores) / len(top_scores)

    score_weights = [1 / (1 + math.exp(-10 * (score - midpoint))) for score in scores]
    child_penalties = [math.exp(-((child_counts[commit] / 4) ** 2)) for commit in commits]
    depth_penalties = [1 / (1 + 0.08 * _lineage_depth(output_dir, commit)) for commit in commits]
    weights = [
        max(1e-6, score_weight * child_penalty * depth_penalty)
        for score_weight, child_penalty, depth_penalty in zip(
            score_weights,
            child_penalties,
            depth_penalties,
        )
    ]
    seed_raw = (os.getenv("PARENT_SELECTION_SEED") or "").strip()
    if seed_raw:
        try:
            rng = random.Random(int(seed_raw))
        except ValueError:
            rng = random
    else:
        rng = random
    return rng.choices(commits, weights=weights, k=1)[0]
