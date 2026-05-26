"""
Compares the Pipeline (algo tree) output against LLM-only baselines.

Two evaluation modes:
  option_a — Pipeline (algo tree) vs Option A (LLM given relation names)
  option_b — Pipeline (algo tree) vs Option B (LLM discovers relations independently)

Metrics:
  1. Structural: tree depth, total nodes, leaf count, branching factor
  2. Entity Coverage: Jaccard overlap of all entities across the entire tree
  3. Ambiguity Detection: TP/FP/FN/TN + P/R/F1 for ambiguous flag agreement
  4. Clarification Options: word-overlap Jaccard matching
  5. Final Answers: word-overlap Jaccard matching
  6. Relation Discovery (Option B only): how many algo relations were found

Usage (as module):
  python -m ambiguity_clarification_pipeline.evaluation.evaluate --storyID 5238 --mode option_a
  python -m ambiguity_clarification_pipeline.evaluation.evaluate --storyID 5238 --mode option_b
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import re

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ..config import (
    ALGO_TREE_DIR,
    LLM_TREES_DIR,
    LLM_DIRECT_TREES_DIR,
    EVALUATION_DIR,
)


# ── Tee stdout to terminal + file ────────────────────────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except UnicodeEncodeError:
                enc = getattr(s, "encoding", None) or "utf-8"
                s.write(data.encode(enc, errors="replace").decode(enc, errors="replace"))
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# ── Text Matching Utilities ───────────────────────────────────────────────────
_STOP_WORDS = {"the", "a", "an", "is", "was", "were", "are", "of", "in", "to", "and", "or", "for", "it", "he", "she", "they"}


def tokenize(text: str) -> Set[str]:
    """Lowercase, strip punctuation, remove stop words. NO stemming (for entities/answers)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOP_WORDS}


def _prefix(word: str, min_len: int = 5) -> str:
    """Take the first min_len chars of a word for fuzzy prefix matching."""
    return word[:min_len] if len(word) >= min_len else word


def relation_name_similarity(a: str, b: str) -> float:
    """Fuzzy similarity for relation names using prefix matching.

    Works for: REPRESENTED_STATE vs REPRESENTS_LOCATION (both have prefix 'repre')
    Rejects: DEFEATED vs PARTICIPATED_IN (no shared prefix)
    """
    words_a = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in _STOP_WORDS}
    words_b = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in _STOP_WORDS}
    if not words_a or not words_b:
        return 0.0

    # Exact match count
    exact_matches = len(words_a & words_b)

    # Prefix match: check if any word in A shares a 5-char prefix with any word in B
    prefixes_a = {_prefix(w) for w in words_a}
    prefixes_b = {_prefix(w) for w in words_b}
    prefix_matches = len(prefixes_a & prefixes_b)

    total_words = max(len(words_a), len(words_b))
    # Use the better of exact or prefix matching
    best_matches = max(exact_matches, prefix_matches)
    return best_matches / total_words


def jaccard_similarity(a: str, b: str) -> float:
    """Word-level Jaccard similarity (no stemming) for entities/answers."""
    set_a = tokenize(a)
    set_b = tokenize(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def jaccard_match(a: str, b: str, threshold: float = 0.4) -> bool:
    """Returns True if Jaccard similarity >= threshold."""
    return jaccard_similarity(a, b) >= threshold


def best_match(candidate: str, options: List[str], threshold: float = 0.4) -> Tuple[str, float]:
    """Find the best Jaccard match for candidate in options."""
    best_opt = None
    best_score = 0.0
    for opt in options:
        score = jaccard_similarity(candidate, opt)
        if score > best_score:
            best_score = score
            best_opt = opt
    if best_score >= threshold:
        return best_opt, best_score
    return None, best_score


# ── Tree Statistics ───────────────────────────────────────────────────────────
def tree_stats(node: Dict[str, Any], depth: int = 0) -> Dict[str, Any]:
    """Recursively compute tree statistics for a single relation subtree."""
    stats = {"depth": depth, "total_nodes": 1, "leaves": 0, "ambiguous_nodes": 0, "children_counts": []}

    if node.get("ambiguous", False):
        stats["ambiguous_nodes"] = 1
        user_branches = node.get("user", {})
        num_children = len(user_branches)
        stats["children_counts"] = [num_children]
        for _key, child in user_branches.items():
            child_stats = tree_stats(child, depth + 1)
            stats["depth"] = max(stats["depth"], child_stats["depth"])
            stats["total_nodes"] += child_stats["total_nodes"]
            stats["leaves"] += child_stats["leaves"]
            stats["ambiguous_nodes"] += child_stats["ambiguous_nodes"]
            stats["children_counts"] += child_stats["children_counts"]
    else:
        stats["leaves"] = 1

    return stats


def format_stats(s: Dict[str, Any]) -> str:
    avg_branching = sum(s["children_counts"]) / len(s["children_counts"]) if s["children_counts"] else 0
    return f"depth={s['depth']}, nodes={s['total_nodes']}, leaves={s['leaves']}, ambiguous={s['ambiguous_nodes']}, avg_branching={avg_branching:.1f}"


# ── Entity Extraction ─────────────────────────────────────────────────────────
def collect_entities(node: Dict[str, Any]) -> Set[str]:
    """Recursively collect all entity names from a tree node."""
    entities: Set[str] = set()

    # Collect from clarification_options / clarificationOptions
    for key in ("clarification_options", "clarificationOptions"):
        for pair in node.get(key, []):
            if isinstance(pair, list) and len(pair) >= 1:
                entity = str(pair[0]).strip()
                if entity and entity not in ("@@start",):
                    entities.add(entity.lower())

    # Collect from FinalAnswer
    for pair in node.get("FinalAnswer", []):
        if isinstance(pair, list) and len(pair) >= 1:
            entity = str(pair[0]).strip()
            if entity:
                entities.add(entity.lower())

    # Recurse into user branches
    for _key, child in node.get("user", {}).items():
        entities |= collect_entities(child)

    return entities


def entity_coverage(algo_entities: Set[str], llm_entities: Set[str]) -> Dict[str, Any]:
    """Compute entity overlap metrics."""
    if not algo_entities and not llm_entities:
        return {"overlap": 1.0, "algo_covered": 1.0, "llm_precision": 1.0, "common": set(), "algo_only": set(), "llm_only": set()}

    # Use Jaccard-based fuzzy matching for entities
    matched_algo: Set[str] = set()
    matched_llm: Set[str] = set()

    for a_ent in algo_entities:
        for l_ent in llm_entities:
            if jaccard_match(a_ent, l_ent, threshold=0.5):
                matched_algo.add(a_ent)
                matched_llm.add(l_ent)

    algo_covered = len(matched_algo) / len(algo_entities) if algo_entities else 1.0
    llm_precision = len(matched_llm) / len(llm_entities) if llm_entities else 1.0
    overlap = (algo_covered + llm_precision) / 2  # harmonic would be better but this is simpler

    return {
        "overlap": overlap,
        "algo_covered": algo_covered,
        "llm_precision": llm_precision,
        "common_algo": matched_algo,
        "common_llm": matched_llm,
        "algo_only": algo_entities - matched_algo,
        "llm_only": llm_entities - matched_llm,
    }


# ── Metrics Container ─────────────────────────────────────────────────────────
def new_metrics() -> Dict[str, int]:
    return {
        "true_positives": 0,
        "true_negatives": 0,
        "false_negative": 0,
        "false_positive": 0,
        "true_positives_choice": 0,
        "false_positive_choice": 0,
        "false_negative_choice": 0,
        "true_positives_final_answer": 0,
        "false_positive_final_answer": 0,
        "false_negative_final_answer": 0,
    }


# ── Per-Node Evaluation (recursive) ──────────────────────────────────────────
def check(algo_node: Dict[str, Any], llm_node: Dict[str, Any], metrics: Dict[str, int], indent: int = 0) -> None:
    pad = "  " * indent
    common_map: Dict[str, str] = {}

    algo_ambiguous = algo_node.get("ambiguous", False)
    llm_ambiguous = llm_node.get("ambiguous", False)
    print(f"{pad}  Algo says ambiguous={algo_ambiguous}  |  LLM says ambiguous={llm_ambiguous}")

    # ── Both AMBIGUOUS ────────────────────────────────────────────────────────
    if llm_ambiguous and algo_ambiguous:
        metrics["true_positives"] += 1
        print(f"{pad}  [TP] AMBIGUITY MATCH (both say ambiguous)")

        algo_options = [c[0] for c in algo_node.get("clarificationOptions", algo_node.get("clarification_options", []))]
        llm_options = [c[0] for c in llm_node.get("clarification_options", llm_node.get("clarificationOptions", []))]
        print(f"{pad}  Algo options: {algo_options}")
        print(f"{pad}  LLM  options: {llm_options}")

        used_algo: Set[str] = set()
        for llm_opt in llm_options:
            matched, score = best_match(llm_opt, [a for a in algo_options if a not in used_algo])
            if matched is not None:
                common_map[llm_opt] = matched
                used_algo.add(matched)
                metrics["true_positives_choice"] += 1
                print(f"{pad}    [TP] Option MATCHED: LLM '{llm_opt}' <-> Algo '{matched}' (Jaccard={score:.2f})")
            else:
                metrics["false_positive_choice"] += 1
                print(f"{pad}    [FP] Option EXTRA (LLM only): '{llm_opt}'")

        missed = [a for a in algo_options if a not in used_algo]
        if missed:
            metrics["false_negative_choice"] += len(missed)
            print(f"{pad}    [FN] Options MISSED by LLM: {missed}")

    # ── Both NOT AMBIGUOUS (leaf) ─────────────────────────────────────────────
    elif not llm_ambiguous and not algo_ambiguous:
        metrics["true_negatives"] += 1
        print(f"{pad}  [TN] LEAF MATCH (both resolved)")

        algo_answers = [c[0] for c in algo_node.get("FinalAnswer", [])]
        llm_answers = [c[0] for c in llm_node.get("FinalAnswer", [])]
        print(f"{pad}  Algo answers: {algo_answers}")
        print(f"{pad}  LLM  answers: {llm_answers}")

        used_algo_ans: Set[str] = set()
        for llm_ans in llm_answers:
            matched, score = best_match(llm_ans, [a for a in algo_answers if a not in used_algo_ans])
            if matched is not None:
                used_algo_ans.add(matched)
                metrics["true_positives_final_answer"] += 1
                print(f"{pad}    [TP] Answer MATCHED: LLM '{llm_ans}' <-> Algo '{matched}' (Jaccard={score:.2f})")
            else:
                metrics["false_positive_final_answer"] += 1
                print(f"{pad}    [FP] Answer EXTRA (LLM only): '{llm_ans}'")

        missed_ans = [a for a in algo_answers if a not in used_algo_ans]
        if missed_ans:
            metrics["false_negative_final_answer"] += len(missed_ans)
            print(f"{pad}    [FN] Answers MISSED by LLM: {missed_ans}")

    # ── Disagreement ──────────────────────────────────────────────────────────
    elif llm_ambiguous and not algo_ambiguous:
        metrics["false_positive"] += 1
        print(f"{pad}  [FP] LLM said ambiguous but pipeline says resolved")

    elif not llm_ambiguous and algo_ambiguous:
        metrics["false_negative"] += 1
        print(f"{pad}  [FN] LLM said resolved but pipeline says ambiguous")

    # ── Recurse into matched branches ─────────────────────────────────────────
    if common_map:
        print(f"{pad}  -> Recursing into {len(common_map)} matched branch(es)...")
        algo_user = algo_node.get("user", {})
        llm_user = llm_node.get("user", {})
        for llm_opt, algo_opt in common_map.items():
            if algo_opt in algo_user and llm_opt in llm_user:
                print(f"{pad}  Branch: '{llm_opt}' <-> '{algo_opt}'")
                check(algo_user[algo_opt], llm_user[llm_opt], metrics, indent=indent + 2)


# ── Relation Matching for Option B ────────────────────────────────────────────
def match_relations_fuzzy(
    algo_relations: Dict[str, Any],
    llm_relations: Dict[str, Any],
) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Match LLM relations to algo relations by entity overlap."""
    matched: Dict[str, str] = {}  # llm_rel -> algo_rel
    used_algo: Set[str] = set()

    # First pass: try name matching
    for llm_rel in llm_relations:
        for algo_rel in algo_relations:
            if algo_rel in used_algo:
                continue
            name_sim = relation_name_similarity(llm_rel.replace("_", " "), algo_rel.replace("_", " "))
            if name_sim >= 0.5:
                matched[llm_rel] = algo_rel
                used_algo.add(algo_rel)
                break

    # Second pass: combined name similarity + entity overlap for unmatched
    # Requires BOTH: some name similarity (>0) AND entity overlap >= 0.5
    # This prevents spurious matches like DEFEATED↔PARTICIPATED_IN where
    # entities overlap only because the story has a small character cast.
    unmatched_llm = [r for r in llm_relations if r not in matched]
    unmatched_algo = [r for r in algo_relations if r not in used_algo]

    for llm_rel in unmatched_llm:
        llm_ents = collect_entities(llm_relations[llm_rel])
        best_algo = None
        best_score = 0.0
        best_debug = ""

        for algo_rel in unmatched_algo:
            if algo_rel in used_algo:
                continue
            algo_ents = collect_entities(algo_relations[algo_rel])
            if not algo_ents:
                continue

            # Name similarity (even partial — e.g. "REPRESENTED_STATE" vs "REPRESENTS_LOCATION")
            name_sim = relation_name_similarity(llm_rel.replace("_", " "), algo_rel.replace("_", " "))

            # Entity overlap
            ent_overlap = len(llm_ents & algo_ents) / len(algo_ents) if algo_ents else 0.0

            # Combined score: require SOME name similarity to avoid spurious entity-only matches
            if name_sim > 0 and ent_overlap >= 0.5:
                combined = 0.4 * name_sim + 0.6 * ent_overlap
                if combined > best_score:
                    best_score = combined
                    best_algo = algo_rel
                    best_debug = f"name_sim={name_sim:.2f}, ent_overlap={ent_overlap:.2f}, combined={combined:.2f}"

        if best_algo:
            matched[llm_rel] = best_algo
            used_algo.add(best_algo)
            print(f"    [fuzzy-match] '{llm_rel}' → '{best_algo}' ({best_debug})")

    unmatched_llm_final = [r for r in llm_relations if r not in matched]
    unmatched_algo_final = [r for r in algo_relations if r not in used_algo]
    return matched, unmatched_llm_final, unmatched_algo_final


# ── Compute P/R/F1 from TP/FP/FN ─────────────────────────────────────────────
def prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


# ── Path helpers ──────────────────────────────────────────────────────────────
def default_algo_path(story_id: str) -> Path:
    return ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"


def default_llm_path(story_id: str, mode: str) -> Path:
    if mode == "option_b":
        return LLM_DIRECT_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm_direct.json"
    return LLM_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm.json"


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM ambiguity tree against pipeline (algo) ground truth")
    parser.add_argument("--storyID", type=str, required=True, help="Story ID to evaluate")
    parser.add_argument("--mode", type=str, choices=["option_a", "option_b"], default="option_a",
                        help="Evaluation mode: option_a (matched relations) or option_b (fuzzy relation matching)")
    parser.add_argument("--algo-tree", type=str, default=None,
                        help="Explicit path to algo (pipeline) ground truth JSON. Default: outputs/algo_ambiguity_tree/algo_ambiguity_tree_<storyID>.json")
    parser.add_argument("--llm-tree", type=str, default=None,
                        help="Explicit path to LLM tree JSON. Default depends on --mode.")
    args = parser.parse_args()

    story_id = args.storyID
    suffix = f"_{args.mode}" if args.mode != "option_a" else ""

    algo_tree_path = Path(args.algo_tree) if args.algo_tree else default_algo_path(story_id)
    llm_tree_path = Path(args.llm_tree) if args.llm_tree else default_llm_path(story_id, args.mode)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    eval_output_path = EVALUATION_DIR / f"evaluation_{story_id}{suffix}.txt"
    _eval_file = open(eval_output_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, _eval_file)

    print(f"\n{'=' * 70}")
    print(f"  EVALUATION REPORT")
    print(f"  Story ID : {story_id}")
    print(f"  Mode     : {args.mode}")
    print(f"  Pipeline : {algo_tree_path}")
    print(f"  LLM tree : {llm_tree_path}")
    print(f"{'=' * 70}\n")

    # Resolve paths for both Option A and Option B
    option_a_path = default_llm_path(story_id, "option_a")
    option_b_path = default_llm_path(story_id, "option_b")

    # Check if the required files for the requested mode exist
    algo_exists = algo_tree_path.exists()
    option_a_exists = option_a_path.exists()
    option_b_exists = option_b_path.exists()
    requested_llm_exists = llm_tree_path.exists()

    print(f"Checking file availability:")
    print(f"  Pipeline (algo)   : {algo_tree_path} → {'✓' if algo_exists else '✗'}")
    print(f"  Option A (LLM)    : {option_a_path} → {'✓' if option_a_exists else '✗'}")
    print(f"  Option B (LLM)    : {option_b_path} → {'✓' if option_b_exists else '✗'}\n")

    # Skip if any required file is missing
    if not algo_exists:
        print(f"SKIPPING Story {story_id}: Pipeline (algo) tree not found")
        sys.stdout = sys.__stdout__
        _eval_file.close()
        sys.exit(0)

    if not requested_llm_exists:
        print(f"SKIPPING Story {story_id}: Required LLM tree for mode '{args.mode}' not found")
        print(f"  Expected: {llm_tree_path}")
        sys.stdout = sys.__stdout__
        _eval_file.close()
        sys.exit(0)

    print("✓ All required files found. Proceeding with evaluation...\n")

    with open(algo_tree_path, "r", encoding="utf-8") as f:
        algo_data = json.load(f)
    with open(llm_tree_path, "r", encoding="utf-8") as f:
        llm_data = json.load(f)

    algo_tree = algo_data.get(story_id, algo_data)
    llm_tree = llm_data.get(story_id, llm_data)

    if isinstance(algo_tree, dict) and story_id in algo_tree and isinstance(algo_tree[story_id], dict):
        algo_tree = algo_tree[story_id]
    if isinstance(llm_tree, dict) and story_id in llm_tree and isinstance(llm_tree[story_id], dict):
        llm_tree = llm_tree[story_id]

    algo_relations = list(algo_tree.keys())
    llm_relations = list(llm_tree.keys())

    print(f"Pipeline relations ({len(algo_relations)}): {algo_relations}")
    print(f"LLM relations      ({len(llm_relations)}): {llm_relations}\n")

    # ── Section 1: Structural Comparison ─────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  SECTION 1: STRUCTURAL COMPARISON")
    print(f"{'=' * 70}")

    algo_total_stats = {"depth": 0, "total_nodes": 0, "leaves": 0, "ambiguous_nodes": 0, "children_counts": []}
    llm_total_stats = {"depth": 0, "total_nodes": 0, "leaves": 0, "ambiguous_nodes": 0, "children_counts": []}

    for rel in algo_relations:
        s = tree_stats(algo_tree[rel])
        algo_total_stats["depth"] = max(algo_total_stats["depth"], s["depth"])
        algo_total_stats["total_nodes"] += s["total_nodes"]
        algo_total_stats["leaves"] += s["leaves"]
        algo_total_stats["ambiguous_nodes"] += s["ambiguous_nodes"]
        algo_total_stats["children_counts"] += s["children_counts"]
        print(f"  Pipeline | {rel:30s} | {format_stats(s)}")

    print()
    for rel in llm_relations:
        s = tree_stats(llm_tree[rel])
        llm_total_stats["depth"] = max(llm_total_stats["depth"], s["depth"])
        llm_total_stats["total_nodes"] += s["total_nodes"]
        llm_total_stats["leaves"] += s["leaves"]
        llm_total_stats["ambiguous_nodes"] += s["ambiguous_nodes"]
        llm_total_stats["children_counts"] += s["children_counts"]
        print(f"  LLM      | {rel:30s} | {format_stats(s)}")

    print(f"\n  --- TOTALS ---")
    print(f"  Pipeline : {format_stats(algo_total_stats)}")
    print(f"  LLM      : {format_stats(llm_total_stats)}")

    # ── Section 2: Entity Coverage ────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  SECTION 2: ENTITY COVERAGE")
    print(f"{'=' * 70}")

    all_algo_entities: Set[str] = set()
    all_llm_entities: Set[str] = set()
    for rel in algo_relations:
        all_algo_entities |= collect_entities(algo_tree[rel])
    for rel in llm_relations:
        all_llm_entities |= collect_entities(llm_tree[rel])

    coverage = entity_coverage(all_algo_entities, all_llm_entities)
    print(f"\n  Pipeline entities ({len(all_algo_entities)}): {sorted(all_algo_entities)}")
    print(f"  LLM entities      ({len(all_llm_entities)}): {sorted(all_llm_entities)}")
    print(f"\n  Entity Recall  (algo entities found by LLM) : {coverage['algo_covered']:.3f}")
    print(f"  Entity Precision (LLM entities in algo)      : {coverage['llm_precision']:.3f}")
    print(f"  Overall overlap                              : {coverage['overlap']:.3f}")
    if coverage["algo_only"]:
        print(f"  Entities MISSED by LLM : {sorted(coverage['algo_only'])}")
    if coverage["llm_only"]:
        print(f"  Entities EXTRA in LLM  : {sorted(coverage['llm_only'])}")

    # ── Section 3: Relation Matching ──────────────────────────────────────────
    print(f"\n{'=' * 70}")
    if args.mode == "option_b":
        print("  SECTION 3: RELATION DISCOVERY (Option B)")
    else:
        print("  SECTION 3: RELATION MATCHING (Option A)")
    print(f"{'=' * 70}")

    metrics = new_metrics()

    if args.mode == "option_b":
        # Fuzzy matching for Option B
        rel_matched, rel_extra_llm, rel_missed_algo = match_relations_fuzzy(algo_tree, llm_tree)
        print(f"\n  Matched relations ({len(rel_matched)}):")
        for llm_r, algo_r in rel_matched.items():
            print(f"    LLM '{llm_r}' <-> Pipeline '{algo_r}'")
        if rel_extra_llm:
            print(f"\n  Extra LLM relations (not in pipeline): {rel_extra_llm}")
        if rel_missed_algo:
            print(f"  Pipeline relations MISSED by LLM     : {rel_missed_algo}")
        rel_discovery_recall = len(rel_matched) / len(algo_relations) if algo_relations else 0
        print(f"\n  Relation Discovery Recall: {rel_discovery_recall:.3f} ({len(rel_matched)}/{len(algo_relations)})")

        # Evaluate matched relations
        for llm_rel, algo_rel in rel_matched.items():
            print(f"\n{'.' * 50}")
            print(f"  RELATION: LLM '{llm_rel}' vs Pipeline '{algo_rel}'")
            print(f"{'.' * 50}")
            check(algo_tree[algo_rel], llm_tree[llm_rel], metrics, indent=1)

    else:
        # Exact matching for Option A (same relation names)
        common_relations = [r for r in algo_relations if r in llm_relations]
        algo_only = [r for r in algo_relations if r not in llm_relations]
        llm_only = [r for r in llm_relations if r not in algo_relations]

        print(f"\n  Common relations ({len(common_relations)}): {common_relations}")
        if algo_only:
            print(f"  Pipeline-only relations ({len(algo_only)}): {algo_only}")
        if llm_only:
            print(f"  LLM-only relations ({len(llm_only)}): {llm_only}")

        for rel in common_relations:
            print(f"\n{'.' * 50}")
            print(f"  RELATION: {rel}")
            print(f"{'.' * 50}")
            check(algo_tree[rel], llm_tree[rel], metrics, indent=1)

    # ── Section 4: Final Metrics ──────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  SECTION 4: FINAL METRICS SUMMARY")
    print(f"{'=' * 70}")

    # Ambiguity detection
    p, r, f1 = prf1(metrics["true_positives"], metrics["false_positive"], metrics["false_negative"])
    print(f"\n  [ Ambiguity Detection ]")
    print(f"    True  Positives (both ambiguous)      : {metrics['true_positives']}")
    print(f"    True  Negatives (both resolved)        : {metrics['true_negatives']}")
    print(f"    False Positives (LLM over-detected)    : {metrics['false_positive']}")
    print(f"    False Negatives (LLM missed ambiguity) : {metrics['false_negative']}")
    print(f"    Precision: {p:.3f}  Recall: {r:.3f}  F1: {f1:.3f}")

    # Clarification options
    p_c, r_c, f1_c = prf1(metrics["true_positives_choice"], metrics["false_positive_choice"], metrics["false_negative_choice"])
    print(f"\n  [ Clarification Options ]")
    print(f"    True  Positives (option matched)       : {metrics['true_positives_choice']}")
    print(f"    False Positives (LLM extra options)     : {metrics['false_positive_choice']}")
    print(f"    False Negatives (LLM missed options)    : {metrics['false_negative_choice']}")
    print(f"    Precision: {p_c:.3f}  Recall: {r_c:.3f}  F1: {f1_c:.3f}")

    # Final answers
    p_a, r_a, f1_a = prf1(metrics["true_positives_final_answer"], metrics["false_positive_final_answer"], metrics["false_negative_final_answer"])
    print(f"\n  [ Final Answers ]")
    print(f"    True  Positives (answer matched)       : {metrics['true_positives_final_answer']}")
    print(f"    False Positives (LLM extra answers)     : {metrics['false_positive_final_answer']}")
    print(f"    False Negatives (LLM missed answers)    : {metrics['false_negative_final_answer']}")
    print(f"    Precision: {p_a:.3f}  Recall: {r_a:.3f}  F1: {f1_a:.3f}")

    # Structural summary
    print(f"\n  [ Structural ]")
    algo_avg_b = sum(algo_total_stats["children_counts"]) / len(algo_total_stats["children_counts"]) if algo_total_stats["children_counts"] else 0
    llm_avg_b = sum(llm_total_stats["children_counts"]) / len(llm_total_stats["children_counts"]) if llm_total_stats["children_counts"] else 0
    print(f"    Pipeline: {algo_total_stats['total_nodes']} nodes, {algo_total_stats['leaves']} leaves, max depth {algo_total_stats['depth']}, avg branching {algo_avg_b:.1f}")
    print(f"    LLM     : {llm_total_stats['total_nodes']} nodes, {llm_total_stats['leaves']} leaves, max depth {llm_total_stats['depth']}, avg branching {llm_avg_b:.1f}")

    # Entity summary
    print(f"\n  [ Entity Coverage ]")
    print(f"    Entity Recall   : {coverage['algo_covered']:.3f}")
    print(f"    Entity Precision: {coverage['llm_precision']:.3f}")
    print(f"    Overall Overlap : {coverage['overlap']:.3f}")

    # Option B extra info
    if args.mode == "option_b":
        print(f"\n  [ Relation Discovery ]")
        print(f"    Relation Discovery Recall: {rel_discovery_recall:.3f} ({len(rel_matched)}/{len(algo_relations)})")

    print(f"\n  Raw metrics: {metrics}")
    print(f"{'=' * 70}\n")

    # ── Close ─────────────────────────────────────────────────────────────────
    sys.stdout = sys.__stdout__
    _eval_file.close()
    print(f"Evaluation saved to: {eval_output_path}")


if __name__ == "__main__":
    main()
