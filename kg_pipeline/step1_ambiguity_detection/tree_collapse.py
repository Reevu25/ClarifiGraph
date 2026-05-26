"""
Bottom-up collapse for convergent clarification branches.

If all branches under an ambiguous node resolve to the same FinalAnswer set,
the fork is semantically unnecessary and can be collapsed into a leaf.
"""

from typing import FrozenSet, List, Optional, Set, Tuple


def _normalize_final_answers(final_answers: List[List[str]]) -> FrozenSet[Tuple[str, ...]]:
    return frozenset(tuple(entry) for entry in final_answers)


def _collect_leaf_answers(node: dict) -> Optional[Set[FrozenSet[Tuple[str, ...]]]]:
    if not isinstance(node, dict):
        return None

    if node.get("error") is True:
        return None

    if node.get("ambiguous") is False:
        final_answers = node.get("FinalAnswer")
        if final_answers is None:
            return None
        return {_normalize_final_answers(final_answers)}

    result: Set[FrozenSet[Tuple[str, ...]]] = set()
    for child in node.get("user", {}).values():
        child_answers = _collect_leaf_answers(child)
        if child_answers is None:
            return None
        result.update(child_answers)

    return result if result else None


def collapse_convergent_paths(tree: dict) -> dict:
    if not isinstance(tree, dict):
        return tree

    if tree.get("error") is True:
        return tree
    if tree.get("ambiguous") is False:
        return tree

    new_user = {}
    any_child_changed = False
    for key, child in tree.get("user", {}).items():
        collapsed_child = collapse_convergent_paths(child)
        new_user[key] = collapsed_child
        if collapsed_child is not child:
            any_child_changed = True

    working = dict(tree)
    if any_child_changed:
        working["user"] = new_user

    answer_sets = _collect_leaf_answers(working)
    if answer_sets is None or len(answer_sets) != 1:
        return working

    only_answer = next(iter(answer_sets))
    current_path = working.get("currentPath", [])

    return {
        "ambiguous": False,
        "currentPath": list(current_path),
        "FinalAnswer": [list(entry) for entry in sorted(only_answer)],
    }
