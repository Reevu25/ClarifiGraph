"""
Bottom-up collapse for convergent clarification branches.

If all branches under an ambiguous node resolve to the same FinalAnswer set,
the fork is semantically unnecessary and can be collapsed into a leaf.
"""

from typing import Dict, FrozenSet, List, Optional, Set, Tuple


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


def _union_final_answer(answer_sets: Set[FrozenSet[Tuple[str, ...]]]) -> List[List[str]]:
    """Flatten a set of leaf answer-sets into one sorted FinalAnswer list."""
    union: Set[Tuple[str, ...]] = set()
    for answers in answer_sets:
        union.update(answers)
    return [list(entry) for entry in sorted(union)]


def _collapse_redundant_subforks(
    node: dict,
    external_answers: Set[FrozenSet[Tuple[str, ...]]],
) -> dict:
    """Collapse an ambiguous sub-fork whose answers an ancestor fork already distinguishes.

    ``collapse_convergent_paths`` only looks *downward* — it collapses a fork when
    all its own leaves agree. This pass handles the *lateral* case: a nested fork
    every one of whose reachable leaf answer-sets already appears on a sibling
    branch of some ancestor fork. Such a fork re-asks a distinction the user has
    effectively already made, so it is replaced by a single FinalAnswer that is
    the union of its reachable target answers.

    ``external_answers`` is the set of leaf answer-sets reachable from sibling
    branches of every ancestor of ``node`` (never from within ``node`` itself).
    The root fork is passed an empty ``external_answers`` and so is never
    collapsed here — only genuinely redundant *nested* forks are.
    """
    if not isinstance(node, dict):
        return node
    if node.get("error") is True:
        return node
    if node.get("ambiguous") is False:
        return node

    own_answers = _collect_leaf_answers(node)

    # A non-root fork is redundant when every answer-set it can produce is
    # already distinguished by an ancestor fork's sibling branches.
    if (
        external_answers
        and own_answers is not None
        and own_answers.issubset(external_answers)
    ):
        return {
            "ambiguous": False,
            "currentPath": list(node.get("currentPath", [])),
            "FinalAnswer": _union_final_answer(own_answers),
        }

    # Recurse. For each child, the answers reachable from *its* siblings (plus the
    # inherited external set) form that child's external context.
    children = node.get("user", {})
    child_answer_map: Dict[str, Optional[Set[FrozenSet[Tuple[str, ...]]]]] = {
        key: _collect_leaf_answers(child) for key, child in children.items()
    }

    new_user = {}
    any_changed = False
    for key, child in children.items():
        sibling_answers: Set[FrozenSet[Tuple[str, ...]]] = set(external_answers)
        for other_key, other_answers in child_answer_map.items():
            if other_key != key and other_answers is not None:
                sibling_answers.update(other_answers)

        collapsed_child = _collapse_redundant_subforks(child, sibling_answers)
        new_user[key] = collapsed_child
        if collapsed_child is not child:
            any_changed = True

    if not any_changed:
        return node

    working = dict(node)
    working["user"] = new_user
    return working


def collapse_redundant_subforks(tree: dict) -> dict:
    """Top-level entry: collapse laterally-redundant nested forks (see helper).

    Run *after* ``collapse_convergent_paths``. The root receives an empty external
    answer set, so only nested forks whose distinctions an ancestor already makes
    are collapsed.
    """
    return _collapse_redundant_subforks(tree, set())
