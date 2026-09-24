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


def _collapse_self_recurrence(node: dict, ancestor_entities: FrozenSet[str]) -> dict:
    """Collapse a fork that re-offers an entity the user already chose upstream.

    Genuine multi-hop clarification introduces a *new* entity at each fork. When a
    fork instead re-offers an entity already committed to earlier on the path
    (e.g. pick "Judson Laipply" -> then asked "YouTube, *Judson Laipply*, or ...?"),
    that re-presentation is redundant: the user has already named the entity, so the
    fork should resolve to that entity's own direct answer rather than ask again.

    A re-offered entity can only ever be the stop-here self-option
    ``[entity, target_relation]`` — the node-level no-revisit guard in
    ``clarify_all_ambiguity`` already prevents *continue*-candidates from stepping
    onto a path node — so the redundant branch is always a leaf carrying that
    entity's direct target answers. We resolve the whole fork to those answers; any
    sibling branches are onward hops past the already-chosen entity (not what the
    user asked for) and are dropped with it.
    """
    if not isinstance(node, dict) or node.get("error") is True:
        return node
    if node.get("ambiguous") is False:
        return node

    options = node.get("clarificationOptions", [])
    user = node.get("user", {})

    redundant_entities = [
        opt[0] for opt in options
        if isinstance(opt, list) and opt and opt[0] in ancestor_entities
    ]
    if redundant_entities:
        answers: List[List[str]] = []
        seen: Set[Tuple[str, ...]] = set()
        for entity in redundant_entities:
            child = user.get(entity, {})
            # Self-option is a leaf by construction; fall back to a leaf-answer
            # union only if that invariant is ever violated, so we never emit an
            # ambiguous node with an empty FinalAnswer.
            child_answers = child.get("FinalAnswer") if isinstance(child, dict) else None
            if not child_answers:
                leaf_sets = _collect_leaf_answers(child)
                child_answers = _union_final_answer(leaf_sets) if leaf_sets else []
            for entry in child_answers:
                key = tuple(entry)
                if key not in seen:
                    seen.add(key)
                    answers.append(list(entry))
        return {
            "ambiguous": False,
            "currentPath": list(node.get("currentPath", [])),
            "FinalAnswer": answers,
        }

    new_user = {}
    any_changed = False
    for key, child in user.items():
        collapsed_child = _collapse_self_recurrence(child, ancestor_entities | {key})
        new_user[key] = collapsed_child
        if collapsed_child is not child:
            any_changed = True

    if not any_changed:
        return node

    working = dict(node)
    working["user"] = new_user
    return working


def collapse_self_recurrence(tree: dict) -> dict:
    """Top-level entry: collapse forks that re-offer an already-chosen entity.

    Run *after* ``collapse_redundant_subforks``. The root receives an empty
    ancestor set, so the first clarification turn is never collapsed — only nested
    forks that redundantly re-present an upstream choice are.
    """
    return _collapse_self_recurrence(tree, frozenset())


def _dedup_answer_options(node: dict, direct_subjects: FrozenSet[str]) -> dict:
    """Drop redundant *drift* clarification options that add no new answer.

    A clarification turn only earns its keep if each option leads somewhere the
    others don't. But "distinctness" must not punish genuine entities: in the KG the
    answer is only the bare target node, so two real sources can share a coarse
    answer (e.g. Herbert Hoover and Politicians both "USED -> Teleprompter"). Those
    are kept — they are *direct subjects* of the relation and each is a legitimate
    clarification the dialogue stage fleshes out differently.

    Only *drift* options are de-duplicated: an option whose entity is **not** a
    direct subject of the relation reaches its answer by multi-hop navigation
    (e.g. several paths all wandering to "YouTube was CREATED"). A drift option is
    dropped when its full answer-set already appears among the options kept so far
    (direct or drift). A drift option that is the *only* route to some answer-set
    survives, so no answer is ever lost.

    Processed bottom-up. If pruning leaves a single surviving option, the fork is a
    no-op choice and is replaced by that option's subtree (its own internal
    distinctions are preserved).
    """
    if not isinstance(node, dict) or node.get("error") is True:
        return node
    if node.get("ambiguous") is False:
        return node

    user = node.get("user", {})
    options = node.get("clarificationOptions", [])

    new_user: Dict[str, dict] = {}
    any_child_changed = False
    for key, child in user.items():
        deduped = _dedup_answer_options(child, direct_subjects)
        new_user[key] = deduped
        if deduped is not child:
            any_child_changed = True

    kept_options: List[list] = []
    kept_user: Dict[str, dict] = {}
    kept_signatures: Set[object] = set()
    for option in options:
        if not (isinstance(option, list) and option):
            continue
        entity = option[0]
        child = new_user.get(entity)
        answer_sets = _collect_leaf_answers(child) if isinstance(child, dict) else None
        signature: object
        if answer_sets is None:
            signature = ("__unresolved__", len(kept_options))
        else:
            signature = frozenset(answer_sets)

        is_direct = entity in direct_subjects
        # Direct subjects are always kept. A drift option is dropped only when its
        # answer-set is already covered by a previously-kept option.
        if not is_direct and signature in kept_signatures:
            continue
        kept_options.append(option)
        kept_user[entity] = child
        kept_signatures.add(signature)

    dropped_any = len(kept_options) != len(options)
    if not dropped_any and not any_child_changed:
        return node

    if len(kept_options) == 1:
        # A one-way "choice" is no choice; promote the surviving subtree.
        return kept_user[kept_options[0][0]]

    working = dict(node)
    working["clarificationOptions"] = kept_options
    working["user"] = kept_user
    return working


def dedup_answer_options(tree: dict, direct_subjects: FrozenSet[str]) -> dict:
    """Top-level entry: drop redundant multi-hop drift options that add no new answer.

    ``direct_subjects`` is the set of entities that are a subject of the target
    relation in the story graph; options keyed by such an entity are never dropped.
    """
    return _dedup_answer_options(tree, frozenset(direct_subjects))
