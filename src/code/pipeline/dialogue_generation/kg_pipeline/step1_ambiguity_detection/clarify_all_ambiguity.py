"""
Recursive ambiguity clarification — v2.

This is a drop-in replacement for the original Step 1 recursion. It keeps
the same returned tree schema while switching to the Claude/Aritra cyclic
graph logic:

- centroid-based entry node selection
- dynamic reachability under already-traversed edges
- explicit cycle handling with burned-edge tracking
"""

from typing import Dict, FrozenSet, List, Set, Tuple

from .cyclic_kg_disambiguation import Edge, can_reach, find_start_node


class DictGraph:
    """Read-only adapter over the `{node: [[child, relation], ...]}` format."""

    def __init__(self, adjacency: Dict[str, List[List[str]]]) -> None:
        self._adjacency = adjacency
        self._all_nodes: Set[str] = set(adjacency.keys())

        for _source, edges in adjacency.items():
            for target, _relation in edges:
                self._all_nodes.add(target)

        self._incoming: Dict[str, List[Tuple[str, str]]] = {node: [] for node in self._all_nodes}
        for source, edges in adjacency.items():
            for target, relation in edges:
                self._incoming[target].append((source, relation))

    def nodes(self):
        return iter(sorted(self._all_nodes))

    def get_outgoing(self, node: str) -> List[Tuple[str, str]]:
        return [(target, relation) for target, relation in self._adjacency.get(node, [])]

    def get_incoming(self, node: str) -> List[Tuple[str, str]]:
        return list(self._incoming.get(node, []))


def _reachable_target_answers(
    current_node: str,
    traversed_edges: Set[Edge],
    blocked_nodes: Set[str],
    graph_dict: Dict[str, List[List[str]]],
    target_relation: str,
    max_depth: int,
) -> List[List[str]]:
    """Collect every ``target_relation`` edge reachable from ``current_node``.

    Used to resolve a node when the clarification-turn cap is hit on a cyclic
    component: instead of forking again, we surface all still-reachable answers
    as a single FinalAnswer. ``blocked_nodes`` (the current path) are not
    re-entered, so the walk stays on a simple path.
    """
    from collections import deque

    answers: List[List[str]] = []
    seen_answers: Set[tuple] = set()
    queue: deque = deque([(current_node, 0)])
    visited: Set[str] = {current_node} | set(blocked_nodes)

    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for child_node, relation in graph_dict.get(node, []):
            edge: Edge = (node, child_node, relation)
            if relation == target_relation and edge not in traversed_edges:
                key = (child_node, relation)
                if key not in seen_answers:
                    seen_answers.add(key)
                    answers.append([child_node, relation])
                continue
            if edge in traversed_edges or child_node in visited:
                continue
            visited.add(child_node)
            queue.append((child_node, depth + 1))
    return answers


def _build_clarification_tree(
    current_node: str,
    entry_edge_label: str,
    current_path: List[List[str]],
    traversed_edges: Set[Edge],
    graph_dict: Dict[str, List[List[str]]],
    graph_adapter: DictGraph,
    target_relation: str,
    max_depth: int,
    clarify_depth: int = 0,
    enforce_cap: bool = False,
    max_clarify_turns: int = 3,
) -> dict:
    current_path.append([current_node, entry_edge_label])

    if current_node not in graph_dict:
        current_path.pop()
        return {"ambiguous": False, "error": True}

    # Node-level no-revisit: nodes already on the root→here path may not be
    # re-entered. On an acyclic graph a descendant can never reach an ancestor,
    # so this set never excludes anything and the tree is identical; on a cyclic
    # graph it is what stops the walk from looping back to re-clarify the same
    # target edges through irrelevant relations.
    path_nodes: Set[str] = {step[0] for step in current_path}

    frozen_blocked: FrozenSet[Edge] = frozenset(traversed_edges)
    candidates: List[List[str]] = []
    seen_continue: Set[str] = set()
    added_stop_here = False

    for child_node, relation in graph_dict[current_node]:
        edge: Edge = (current_node, child_node, relation)

        if relation == target_relation and not added_stop_here and edge not in traversed_edges:
            candidates.append([current_node, target_relation])
            added_stop_here = True

        if edge in traversed_edges:
            continue
        if child_node in seen_continue:
            continue
        if child_node == current_node:
            continue
        # Cycle guard: do not step onto a node already on the current path.
        if child_node in path_nodes:
            continue

        lookahead_blocked = frozen_blocked | {edge}
        if can_reach(
            child_node,
            target_relation,
            lookahead_blocked,
            graph_adapter,
            max_depth,
            blocked_nodes=path_nodes,
        ):
            candidates.append([child_node, relation])
            seen_continue.add(child_node)

    if len(candidates) == 0:
        current_path.pop()
        return {"ambiguous": False, "error": True}

    # Cycle-gated clarification-turn cap. Only active on cyclic components
    # (enforce_cap); acyclic components pass enforce_cap=False and are unaffected.
    # When a genuine fork (>1 candidate) would push past the turn budget, resolve
    # instead of asking again: emit all still-reachable target edges as the answer.
    if enforce_cap and len(candidates) > 1 and clarify_depth >= max_clarify_turns:
        answers = _reachable_target_answers(
            current_node, traversed_edges, path_nodes, graph_dict, target_relation, max_depth
        )
        if not answers:
            answers = [
                [child, relation]
                for child, relation in graph_dict[current_node]
                if relation == target_relation and (current_node, child, relation) not in traversed_edges
            ]
        result = {
            "ambiguous": False,
            "currentPath": current_path.copy(),
            "FinalAnswer": answers,
        }
        current_path.pop()
        return result

    if len(candidates) == 1:
        only_node, only_label = candidates[0]

        if only_node != current_node:
            edge = (current_node, only_node, only_label)
            traversed_edges.add(edge)
            result = _build_clarification_tree(
                only_node,
                only_label,
                current_path,
                traversed_edges,
                graph_dict,
                graph_adapter,
                target_relation,
                max_depth,
                clarify_depth=clarify_depth,
                enforce_cap=enforce_cap,
                max_clarify_turns=max_clarify_turns,
            )
            traversed_edges.discard(edge)
        else:
            result = {
                "ambiguous": False,
                "currentPath": current_path.copy(),
                "FinalAnswer": [
                    [child, relation]
                    for child, relation in graph_dict[current_node]
                    if relation == target_relation and (current_node, child, relation) not in traversed_edges
                ],
            }

        current_path.pop()
        return result

    result = {
        "ambiguous": True,
        "currentPath": current_path.copy(),
        "clarificationOptions": [list(candidate) for candidate in candidates],
        "user": {},
    }

    for candidate_node, candidate_label in candidates:
        if candidate_node != current_node:
            edge = (current_node, candidate_node, candidate_label)
            traversed_edges.add(edge)
            result["user"][candidate_node] = _build_clarification_tree(
                candidate_node,
                candidate_label,
                current_path,
                traversed_edges,
                graph_dict,
                graph_adapter,
                target_relation,
                max_depth,
                clarify_depth=clarify_depth + 1,
                enforce_cap=enforce_cap,
                max_clarify_turns=max_clarify_turns,
            )
            traversed_edges.discard(edge)
        else:
            result["user"][candidate_node] = {
                "ambiguous": False,
                "currentPath": current_path.copy(),
                "FinalAnswer": [
                    [child, relation]
                    for child, relation in graph_dict[current_node]
                    if relation == target_relation and (current_node, child, relation) not in traversed_edges
                ],
            }

    current_path.pop()
    return result


def _component_has_cycle(graph: Dict[str, List[List[str]]]) -> bool:
    """Iterative DFS three-colour cycle detection over the component subgraph.

    Acyclic components return False, which disables the clarification-turn cap so
    their trees are produced exactly as before.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {}
    for source, edges in graph.items():
        color.setdefault(source, WHITE)
        for target, _relation in edges:
            color.setdefault(target, WHITE)

    for start in list(color.keys()):
        if color[start] != WHITE:
            continue
        stack: List[tuple] = [(start, iter(graph.get(start, [])))]
        color[start] = GRAY
        while stack:
            node, it = stack[-1]
            advanced = False
            for child, _relation in it:
                state = color.get(child, WHITE)
                if state == GRAY:
                    return True
                if state == WHITE:
                    color[child] = GRAY
                    stack.append((child, iter(graph.get(child, []))))
                    advanced = True
                    break
            if not advanced:
                color[node] = BLACK
                stack.pop()
    return False


def clarifyAmbiguity2(
    userReferringComponent: str,
    graph: Dict[str, List[List[str]]],
    user_query_relation_name: str,
    contains_relation_name=None,
    max_depth: int = 8,
    max_clarify_turns: int = 3,
) -> dict:
    """
    Build the clarification tree for one relation inside one component.

    The signature intentionally stays compatible with the original
    implementation. `contains_relation_name` is accepted but ignored.

    For cyclic components a clarification-turn cap (``max_clarify_turns``) bounds
    the dialogue depth and node-level no-revisit stops cycle re-derivation. Both
    guards are no-ops on acyclic components, so their output is unchanged.
    """
    graph_adapter = DictGraph(graph)
    status, centroid = find_start_node(graph_adapter, user_query_relation_name)

    if status in ("AMBIGUOUS", "NO_AMBIGUITY") and centroid is not None:
        effective_start = centroid
    else:
        effective_start = userReferringComponent

    current_path: List[List[str]] = []
    traversed_edges: Set[Edge] = set()
    enforce_cap = _component_has_cycle(graph)

    return _build_clarification_tree(
        current_node=effective_start,
        entry_edge_label="##&first",
        current_path=current_path,
        traversed_edges=traversed_edges,
        graph_dict=graph,
        graph_adapter=graph_adapter,
        target_relation=user_query_relation_name,
        max_depth=max_depth,
        clarify_depth=0,
        enforce_cap=enforce_cap,
        max_clarify_turns=max_clarify_turns,
    )
