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


def _build_clarification_tree(
    current_node: str,
    entry_edge_label: str,
    current_path: List[List[str]],
    traversed_edges: Set[Edge],
    graph_dict: Dict[str, List[List[str]]],
    graph_adapter: DictGraph,
    target_relation: str,
    max_depth: int,
) -> dict:
    current_path.append([current_node, entry_edge_label])

    if current_node not in graph_dict:
        current_path.pop()
        return {"ambiguous": False, "error": True}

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

        lookahead_blocked = frozen_blocked | {edge}
        if can_reach(child_node, target_relation, lookahead_blocked, graph_adapter, max_depth):
            candidates.append([child_node, relation])
            seen_continue.add(child_node)

    if len(candidates) == 0:
        current_path.pop()
        return {"ambiguous": False, "error": True}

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


def clarifyAmbiguity2(
    userReferringComponent: str,
    graph: Dict[str, List[List[str]]],
    user_query_relation_name: str,
    contains_relation_name=None,
    max_depth: int = 8,
) -> dict:
    """
    Build the clarification tree for one relation inside one component.

    The signature intentionally stays compatible with the original
    implementation. `contains_relation_name` is accepted but ignored.
    """
    graph_adapter = DictGraph(graph)
    status, centroid = find_start_node(graph_adapter, user_query_relation_name)

    if status in ("AMBIGUOUS", "NO_AMBIGUITY") and centroid is not None:
        effective_start = centroid
    else:
        effective_start = userReferringComponent

    current_path: List[List[str]] = []
    traversed_edges: Set[Edge] = set()

    return _build_clarification_tree(
        current_node=effective_start,
        entry_edge_label="##&first",
        current_path=current_path,
        traversed_edges=traversed_edges,
        graph_dict=graph,
        graph_adapter=graph_adapter,
        target_relation=user_query_relation_name,
        max_depth=max_depth,
    )
