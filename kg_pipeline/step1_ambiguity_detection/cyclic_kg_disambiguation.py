from collections import deque
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


NodeId = str
Relation = str
Edge = Tuple[NodeId, NodeId, Relation]


def get_ancestors_with_depth(graph, target_node: NodeId) -> Dict[NodeId, int]:
    queue: deque = deque([(target_node, 0)])
    ancestors_map: Dict[NodeId, int] = {target_node: 0}

    while queue:
        current_node, depth = queue.popleft()
        for parent_node, _relation in graph.get_incoming(current_node):
            if parent_node not in ancestors_map:
                ancestors_map[parent_node] = depth + 1
                queue.append((parent_node, depth + 1))

    return ancestors_map


def find_start_node(graph, target_relation: Relation) -> Tuple[str, Optional[NodeId]]:
    target_edges: List[Edge] = []
    target_sources: Set[NodeId] = set()

    for node in graph.nodes():
        for neighbor, relation in graph.get_outgoing(node):
            if relation == target_relation:
                target_edges.append((node, neighbor, relation))
                target_sources.add(node)

    if len(target_edges) == 0:
        return ("NO_TARGET", None)
    if len(target_edges) == 1:
        return ("NO_AMBIGUITY", target_edges[0][0])

    all_ancestor_maps: List[Dict[NodeId, int]] = [
        get_ancestors_with_depth(graph, source_node)
        for source_node in sorted(target_sources)
    ]

    common_ancestors: Set[NodeId] = set(all_ancestor_maps[0].keys())
    for ancestor_map in all_ancestor_maps[1:]:
        common_ancestors &= ancestor_map.keys()

    if not common_ancestors:
        return ("DISJOINT", None)

    best_node: Optional[NodeId] = None
    best_total = float("inf")
    for ancestor in sorted(common_ancestors):
        total = sum(ancestor_map[ancestor] for ancestor_map in all_ancestor_maps)
        if total < best_total:
            best_total = total
            best_node = ancestor

    return ("AMBIGUOUS", best_node)


def can_reach(
    start_node: NodeId,
    target_relation: Relation,
    blocked_edges: FrozenSet[Edge],
    graph,
    max_depth: int = 5,
) -> bool:
    queue: deque = deque([(start_node, 0)])
    visited_nodes: Set[NodeId] = {start_node}

    while queue:
        current_node, depth = queue.popleft()
        if depth >= max_depth:
            continue

        for neighbor, relation in graph.get_outgoing(current_node):
            edge: Edge = (current_node, neighbor, relation)

            if relation == target_relation:
                if edge not in blocked_edges:
                    return True
                continue

            if edge in blocked_edges:
                continue
            if neighbor in visited_nodes:
                continue
            visited_nodes.add(neighbor)
            queue.append((neighbor, depth + 1))

    return False
