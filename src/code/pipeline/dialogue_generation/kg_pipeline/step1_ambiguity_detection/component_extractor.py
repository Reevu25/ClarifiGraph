"""
Component extraction — v2.

This keeps the same `split_into_components(graph)` API but preserves
purely cyclic islands instead of dropping them.
"""

from collections import defaultdict, deque
from typing import Dict, List, Set


AdjList = List[List[str]]
Graph = Dict[str, AdjList]
CompDict = Dict[str, Graph]


def build_in_degree(graph: Graph) -> Dict[str, int]:
    """Compute in-degree for every node mentioned anywhere in the graph."""
    in_degree: Dict[str, int] = defaultdict(int)

    for node in graph:
        in_degree[node] = in_degree[node]

    for _source, edges in graph.items():
        for target, _label in edges:
            in_degree[target] += 1
            if target not in graph:
                in_degree[target] = in_degree[target]

    return in_degree


def bfs_component(start: str, graph: Graph, visited: Set[str]) -> Graph:
    """Forward BFS that copies one connected island into a fresh subgraph."""
    component: Graph = {}
    queue: deque = deque([start])
    visited.add(start)

    while queue:
        current = queue.popleft()
        component[current] = graph.get(current, [])

        for target, _label in component[current]:
            if target not in visited:
                visited.add(target)
                queue.append(target)

    return component


def split_into_components(graph: Graph) -> CompDict:
    """
    Partition a graph into components keyed by their discovery root.

    Pass 1 seeds from zero-indegree roots.
    Pass 2 salvages any leftover purely cyclic islands.
    """
    in_degree = build_in_degree(graph)
    roots = sorted(node for node, degree in in_degree.items() if degree == 0)

    components: CompDict = {}
    visited: Set[str] = set()

    for root in roots:
        if root in visited:
            continue
        components[root] = bfs_component(root, graph, visited)

    leftovers = sorted(set(graph.keys()) - visited)
    for node in leftovers:
        if node in visited:
            continue
        components[node] = bfs_component(node, graph, visited)

    return components
