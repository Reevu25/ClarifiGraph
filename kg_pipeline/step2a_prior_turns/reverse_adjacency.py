"""Build a reverse-adjacency view of a story graph for ancestor lookup."""

from typing import Dict, List, Tuple

Graph = Dict[str, List[List[str]]]
ReverseGraph = Dict[str, List[Tuple[str, str]]]


def build_reverse_graph(graph: Graph) -> ReverseGraph:
    """Invert ``graph`` so callers can ask "who points at this node?"

    Input  : source -> [[target, relation], ...]
    Output : target -> [(source, relation), ...]
    """
    reverse: ReverseGraph = {}
    for source, edges in graph.items():
        for edge in edges:
            if not isinstance(edge, list) or len(edge) < 2:
                continue
            target, relation = edge[0], edge[1]
            reverse.setdefault(target, []).append((source, relation))
    return reverse
