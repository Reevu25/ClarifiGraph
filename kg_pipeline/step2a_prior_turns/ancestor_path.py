"""Collect up to K unambiguous KG facts that contextualize a branch source.

CoQA story graphs are heavily source-rooted — most "entities" appear as
top-level source keys, with their facts as outgoing edges, and very few
incoming edges. So a pure reverse-adjacency ancestor walk often yields
nothing useful. Instead, we collect prior-context facts from **both**
directions, in priority order:

1. **Forward siblings** of the branch source — its other outgoing edges,
   excluding the relation under clarification. These are the canonical
   "what else do we know about this entity" facts.
2. **Reverse ancestors** — incoming edges (who points at this node?).
   Falls back here when forward siblings are exhausted.

The returned list is **deterministic** (input order preserved) and capped
at ``k`` edges total. Each edge is ``(source, relation, target)`` framed
so the LLM can naturally narrate "X did Y to Z."
"""

from typing import Dict, List, Optional, Tuple

from .reverse_adjacency import ReverseGraph

Graph = Dict[str, List[List[str]]]
ContextEdge = Tuple[str, str, str]  # (source, relation, target)


def find_ancestor_edges(
    reverse_graph: ReverseGraph,
    start_node: str,
    k: int,
    forward_graph: Optional[Graph] = None,
    exclude_relation: Optional[str] = None,
) -> List[ContextEdge]:
    """Return up to ``k`` context edges around ``start_node``.

    Args:
        reverse_graph: target -> [(source, relation), ...]
        start_node: the branch source whose context we are gathering.
        k: maximum number of edges to return.
        forward_graph: source -> [[target, relation], ...] (the original graph).
            If provided, forward-sibling edges of ``start_node`` are gathered first.
        exclude_relation: relation name currently under clarification — skipped
            from the forward-sibling set so we never leak the ambiguous fact.
    """
    if k <= 0:
        return []

    edges: List[ContextEdge] = []
    seen: set = set()

    # 1. Forward siblings of the branch source.
    if forward_graph is not None:
        for edge in forward_graph.get(start_node, []):
            if len(edges) >= k:
                break
            if not isinstance(edge, list) or len(edge) < 2:
                continue
            target, relation = edge[0], edge[1]
            if exclude_relation is not None and relation == exclude_relation:
                continue
            key = (start_node, relation, target)
            if key in seen:
                continue
            seen.add(key)
            edges.append(key)

    # 2. Reverse ancestors (BFS up to k - len(edges) hops).
    if len(edges) < k:
        visited = {start_node}
        current = start_node
        while len(edges) < k:
            parents = reverse_graph.get(current, [])
            next_parent = None
            for source, relation in parents:
                if source not in visited:
                    next_parent = (source, relation)
                    break
            if next_parent is None:
                break
            source, relation = next_parent
            key = (source, relation, current)
            if key in seen:
                break
            seen.add(key)
            edges.append(key)
            visited.add(source)
            current = source

    return edges
