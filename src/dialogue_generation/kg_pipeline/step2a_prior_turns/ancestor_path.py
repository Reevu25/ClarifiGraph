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

import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .reverse_adjacency import ReverseGraph

Graph = Dict[str, List[List[str]]]
ContextEdge = Tuple[str, str, str]  # (source, relation, target)


def _mentions_forbidden(text: str, forbidden: Set[str]) -> bool:
    """True if ``text`` contains any forbidden subject as a word-boundary match.

    Mirrors ``_prior_turns_name_subject`` in the orchestrator. An edge whose
    endpoint merely *contains* a competing subject — e.g. node
    ``"Albert Einstein's Parents"`` contains subject ``"Albert Einstein"`` — would,
    once narrated by the LLM, leak that name and trip the downstream name-leak
    guard, wasting the K budget and degrading the relation to K=0. Rejecting such
    edges here lets the selector skip straight to genuinely neutral facts (e.g.
    Beethoven / Edison edges) instead of dead-ending on a leaky possessive node.

    Plain ``in forbidden`` (exact match) would miss these possessive forms; this
    word-boundary substring test catches them while not matching across word
    boundaries (subject "Al" does not match inside "also").
    """
    if not isinstance(text, str) or not text:
        return False
    low = text.lower()
    for subject in forbidden:
        if subject and re.search(r"\b" + re.escape(subject.lower()) + r"\b", low):
            return True
    return False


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


def _all_ancestors(reverse_graph: ReverseGraph, node: str) -> Set[str]:
    """Every node that can reach ``node`` via reverse edges (excludes ``node``)."""
    seen: Set[str] = set()
    stack: List[str] = [node]
    while stack:
        current = stack.pop()
        for source, _relation in reverse_graph.get(current, []):
            if source not in seen and source != node:
                seen.add(source)
                stack.append(source)
    return seen


def find_shared_context_edges(
    forward_graph: Graph,
    reverse_graph: ReverseGraph,
    competing_subjects: Iterable[str],
    k: int,
    exclude_relation: Optional[str] = None,
) -> List[ContextEdge]:
    """Return up to ``k`` *branch-independent* context edges for an ambiguity.

    Unlike :func:`find_ancestor_edges` — which gathers context around a single
    branch source and therefore leaks the disambiguating entity into the prior
    turns — this collects context that is common to (or at least neutral across)
    **all** competing branches, so the opening ambiguous question stays ambiguous
    with respect to the prior turns.

    An edge is *admissible* only if **neither endpoint names a competing subject**
    (a branch key the clarification distinguishes between, matched as a
    word-boundary substring so possessive forms like "Albert Einstein's Parents"
    are excluded too) and its relation is not ``exclude_relation``. Naming any
    competing subject in a prior turn would let "the comedian" corefer to exactly
    one of them, collapsing the ambiguity.

    Edges are gathered in deterministic priority order:

    1. **Above the fork** — forward edges emitted by the *shared ancestors of all
       competing subjects* (nodes that can reach every branch). Mentioning a
       shared ancestor cannot pick a branch, so these are the most coherent
       neutral context.
    2. **Anywhere else** — any other admissible graph edge, **spread across
       distinct source entities** (one edge per source per pass). Prior turns need
       not be linked to the ambiguity node, so when shared ancestors run dry we
       fall back to unrelated-but-neutral facts rather than fabricate leaky
       context. Spreading matters: piling all K facts onto a single sibling entity
       (e.g. the alphabetically-first film "50/50") makes that entity the dominant
       antecedent that the opening question's demonstrative ("that film") binds to,
       collapsing the ambiguity. One fact each from two unrelated entities denies
       any single distractor that salience.

    Returns at most ``k`` edges; may return fewer (or none), in which case the
    caller should degrade to K=0 for this relation.
    """
    if k <= 0:
        return []

    forbidden: Set[str] = {s for s in competing_subjects if isinstance(s, str)}

    edges: List[ContextEdge] = []
    seen: Set[ContextEdge] = set()

    def _admit(source: str, relation: str, target: str) -> bool:
        if len(edges) >= k:
            return False
        if _mentions_forbidden(source, forbidden) or _mentions_forbidden(target, forbidden):
            return False
        if exclude_relation is not None and relation == exclude_relation:
            return False
        key = (source, relation, target)
        if key in seen:
            return False
        seen.add(key)
        edges.append(key)
        return True

    def _emit_forward(node: str) -> None:
        for edge in sorted(
            (e for e in forward_graph.get(node, []) if isinstance(e, list) and len(e) >= 2),
            key=lambda e: (str(e[1]), str(e[0])),
        ):
            if len(edges) >= k:
                return
            _admit(node, edge[1], edge[0])

    def _emit_one_forward(node: str) -> bool:
        """Admit at most ONE not-yet-seen forward edge from ``node``. Returns
        whether an edge was added — drives the round-robin spread in phase 2."""
        for edge in sorted(
            (e for e in forward_graph.get(node, []) if isinstance(e, list) and len(e) >= 2),
            key=lambda e: (str(e[1]), str(e[0])),
        ):
            if len(edges) >= k:
                return False
            if _admit(node, edge[1], edge[0]):
                return True
        return False

    # 1. Shared ancestors of every competing subject (the "above the fork" set).
    ancestor_sets = [
        _all_ancestors(reverse_graph, subject)
        for subject in forbidden
        if subject in forward_graph or subject in reverse_graph
    ]
    if ancestor_sets:
        shared = set.intersection(*ancestor_sets) if len(ancestor_sets) > 1 else ancestor_sets[0]
        shared -= forbidden
        for node in sorted(shared):
            if len(edges) >= k:
                break
            _emit_forward(node)

    # 2. Fallback — any other admissible edge (prior turns may be unlinked),
    #    spread one-per-source across distinct entities so no single sibling
    #    distractor dominates. Multiple passes pick up a second edge from an
    #    entity only after every other entity has contributed one.
    if len(edges) < k:
        fallback_sources = [
            s for s in sorted(forward_graph.keys()) if not _mentions_forbidden(s, forbidden)
        ]
        progressed = True
        while len(edges) < k and progressed:
            progressed = False
            for source in fallback_sources:
                if len(edges) >= k:
                    break
                if _emit_one_forward(source):
                    progressed = True

    return edges
