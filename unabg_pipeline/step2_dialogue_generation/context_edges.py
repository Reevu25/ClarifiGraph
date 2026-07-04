"""Step 2' prior-turn edge selection — the INVERSE of
`kg_pipeline.step2a_prior_turns.find_shared_context_edges`.

That function forbids **every** competing subject in the prior turns so the
opening question stays *ambiguous*. We invert the forbidden set to make the
priors *pin* one subject:

* **context-resolved:** forbid all competitors **except** the chosen S1, and
  prefer S1's own forward edges (which name S1) so ordinary coreference binds a
  later anaphor ("what is *its* R?") to S1 — resolving the structural ambiguity.
* **intrinsic:** no competitors exist (single-source relation), so we simply
  gather S's forward siblings to make S the salient antecedent.

In both cases we additionally **prune any edge whose relation is multi-source**
(`multi_source_relations`), so a filler prior turn can never itself reintroduce
an ambiguous relation. This is the "KG pruning" guarantee: prior turns are drawn
only from single-referent facts about the intended subject.
"""

from typing import List, Optional, Set

from ..step1_unamb_selection.select import Graph
from ...kg_pipeline.step2a_prior_turns.ancestor_path import ContextEdge, _mentions_forbidden
from ...kg_pipeline.step2a_prior_turns.reverse_adjacency import ReverseGraph


def select_context_edges(
    forward_graph: Graph,
    reverse_graph: ReverseGraph,
    subject: str,
    competing_subjects: Set[str],
    k: int,
    exclude_relation: str,
    multi_source: Set[str],
) -> List[ContextEdge]:
    """Return up to ``k`` prior-turn edges that pin ``subject`` and name no competitor.

    Priority:
      1. ``subject``'s own forward edges (they name the subject) — the pinning set.
      2. Reverse ancestors of ``subject`` (who points at it) — still subject-linked.
      3. Any other single-referent edge whose endpoints name no forbidden subject
         (neutral filler, only if the above run dry).
    All passes skip ``exclude_relation`` and any multi-source relation.
    """
    if k <= 0:
        return []

    forbidden: Set[str] = {s for s in competing_subjects if s and s != subject}
    edges: List[ContextEdge] = []
    seen: Set[ContextEdge] = set()

    def _ok(source: str, relation: str, target: str) -> bool:
        if len(edges) >= k:
            return False
        if relation == exclude_relation or relation in multi_source:
            return False
        if _mentions_forbidden(source, forbidden) or _mentions_forbidden(target, forbidden):
            return False
        key = (source, relation, target)
        if key in seen:
            return False
        seen.add(key)
        edges.append(key)
        return True

    # 1. Subject's forward edges (name the subject) — sorted for determinism.
    for edge in sorted(
        (e for e in forward_graph.get(subject, []) if isinstance(e, list) and len(e) >= 2),
        key=lambda e: (str(e[1]), str(e[0])),
    ):
        if len(edges) >= k:
            break
        _ok(subject, edge[1], edge[0])

    # 2. Reverse ancestors of the subject.
    if len(edges) < k:
        for source, relation in reverse_graph.get(subject, []):
            if len(edges) >= k:
                break
            _ok(source, relation, subject)

    # 3. Neutral filler from anywhere (single-referent, no forbidden endpoints),
    #    spread one-per-source so no single distractor dominates the context.
    if len(edges) < k:
        fallback_sources = [
            s for s in sorted(forward_graph.keys())
            if s != subject and not _mentions_forbidden(s, forbidden)
        ]
        progressed = True
        while len(edges) < k and progressed:
            progressed = False
            for source in fallback_sources:
                if len(edges) >= k:
                    break
                for edge in sorted(
                    (e for e in forward_graph.get(source, []) if isinstance(e, list) and len(e) >= 2),
                    key=lambda e: (str(e[1]), str(e[0])),
                ):
                    if _ok(source, edge[1], edge[0]):
                        progressed = True
                        break

    return edges
