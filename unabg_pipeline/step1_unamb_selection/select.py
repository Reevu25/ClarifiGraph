"""Step 1' — unambiguous candidate selection (pure algo, no LLM).

The mirror image of kg_pipeline's Step 1. That step
(`_find_ambiguous_relations`) flags a relation as *ambiguous* when it appears
under **more than one source node** — "what is the R?" then can't tell which
source is meant. We invert that signal to pick relations that yield an
**unambiguous** question, in two flavors:

* **intrinsic** — a relation with **exactly one source** *and* that source has a
  single target for it. "What is S's R?" has one answer, full stop. Gold A1 =
  unambiguous.
* **context-resolved** — a **multi-source** relation (structurally the ambiguous
  kind), but we nominate one source `S1` as the intended referent and let the
  prior turns pin it (Step 2'). Structurally it *looks* ambiguous; only context
  saves it — the adversarially-hard case for a judge. Gold A1 = unambiguous,
  A2 = yes.

A candidate is flavor-tagged and carries the competing subjects (for
context-resolved) so Step 2' can build the pinning prior turns and Step 3' can
validate genuine resolution.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set

Graph = Dict[str, List[List[str]]]


@dataclass
class Candidate:
    story_id: str
    relation: str
    flavor: str            # "intrinsic" | "context_resolved"
    subject: str           # the source whose R is asked about (S, or S1)
    target: str            # the object the answer resolves to
    competing_subjects: List[str] = field(default_factory=list)  # other sources of R (context only)


def sources_per_relation(graph: Graph) -> Dict[str, Set[str]]:
    """relation -> set of source nodes that emit it (mirrors Step 1's count)."""
    out: Dict[str, Set[str]] = {}
    for source, edges in graph.items():
        for edge in edges:
            if isinstance(edge, list) and len(edge) >= 2:
                out.setdefault(edge[1], set()).add(source)
    return out


def multi_source_relations(graph: Graph) -> Set[str]:
    """Relations under >1 source — the ambiguous set. Used both to build
    context-resolved candidates and to *prune* prior turns so filler facts never
    reintroduce an ambiguous relation."""
    return {rel for rel, srcs in sources_per_relation(graph).items() if len(srcs) > 1}


def _targets_for(graph: Graph, source: str, relation: str) -> List[str]:
    return [
        edge[0]
        for edge in graph.get(source, [])
        if isinstance(edge, list) and len(edge) >= 2 and edge[1] == relation
    ]


def select_candidates(
    story_id: str,
    graph: Graph,
    flavor: str = "both",
) -> List[Candidate]:
    """Return unambiguous candidates for one story.

    ``flavor`` in {"intrinsic", "context", "both"} restricts which pools are
    built. Deterministic order (sorted) so runs are reproducible.
    """
    spr = sources_per_relation(graph)
    candidates: List[Candidate] = []

    want_intrinsic = flavor in ("intrinsic", "both")
    want_context = flavor in ("context", "both")

    for relation in sorted(spr):
        sources = spr[relation]

        if len(sources) == 1 and want_intrinsic:
            (source,) = tuple(sources)
            targets = _targets_for(graph, source, relation)
            # Require a *single* target so "What is S's R?" is answer-unique.
            if len(targets) == 1:
                candidates.append(
                    Candidate(
                        story_id=story_id,
                        relation=relation,
                        flavor="intrinsic",
                        subject=source,
                        target=targets[0],
                    )
                )

        elif len(sources) > 1 and want_context:
            # Each source that has a single target for R can be the resolved
            # subject; the others are its competitors. Deterministic: pick the
            # alphabetically-first eligible source as S1.
            eligible = sorted(
                s for s in sources if len(_targets_for(graph, s, relation)) == 1
            )
            if len(eligible) >= 2:
                s1 = eligible[0]
                candidates.append(
                    Candidate(
                        story_id=story_id,
                        relation=relation,
                        flavor="context_resolved",
                        subject=s1,
                        target=_targets_for(graph, s1, relation)[0],
                        competing_subjects=[s for s in sorted(sources) if s != s1],
                    )
                )

    return candidates
