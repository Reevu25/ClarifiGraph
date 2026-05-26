"""
Step 2a — prior-turn generation.

Walks the KG backwards from each ambiguous node to build K unambiguous
Q/A turns of dialogue context that precede the ambiguous turn (matching
Abg-CoQA's mid-dialogue ambiguity protocol).

Public entry point: :func:`generate_prior_turns_for_relation`.
"""

from .reverse_adjacency import build_reverse_graph
from .ancestor_path import find_ancestor_edges
from .prior_turns import generate_prior_turns_for_relation

__all__ = [
    "build_reverse_graph",
    "find_ancestor_edges",
    "generate_prior_turns_for_relation",
]
