"""
Backward-compatibility shim for the old static parent map.

The new Step 1 recursion computes reachability dynamically and ignores
the old precomputed parent map. This file remains only so legacy imports
and call signatures continue to work.
"""

from typing import Dict, List


class _AlwaysTrueDict(dict):
    """Mimic the old parent map by returning 1 for any queried node."""

    def __getitem__(self, key):
        return 1

    def get(self, key, default=None):
        return 1


def isParentToReleationName(
    graph: Dict[str, List[List[str]]],
    relation: str,
) -> _AlwaysTrueDict:
    """Return a sentinel map for backward compatibility."""
    return _AlwaysTrueDict()
