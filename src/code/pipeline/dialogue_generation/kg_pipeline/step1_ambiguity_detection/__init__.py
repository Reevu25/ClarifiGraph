"""Step 1: Ambiguity detection from knowledge graph.

Splits graph into connected components, identifies ambiguous relations,
and builds recursive clarification trees.
"""

from .algo import process_story
from .component_extractor import split_into_components
from .is_parent import isParentToReleationName
from .clarify_all_ambiguity import clarifyAmbiguity2
