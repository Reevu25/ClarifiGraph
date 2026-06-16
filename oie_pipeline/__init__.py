"""
oie_pipeline — modular Open Information Extraction -> Knowledge Graph pipeline.

Ported from New_OIE.ipynb. Each pipeline step lives in its own module:

    0. coreference.CoreferenceResolver        — pronoun -> entity rewriting
    1. triple_extraction.DirectOIEExtractor    — (subject, predicate, object) triples
    2. entity_resolution.EntityResolverV3      — merge duplicate entities
    3. relation_canonicalization.RelationCanonicalizerV3 — merge equivalent relations

The CoQAHybridPipeline (pipeline.py) wires these together over a Neo4j graph and
exports an adjacency list per story. (The notebook's "canonical labeling" step has
been removed.)
"""

from .pipeline import CoQAHybridPipeline

__all__ = ["CoQAHybridPipeline"]
