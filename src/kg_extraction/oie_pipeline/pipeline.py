"""
Orchestration — CoQAHybridPipeline.

Wires the four steps together over a Neo4j graph and returns an adjacency list
per story:

    0. Coreference resolution      [toggle: run_coref]
    1. Triple extraction           (always runs)
    2. Entity resolution           [toggle: run_entity_resolution]
    3. Relation canonicalization   [toggle: run_relation_canonicalization]
    4. Adjacency-list export

A SINGLE OpenRouter model (self.llm) is shared by every step. The notebook's
"canonical labeling" step has been removed entirely.
"""

from collections import defaultdict

from neo4j import GraphDatabase

from . import config
from .coreference import CoreferenceResolver
from .embeddings import LocalEmbeddings
from .entity_resolution import EntityResolverV3
from .llm import OpenRouterLLM
from .relation_canonicalization import RelationCanonicalizerV3
from .triple_extraction import DirectOIEExtractor


class CoQAHybridPipeline:
    def __init__(
        self,
        uri,
        user,
        password,
        model_name=None,
        free=None,
        entity_sim_threshold=None,
        relation_sim_threshold=None,
        embedding_model=None,
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

        model_name = model_name or config.MODEL
        free = config.FREE if free is None else free
        entity_sim_threshold = entity_sim_threshold or config.ENTITY_SIM_THRESHOLD
        relation_sim_threshold = relation_sim_threshold or config.RELATION_SIM_THRESHOLD
        embedding_model = embedding_model or config.EMBEDDING_MODEL

        # Single LLM shared across ALL steps (coref, extraction, resolution, canonicalization)
        self.llm = OpenRouterLLM(
            model_name=model_name,
            api_key=config.OPENROUTER_API_KEY,
            free=free,
        )

        # Step 0: Coreference resolver
        self.coref_resolver = CoreferenceResolver(llm=self.llm)

        # Step 1: Triple extractor
        self.extractor = DirectOIEExtractor(
            llm=self.llm,
            chunk_size=1200,
            chunk_overlap=100,
        )

        # Embeddings (local S-BERT, EMBEDDING_MODEL): loaded once, shared by Steps 2 and 3
        # to find merge candidates by name similarity.
        self.embedder = LocalEmbeddings(embedding_model)

        # Step 2: Entity resolver
        self.entity_resolver = EntityResolverV3(
            llm=self.llm,
            similarity_threshold=entity_sim_threshold,
            encoder=self.embedder.model,
        )

        # Step 3: Relation canonicalizer
        self.relation_canonicalizer = RelationCanonicalizerV3(
            llm=self.llm,
            similarity_threshold=relation_sim_threshold,
            encoder=self.embedder.model,
        )

    def clear_database(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def verify_connection(self):
        try:
            self.driver.verify_connectivity()
            print("✅ Connected to Neo4j Aura.")
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False

    def format_adjacency_list(self, records):
        adj = defaultdict(list)
        for r in records:
            adj[r['source']].append([r['target'], r['relation']])
        return dict(adj)

    async def process_story(
        self,
        text,
        run_coref=True,
        run_entity_resolution=True,
        run_relation_canonicalization=True,
    ):
        """
        FULL PIPELINE:
        0. Coreference resolution      [toggle: run_coref]
        1. Triple extraction           (always runs)
        2. Entity resolution           [toggle: run_entity_resolution]
        3. Relation canonicalization   [toggle: run_relation_canonicalization]
        4. Adjacency list
        """
        self.clear_database()

        # ── Step 0: Coreference Resolution ──
        if run_coref:
            print("  🔗 Step 0: Resolving coreferences...")
            resolved_text = await self.coref_resolver.resolve(text)
            print(f"    Original: {len(text)} chars → Resolved: {len(resolved_text)} chars")
        else:
            print("  ⏭️ Step 0: Coreference resolution skipped")
            resolved_text = text

        # ── Step 1: Extract triples (from resolved text) ──
        print("  📦 Step 1: Extracting triples...")
        triples = await self.extractor.extract_all(resolved_text)
        if not triples:
            print("  ⚠️ No triples extracted!")
            return {}
        print(f"  💾 Writing {len(triples)} triples to Neo4j...")
        self.extractor.write_to_neo4j(self.driver, triples)

        # ── Step 2: Entity resolution ──
        if run_entity_resolution:
            print("  🔄 Step 2: Resolving duplicate entities...")
            try:
                await self.entity_resolver.resolve(self.driver, story_context=text)
            except Exception as e:
                print(f"  ⚠️ Entity resolution skipped: {e}")
        else:
            print("  ⏭️ Step 2: Entity resolution skipped")

        # ── Step 3: Relation canonicalization ──
        if run_relation_canonicalization:
            print("  🔗 Step 3: Canonicalizing relations...")
            try:
                await self.relation_canonicalizer.canonicalize(self.driver)
            except Exception as e:
                print(f"  ⚠️ Relation canonicalization skipped: {e}")
        else:
            print("  ⏭️ Step 3: Relation canonicalization skipped")

        # ── Step 4: Adjacency list (entity names as ids; no canonical labeling) ──
        with self.driver.session() as session:
            records = [r.data() for r in session.run("""
                MATCH (s:`__Entity__`)-[r]->(t:`__Entity__`)
                RETURN s.name AS source, type(r) AS relation, t.name AS target
            """)]

        adj = self.format_adjacency_list(records)
        print(f"  ✅ Done! {len(records)} edges, {len(adj)} source nodes")
        return adj

    def close(self):
        self.driver.close()
