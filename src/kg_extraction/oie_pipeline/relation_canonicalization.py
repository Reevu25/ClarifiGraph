"""
Step 3 — Relation canonicalization (S-BERT candidates + batched LLM merge).

Finds relation-type pairs above an S-BERT cosine threshold, blocks negation/antonym
conflicts (e.g. AFRAID_OF vs NOT_AFRAID_OF), asks the LLM which remaining pairs are
semantically equivalent, and rewrites the losing relation type to the canonical one.
"""

import json
import re

import numpy as np

from .text_utils import _has_negation_conflict


class RelationCanonicalizerV3:
    _BATCH_PROMPT = """\
For each pair of relationship types below, decide if they are SEMANTICALLY EQUIVALENT \
and one can replace the other without losing meaning.

WRONG to merge: AFRAID_OF vs NOT_AFRAID_OF, BORN_IN vs DIED_IN, TRAVELED_TO vs TRAVELED_FROM
OK to merge: WENT_TO vs TRAVELED_TO, BUILT vs CONSTRUCTED

Pairs:
{pairs_block}

Return ONLY a JSON array, one object per pair, in the same order:
[{{"pair_id": 1, "should_merge": true, "canonical": "BEST_NAME", "reason": "one sentence"}}, ...]"""

    def __init__(self, llm, similarity_threshold=0.70, encoder=None,
                 embedding_model="all-MiniLM-L6-v2"):
        self.llm = llm
        self.threshold = similarity_threshold
        # Sentence-transformers model that embeds the names for the similarity check.
        # The pipeline passes its already-loaded model (EMBEDDING_MODEL in .env), so it is
        # loaded once; on its own, this class loads `embedding_model` on first use.
        self._encoder = encoder
        self.embedding_model = embedding_model

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model)
        return self._encoder

    async def canonicalize(self, driver):
        with driver.session() as session:
            result = session.run("""
                MATCH (s:`__Entity__`)-[r]->(t:`__Entity__`)
                WITH type(r) AS rel_type,
                     collect({source: s.name, target: t.name})[..3] AS examples
                RETURN rel_type, examples
            """)
            rel_context = {r["rel_type"]: r["examples"] for r in result}

        relations = list(rel_context.keys())
        print(f"    📊 Found {len(relations)} unique relation types")
        if len(relations) <= 1:
            return {"renamed": 0}

        encoder = self._get_encoder()
        human = [r.replace("_", " ").lower() for r in relations]
        embs = encoder.encode(human, normalize_embeddings=True)
        sim = np.dot(embs, embs.T)

        candidates = []
        for i in range(len(relations)):
            for j in range(i + 1, len(relations)):
                if sim[i][j] >= self.threshold:
                    candidates.append((relations[i], relations[j], float(sim[i][j])))
        candidates.sort(key=lambda x: x[2], reverse=True)
        print(f"    🔍 Found {len(candidates)} candidate pairs")

        renamed = 0
        already_renamed = set()

        # Pre-filter negation conflicts
        active = []
        for rel_a, rel_b, sim_score in candidates:
            if _has_negation_conflict(rel_a, rel_b):
                print(f"    🚫 BLOCKED: {rel_a} ↔ {rel_b} (negation conflict)")
                continue
            active.append((rel_a, rel_b, sim_score))

        if not active:
            return {"renamed": 0}

        # Process in chunks of 50 (guard for very large KGs)
        for chunk_start in range(0, len(active), 50):
            chunk = active[chunk_start:chunk_start + 50]

            lines = []
            for idx, (rel_a, rel_b, _) in enumerate(chunk, 1):
                ex_a = "; ".join(
                    f"({e['source']})-[{rel_a}]->({e['target']})"
                    for e in rel_context.get(rel_a, [])[:2]
                ) or "none"
                ex_b = "; ".join(
                    f"({e['source']})-[{rel_b}]->({e['target']})"
                    for e in rel_context.get(rel_b, [])[:2]
                ) or "none"
                lines.append(f"[{idx}] A: {rel_a} (examples: {ex_a})\n    B: {rel_b} (examples: {ex_b})")

            prompt = self._BATCH_PROMPT.format(pairs_block="\n".join(lines))
            print(f"    🤔 Batch verifying {len(chunk)} relation pairs...")
            resp = await self.llm.ainvoke(prompt)
            raw = resp.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

            try:
                decisions = json.loads(raw)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"    ⚠️ Batch parse failed: {e}. Skipping chunk.")
                continue

            for decision in decisions:
                try:
                    pair_idx = decision["pair_id"] - 1
                    rel_a, rel_b, _ = chunk[pair_idx]
                except (KeyError, IndexError):
                    continue

                if rel_a in already_renamed or rel_b in already_renamed:
                    continue

                if decision.get("should_merge", False):
                    canonical = decision.get("canonical", rel_a).upper().replace(" ", "_")
                    canonical = re.sub(r"[^A-Z0-9_]", "", canonical) or rel_a
                    print(f"    ✅ MERGE: {rel_a} + {rel_b} → {canonical} — {decision.get('reason', '')}")
                    for old in [rel_a, rel_b]:
                        if old != canonical:
                            with driver.session() as session:
                                session.run(
                                    f"MATCH (a:`__Entity__`)-[r:`{old}`]->(b:`__Entity__`) "
                                    f"MERGE (a)-[:`{canonical}`]->(b) DELETE r"
                                )
                            already_renamed.add(old)
                            renamed += 1
                else:
                    print(f"    ❌ KEEP: {rel_a} ≠ {rel_b} — {decision.get('reason', '')}")

        print(f"    ✅ Relation canonicalization: {renamed} renames")
        return {"renamed": renamed}
