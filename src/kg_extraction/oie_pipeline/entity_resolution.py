"""
Step 2 — Entity resolution (S-BERT candidate generation + batched LLM merge).

Finds entity-name pairs above an S-BERT cosine threshold, asks the LLM (in batches)
which pairs refer to the SAME thing in the story, and merges the duplicates in Neo4j
(redirecting all in/out edges to the canonical node).
"""

import json
import re

import numpy as np


class EntityResolverV3:
    _BATCH_PROMPT = """\
Story:
{story}

For each pair below, decide if the two entity names refer to the EXACT SAME thing IN THIS STORY.
Use the story above as your primary reference — do not rely on general world knowledge alone.

NOT the same: "Buda" vs "Pest" (distinct places even if related), "shoulder" vs "head"
ARE the same: "MJ" vs "Mary Jane" (same character, different form), "Rudi" vs "Rudy" (spelling variant of the same person), \
"Rudy Saldia's shoulder" vs "Rudy Saldia's shoulders" (same body part, same person in this story)

Pairs:
{pairs_block}

Return ONLY a JSON array, one object per pair, in the same order:
[{{"pair_id": 1, "same_entity": true, "canonical": "BEST_NAME", "reason": "one sentence"}}, ...]"""

    def __init__(self, llm, similarity_threshold=0.72, encoder=None,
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

    async def resolve(self, driver, story_context=""):
        with driver.session() as session:
            result = session.run("""
                MATCH (e:`__Entity__`)
                OPTIONAL MATCH (e)-[r]-(other:`__Entity__`)
                WITH e.name AS name, elementId(e) AS eid,
                     collect(DISTINCT {rel: type(r), other: other.name})[..5] AS context
                RETURN name, eid, context
            """)
            entity_data = {r["name"]: {"entity_id": r["eid"], "context": r["context"]} for r in result}

        entities = list(entity_data.keys())
        print(f"    📊 Found {len(entities)} entities")
        if len(entities) <= 1:
            return {"merged": 0}

        encoder = self._get_encoder()
        embs = encoder.encode(entities, normalize_embeddings=True)
        sim = np.dot(embs, embs.T)

        candidates = []
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                if sim[i][j] >= self.threshold:
                    candidates.append((entities[i], entities[j], float(sim[i][j])))
        candidates.sort(key=lambda x: x[2], reverse=True)
        print(f"    🔍 Found {len(candidates)} candidate pairs")

        if not candidates:
            return {"merged": 0}

        merged = 0
        already_merged = set()

        # Process in chunks of 50
        for chunk_start in range(0, len(candidates), 50):
            chunk = candidates[chunk_start:chunk_start + 50]

            # Build numbered pairs, skipping already-merged ones
            active_chunk_indices = []
            lines = []
            idx = 1
            for i, (name_a, name_b, _) in enumerate(chunk):
                if name_a in already_merged or name_b in already_merged:
                    continue
                ctx_a = ", ".join(
                    f"{c.get('rel','?')}→{c.get('other','?')}"
                    for c in entity_data[name_a]["context"][:4]
                ) or "none"
                ctx_b = ", ".join(
                    f"{c.get('rel','?')}→{c.get('other','?')}"
                    for c in entity_data[name_b]["context"][:4]
                ) or "none"
                lines.append(
                    f'[{idx}] A: "{name_a}" (connections: {ctx_a})\n'
                    f'    B: "{name_b}" (connections: {ctx_b})'
                )
                active_chunk_indices.append(i)
                idx += 1

            if not lines:
                continue

            prompt = self._BATCH_PROMPT.format(
                story=story_context,
                pairs_block="\n".join(lines)
            )
            print(f"    🤔 Batch verifying {len(lines)} entity pairs...")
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
                    local_idx = decision["pair_id"] - 1
                    orig_idx = active_chunk_indices[local_idx]
                    name_a, name_b, _ = chunk[orig_idx]
                except (KeyError, IndexError):
                    continue

                if name_a in already_merged or name_b in already_merged:
                    continue

                if decision.get("same_entity", False):
                    canonical = decision.get("canonical", name_a).strip()
                    canonical_id = entity_data[name_a]["entity_id"]
                    dup_id = entity_data[name_b]["entity_id"]
                    if canonical.lower() == name_b.lower():
                        canonical_id = entity_data[name_b]["entity_id"]
                        dup_id = entity_data[name_a]["entity_id"]

                    print(f"    ✅ MERGE: '{name_a}' + '{name_b}' → '{canonical}' — {decision.get('reason', '')}")
                    with driver.session() as session:
                        for r in [rec.data() for rec in session.run(
                            "MATCH (d)-[r]->(t) WHERE elementId(d)=$did AND elementId(t)<>$cid "
                            "RETURN type(r) AS rt, elementId(t) AS tid",
                            did=dup_id, cid=canonical_id
                        )]:
                            session.run(
                                f"MATCH (d)-[r:`{r['rt']}`]->(t) WHERE elementId(d)=$did AND elementId(t)=$tid "
                                f"MATCH (c) WHERE elementId(c)=$cid MERGE (c)-[:`{r['rt']}`]->(t) DELETE r",
                                did=dup_id, tid=r["tid"], cid=canonical_id
                            )
                        for r in [rec.data() for rec in session.run(
                            "MATCH (s)-[r]->(d) WHERE elementId(d)=$did AND elementId(s)<>$cid "
                            "RETURN type(r) AS rt, elementId(s) AS sid",
                            did=dup_id, cid=canonical_id
                        )]:
                            session.run(
                                f"MATCH (s)-[r:`{r['rt']}`]->(d) WHERE elementId(d)=$did AND elementId(s)=$sid "
                                f"MATCH (c) WHERE elementId(c)=$cid MERGE (s)-[:`{r['rt']}`]->(c) DELETE r",
                                did=dup_id, sid=r["sid"], cid=canonical_id
                            )
                        session.run("MATCH (d) WHERE elementId(d)=$did DETACH DELETE d", did=dup_id)
                        session.run("MATCH (c) WHERE elementId(c)=$cid SET c.name=$n", cid=canonical_id, n=canonical)
                    already_merged.add(name_a if canonical.lower() != name_a.lower() else name_b)
                    merged += 1
                else:
                    print(f"    ❌ KEEP: '{name_a}' ≠ '{name_b}' — {decision.get('reason', '')}")

        print(f"    ✅ Entity resolution: {merged} merges")
        return {"merged": merged}
