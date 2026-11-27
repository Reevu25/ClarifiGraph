"""
Step 1 — Triple extraction (Direct OIE).

Chunks the (coref-resolved) text, asks the LLM for (subject, predicate, object)
triples per chunk, cleans/dedups them, and writes them to Neo4j as
(:`__Entity__`)-[:PREDICATE]->(:`__Entity__`) edges.
"""

import json
import re

from .text_utils import ENTITY_BLACKLIST


def clean_and_dedup_triples(triples):
    cleaned = []
    for t in triples:
        subj = t["subject"].strip()
        pred = t["predicate"].strip()
        obj = t["object"].strip()

        # Normalize pronouns (backup — coref should handle this)
        if subj.lower() in ("i", "me", "myself"):
            subj = "Narrator"
        if obj.lower() in ("i", "me", "myself"):
            obj = "Narrator"

        if subj.lower() in ENTITY_BLACKLIST:
            continue
        if obj.lower() in ENTITY_BLACKLIST:
            continue
        if subj.isdigit() or obj.isdigit():
            continue
        if subj.lower() == obj.lower():
            continue

        cleaned.append({"subject": subj, "predicate": pred, "object": obj})

    # Remove exact duplicates
    final_seen = set()
    final = []
    for t in cleaned:
        key = (t["subject"].lower(), t["predicate"], t["object"].lower())
        if key not in final_seen:
            final_seen.add(key)
            final.append(t)

    removed = len(triples) - len(final)
    if removed > 0:
        print(f"    🧹 Cleaned: {len(triples)} → {len(final)} triples (removed {removed})")
    return final


class DirectOIEExtractor:
    # NOTE: the prompt carries a single space on each blank separator line (kept from
    # the original notebook version), EXCEPT the one blank line before "EXAMPLES:" which is
    # truly empty. We reproduce that EXACTLY via .replace() so the prompt is byte-identical
    # to the one our published data was made with — done programmatically (not as literal trailing spaces) so a
    # "trim trailing whitespace on save" formatter can't silently revert it.
    EXTRACTION_PROMPT = ("""You are an expert at extracting knowledge from text as structured triples.

Given a text passage, extract ALL meaningful factual relationships as (subject, predicate, object) triples.

RULES:
1. Each triple has exactly three parts: subject, predicate, object.
2. Subject and Object are ENTITIES: people, places, things, concepts, events.
3. Predicate is a RELATIONSHIP: a concise verb phrase (1-3 words) in UPPER_SNAKE_CASE.
4. Predicates must be SPECIFIC and DESCRIPTIVE:
   GOOD: BORN_IN, COMMANDS_ARMY, SECRETLY_LOVES, FLED_FROM, CAUSED_BY
   BAD:  RELATED_TO, HAS, KNOWS, INVOLVES, IS, ASSOCIATED_WITH
5. Extract EVERY fact. Be thorough — aim for 10-30 triples per passage.
6. Entity names must be consistent across triples.
7. Do NOT invent facts not stated or strongly implied.
8. Return ONLY a valid JSON array. No explanation, no markdown.
9. DIRECTION: Subject must be the AGENT performing the action.
   CORRECT: {{"subject": "Father", "predicate": "OPENED", "object": "Pickle Jar"}}
   WRONG:   {{"subject": "Pickle Jar", "predicate": "OPENED", "object": "Father"}}
   Each fact should appear ONLY ONCE. Do NOT output the same fact in both directions.
10. Do NOT use pronouns as entity names. Use the actual name (e.g., "Father" not "he").
11. Do NOT extract quantifiers/placeholders as entities (anything, everyone, none, lot).
12. Keep compound nouns together: "Report Cards" not "Report" + "Cards".
13. [NEW] PREDICATE LENGTH: Predicates must be 1-3 words maximum.
    WRONG: HAD_TASKS_WHEN_NARRATOR_PLAYED_HOUSE (too long, contains context)
    CORRECT: HAD_TASKS
    Do NOT embed entity names, conditions, or temporal context inside predicates.
    The WHO/WHAT/WHEN goes in subject and object, the predicate is ONLY the verb.

EXAMPLES:
Text: "Marie Curie was born in Warsaw in 1867. Marie Curie moved to Paris to study physics."
Output:
[
  {{"subject": "Marie Curie", "predicate": "BORN_IN", "object": "Warsaw"}},
  {{"subject": "Marie Curie", "predicate": "BORN_IN_YEAR", "object": "1867"}},
  {{"subject": "Marie Curie", "predicate": "RELOCATED_TO", "object": "Paris"}},
  {{"subject": "Marie Curie", "predicate": "STUDIED", "object": "Physics"}}
]

Now extract triples from this text:

{text}

Return ONLY the JSON array:""").replace("\n\n", "\n \n").replace("the verb.\n \nEXAMPLES:", "the verb.\n\nEXAMPLES:")

    def __init__(self, llm, chunk_size=1200, chunk_overlap=100):
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _chunk_text(self, text):
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                for sep in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > self.chunk_size * 0.5:
                        end = start + last_sep + len(sep)
                        break
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap
        return chunks

    async def extract_triples_from_chunk(self, chunk):
        prompt = self.EXTRACTION_PROMPT.format(text=chunk)
        response = await self.llm.ainvoke(prompt)
        content = response.content.strip()
        try:
            triples = json.loads(content)
            if isinstance(triples, list):
                valid = []
                for t in triples:
                    if (isinstance(t, dict) and
                            "subject" in t and "predicate" in t and "object" in t and
                            t["subject"] and t["predicate"] and t["object"]):
                        pred = t["predicate"].upper().replace(" ", "_")
                        pred = re.sub(r"[^A-Z0-9_]", "", pred)
                        valid.append({
                            "subject": str(t["subject"]).strip().replace("_", " "),
                            "predicate": pred,
                            "object": str(t["object"]).strip().replace("_", " "),
                        })
                return valid
        except (json.JSONDecodeError, TypeError) as e:
            print(f"    ⚠️ Parse error: {e}")
        return []

    async def extract_all(self, text):
        chunks = self._chunk_text(text)
        print(f"    📄 Split into {len(chunks)} chunks")
        all_triples = []
        for i, chunk in enumerate(chunks):
            print(f"    🔍 Extracting chunk {i+1}/{len(chunks)}...")
            triples = await self.extract_triples_from_chunk(chunk)
            all_triples.extend(triples)
            print(f"      Found {len(triples)} triples")
        cleaned = clean_and_dedup_triples(all_triples)
        print(f"    📊 Final: {len(cleaned)} clean triples")
        return cleaned

    def write_to_neo4j(self, driver, triples):
        with driver.session() as session:
            for t in triples:
                session.run(f"""
                    MERGE (s:`__Entity__` {{name: $subject}})
                    MERGE (o:`__Entity__` {{name: $object}})
                    MERGE (s)-[:`{t['predicate']}`]->(o)
                """, subject=t["subject"], object=t["object"])
