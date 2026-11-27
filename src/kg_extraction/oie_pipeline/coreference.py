"""
Step 0 — Coreference resolution.

Rewrites text so every pronoun / ambiguous reference is replaced with the actual
entity name BEFORE chunking and triple extraction:

    "I was afraid"     -> "Narrator was afraid"
    "He opened the jar" -> "Father opened the jar"
"""


class CoreferenceResolver:
    # NOTE: the prompt carries a single space on each blank separator line (kept from
    # the original notebook version, so it is byte-identical to the prompt our published
    # data was made with). We reproduce that EXACTLY via .replace() — done programmatically (not as literal trailing
    # spaces) so a "trim trailing whitespace on save" formatter can't silently revert it.
    COREF_PROMPT = ("""Rewrite the following text so that every pronoun and ambiguous reference is replaced with the actual entity name it refers to.

RULES:
1. Replace ALL pronouns (I, me, my, he, him, his, she, her, they, them, it, we, us) with the specific entity name.
2. If the text is in first person, replace "I/me/my" with "Narrator".
3. Keep the EXACT same meaning and sentence structure — only change pronouns to names.
4. Do NOT add, remove, or rephrase any facts.
5. Do NOT add explanations. Return ONLY the rewritten text.

EXAMPLE:
Original: "When I was little, my father was always there. He opened jars for us. I was afraid of other fathers but not him."
Rewritten: "When Narrator was little, Narrator's father was always there. Father opened jars for the family. Narrator was afraid of other fathers but not Father."

Now rewrite this text:

{text}

Rewritten text:""").replace("\n\n", "\n \n")

    def __init__(self, llm):
        self.llm = llm

    async def resolve(self, text: str) -> str:
        """
        Resolve coreferences in text. For short texts (<3000 chars),
        process in one call. For longer texts, split into sections.
        """
        if len(text) < 3000:
            return await self._resolve_chunk(text)

        # For longer texts, split at paragraph boundaries
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        chunks = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) < 2500:
                current += para + "\n\n"
            else:
                if current.strip():
                    chunks.append(current.strip())
                current = para + "\n\n"
        if current.strip():
            chunks.append(current.strip())

        resolved_parts = []
        for i, chunk in enumerate(chunks):
            print(f"    Resolving coref chunk {i+1}/{len(chunks)}...")
            resolved = await self._resolve_chunk(chunk)
            resolved_parts.append(resolved)

        return "\n\n".join(resolved_parts)

    async def _resolve_chunk(self, text: str) -> str:
        prompt = self.COREF_PROMPT.format(text=text)
        response = await self.llm.ainvoke(prompt)
        result = response.content.strip()

        print(f"    [COREF DEBUG] Result length: {len(result)} / Input length: {len(text)}")
        # Basic validation: result shouldn't be drastically
        # shorter or longer than input
        if len(result) < len(text) * 0.5 or len(result) > len(text) * 2.5:
            print("    ⚠️ Coref result looks suspicious, using original text")
            return text

        return result
