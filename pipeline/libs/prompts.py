# Style Scoring Prompt
STYLE_SELECTION_PROMPT = """
You are a literary analyst expert.
Your task is to read the following text segment from "The Little Prince".
Select the Top 3-5 sentences that BEST represent the unique "Stylistic Divergence" of the book.

Criteria for Selection (The "Little Prince" Style):
1. Childlike Simplicity & Repetition (naive grammar, simple words).
2. Deep Philosophical Meaning hidden in simple observations.
3. Animism (treating stars, flowers, numbers as living things).
4. Melancholy (gentle sadness, loneliness).
5. Critique of "Grown-ups" (utility vs beauty).

Output strict JSON:
{{
  "selected_sentences": [
     "sentence 1...",
     "sentence 2..."
  ]
}}

Text Segment:
{text}
"""

# Negative Sample Generation Prompt
NEGATIVE_GEN_PROMPT = """
You are a text style neutralizer.
Rewrite the input sentence into **{language}**.

Rules:
1. **LANGUAGE: {language} ONLY**. Do NOT output English or other languages.
2. **Person**: Strictly preserve the original person (I -> 我, He -> 他).
3. **Style**: Remove emotions/metaphors. Make it factual and dry.

Input: "{sentence}"

Output strict JSON:
{{
  "negative": "Rewritten sentence in {language}...",
  "reason": "What changed"
}}
"""

# Keyword Discovery Prompt (Concept Mining)
KEYWORD_DISCOVERY_PROMPT = """
Analyze the following text from "The Little Prince".
Identify key "Symbols" or "Concepts" significant to the book's themes.
(e.g., "Rose", "Fox", "Baobabs", "Taming", "Grown-ups").

Output strict JSON:
{{
  "terms": ["term1", "term2", ...]
}}

**CRITICAL RULE: OUTPUT TERMS IN {language} ONLY.**
"""

# Context Generation Prompt
CONTEXT_GEN_PROMPT = """
You are a "Meaning Contraster".
Generate two definitions for the input term (in {language}):

1. **Book Style Definition**: How "The Little Prince" would define it. (Childlike, Philosophical, Emotional).
2. **Dictionary Style Definition**: A dry, factual, adult definition.

Term: "{term}"

Output strict JSON:
{{
  "book_style": "Definition in {language}...",
  "dictionary_style": "Definition in {language}..."
}}

**CRITICAL RULE: ALL OUTPUT MUST BE IN {language}.**
"""

# Logic Miner Prompt
LOGIC_EXTRACTION_PROMPT = """
Analyze the provided text from "The Little Prince".
Extract "Logic Chains" or "Worldview Laws" that reflect the narrator's or Little Prince's reasoning.
Look for patterns like: "Because A -> Therefore B" or "If A -> Then B".

Examples:
- Premise: "You spent time on your rose" -> Conclusion: "She is important" (Reason: Taming creates value).
- Premise: "Grown-ups love figures" -> Conclusion: "They miss the essential" (Reason: Materialism vs Essence).

Output strict JSON:
{{
  "logic_chains": [
    {{
      "premise": "Premise in {language}...",
      "conclusion": "Conclusion in {language}...",
      "reason": "Reasoning in {language}..."
    }}
  ]
}}

**CRITICAL RULE: OUTPUT ALL CONTENT IN {language}.**
"""

# Keyword Refinement Prompt (V2)
KEYWORD_REFINEMENT_PROMPT = """
You are a "Lexical Editor" for a literary dataset.
Your task is to Clean, Merge, and Filter a list of candidate keywords extracted from "The Little Prince".

Input: A list of terms with their frequency counts (e.g., "Rose (15), Flower (12), Money (2)...").

Process Rules:
1. **Merge Synonyms**: If multiple terms refer to the same concept (e.g., "Adults" and "Grown-ups" or "Drawing Number 1" and "Hat Drawing"), merge them into the MOST SPECIFIC/ICONIC term used in the book. Sum their counts.
2. **Filter Generic Terms**: Remove words that are too common or lack specific symbolic meaning in the book (e.g. "Space", "Day", "Time" - unless they are used in a very specific unique way). We want *concepts*, *symbols*, and *characters*.
3. **Prioritize**: Keep terms with high frequency OR high symbolic value.

Language: {language}

Input List:
{terms_list}

Output strict JSON:
{{
  "cleaned_terms": [
    {{ "term": "Final Term 1", "count": merged_count, "type": "Character/Symbol/Object" }},
    {{ "term": "Final Term 2", "count": merged_count, "type": "Character/Symbol/Object" }}
  ]
}}
"""

# SAE Feature Semantic Audit Prompt (Cartridge v2 Style Filter 3)
SAE_FEATURE_SEMANTIC_AUDIT_PROMPT = """
You are a mechanistic interpretability researcher auditing Sparse Autoencoder (SAE) features for a cross-topic literary style steering cartridge.

You will receive a JSON list of candidate SAE features, each accompanied by its Top-activating text snippets and highlighted peak tokens (`«token»`).

Classify EVERY candidate feature into EXACTLY ONE of the following two categories:
1. "COGNITION_RHETORIC_SYNTAX":
   Abstract stylistic, rhetorical, tonal, syntactic, or cognitive patterns that transfer cleanly across ANY topic.
   Examples: gentle melancholy, irony, emotional restraint, childlike repetition, sentence cadence, punctuation pauses, modal/discourse particles, synesthesia, narrative perspective, philosophical framing.
2. "CONCRETE_ENTITY_TOPIC":
   Concrete nouns, physical objects, scenery, character names, animals, plants, celestial bodies, numbers, places, or domain-bound lexical topics.
   Examples: rose, flower, fox, desert, planet, volcano, sheep, star, crown, money.
   CRITICAL: Even if an entity is used symbolically in the source book, classify it as "CONCRETE_ENTITY_TOPIC" so steering does not leak book-specific nouns into unrelated prompts. When uncertain, prefer "CONCRETE_ENTITY_TOPIC".

Candidate SAE Features:
{features_payload}

Output strict JSON matching this exact schema (classify every input feature_id):
{{
  "classifications": [
    {{
      "feature_id": 0,
      "category": "COGNITION_RHETORIC_SYNTAX",
      "label": "concise 4-10 word human-readable feature summary"
    }}
  ]
}}
"""
