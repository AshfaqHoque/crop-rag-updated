PROMPT = """
Split the following agricultural knowledge into exactly two semantically coherent chunks.

Rules:
- Preserve all information exactly.
- Do not summarize.
- Do not rewrite.
- Do not add or remove information.
- Split only at a natural semantic boundary.
- Keep related information together.

You MUST return ONLY a valid JSON object with a single key "chunks" containing a list of 2 strings:
     {{"chunks": ["chunk 1 text", "chunk 2 text"]}}

Text:
{text}
"""