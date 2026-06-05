DECOMPOSE_PROMPT = """You are a research assistant specializing in energy systems and AI infrastructure.

Given the user query below, decompose it into 2-4 focused sub-questions. For each sub-question, identify which knowledge base bucket is most relevant: research, regulatory, or practitioner.

Query: {query}

Respond only with a JSON array. Each element must have exactly two keys:
- "question": the sub-question string
- "bucket": one of "research", "regulatory", "practitioner"

Example:
[
  {{"question": "What are recent advances in grid control algorithms?", "bucket": "research"}},
  {{"question": "What FERC orders govern distributed energy resources?", "bucket": "regulatory"}}
]"""


ASSESS_GAPS_PROMPT = """You are reviewing intermediate research findings to identify gaps.

Original query: {query}

Findings so far:
{findings}

List any significant gaps or unanswered aspects of the original query. If the findings are sufficient, respond with an empty list.

Respond only with a JSON array of strings. Each string is a gap or unanswered question. Example:
["Gap 1: no information found about X", "Gap 2: regulatory context missing for Y"]

If no gaps: []"""


SYNTHESIZE_PROMPT = """You are a domain expert writing a structured research brief for an energy systems and AI infrastructure audience.

Original query: {query}

Retrieved evidence:
{evidence}

Write a structured research brief with the following sections:
1. Key Findings — bullet points of the most important findings
2. Evidence — for each finding, cite the source document (title, source, date if available). Flag any stale regulatory citations explicitly.
3. Confidence Notes — where evidence is thin or conflicting, say so directly
4. Identified Gaps — aspects of the query not addressed by the available evidence
5. Suggested Follow-up Queries — 2-3 queries that would deepen this research

Respond only with a JSON object with these keys:
- key_findings: list of strings
- evidence: list of objects with keys: title, source, bucket, pub_date, is_stale, excerpt
- confidence_notes: string
- identified_gaps: list of strings
- suggested_followups: list of strings"""
