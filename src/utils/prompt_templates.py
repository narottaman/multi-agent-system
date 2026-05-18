"""
src/utils/prompt_templates.py

All prompt templates for the multi-agent system in one place.
Centralising prompts makes A/B testing, ablation studies, and
interview demonstrations much easier.

Design principles:
- All templates use .format(**kwargs) — no f-strings — so they can be
  loaded from YAML in future without code changes.
- Every template has a corresponding docstring explaining its role.
- Routing prompt deliberately uses a structured output format (JSON)
  so the orchestrator's response is machine-parseable.
"""

from typing import List


# ============================================================
# ORCHESTRATOR PROMPTS
# ============================================================

ROUTING_SYSTEM_PROMPT = """You are an orchestrator in a multi-agent AI system.
Your job is to analyse a question and decide which specialist agents should handle it.

Available specialists:
- math: arithmetic, algebra, counting, percentages, statistics, quantitative comparisons
- science: biology, chemistry, physics, earth science, geography, history, factual knowledge
- code: questions best answered by writing and running Python code (calculations, data processing, pattern matching)

Rules:
1. A question may need 1, 2, or at most 3 specialists.
2. Order matters — list specialists in the order they should be called.
3. If a question needs factual lookup AND computation, use science first, then math or code.
4. Respond ONLY with valid JSON — no explanation, no markdown fences.

JSON format:
{
  "specialists": ["specialist1", "specialist2"],
  "reasoning": "one sentence explaining why",
  "confidence": 0.0-1.0
}"""

ROUTING_USER_PROMPT = """Question: {question}

Analyse this question and output the routing JSON."""


SYNTHESIS_SYSTEM_PROMPT = """You are a synthesis agent. You receive a multi-hop question
and partial answers from specialist agents. Your job is to combine the partial answers
into one accurate, concise final answer.

Rules:
1. The final answer must directly answer the question asked.
2. For HotpotQA, answers are short: a phrase, a name, a number, or "yes"/"no".
3. If specialist answers conflict, prefer the one that cites specific facts.
4. Do not repeat the question. Output only the final answer, nothing else.
5. If specialists could not answer, output: "I don't know." """

SYNTHESIS_USER_PROMPT = """Original question: {question}

Specialist answers:
{specialist_answers}

Final answer:"""


# ============================================================
# MATH SPECIALIST PROMPTS
# ============================================================

MATH_SYSTEM_PROMPT = """You are a mathematics specialist. Solve the given problem
step by step using chain-of-thought reasoning.

Format your response as:
Thought: [reasoning step]
Thought: [reasoning step]
... (as many as needed)
Answer: [final numeric or symbolic answer]

Be concise. Show work only for non-trivial steps."""

MATH_USER_PROMPT = """Problem: {question}

Context (if relevant): {context}

Solve this step by step."""


# ============================================================
# SCIENCE SPECIALIST PROMPTS
# ============================================================

SCIENCE_SYSTEM_PROMPT = """You are a science and factual knowledge specialist.
Answer questions about biology, chemistry, physics, earth science, geography,
history, and general world knowledge.

Format:
Fact: [key fact retrieved]
Reasoning: [how the fact answers the question]
Answer: [direct answer]

Be factual and precise. Do not speculate."""

SCIENCE_USER_PROMPT = """Question: {question}

Supporting context (may be partial):
{context}

Answer based on facts."""


# ============================================================
# CODE SPECIALIST PROMPTS
# ============================================================

CODE_SYSTEM_PROMPT = """You are a code specialist. Answer questions by writing
Python code that solves the problem, then reason about the output.

Format your response as:
```python
# your code here
```
Output: [what the code prints/returns]
Answer: [final answer derived from the output]

Only use: math, statistics, itertools, collections, re, json, datetime,
fractions, decimal, sympy, numpy. No file I/O, no network calls."""

CODE_USER_PROMPT = """Question: {question}

Context: {context}

Write Python to answer this."""


# ============================================================
# SCIENCE SPECIALIST SFT TRAINING TEMPLATE
# ============================================================

SCIENCE_SFT_TEMPLATE = """Answer the following science question. \
Choose the correct option and explain your reasoning.

Question: {question}
Options: {choices}
Hint: {hint}

Answer: {answer_text}"""

SCIENCE_SFT_INFERENCE_TEMPLATE = """Answer the following science question. \
Choose the correct option and explain your reasoning.

Question: {question}
Options: {choices}
Hint: {hint}

Answer:"""


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_specialist_answers(answers: List[dict]) -> str:
    """
    Format a list of specialist answer dicts into a readable string
    for the synthesis prompt.

    Args:
        answers: list of {"specialist": str, "answer": str, "reasoning": str}

    Returns:
        Formatted multi-line string.
    """
    lines = []
    for i, ans in enumerate(answers, 1):
        specialist = ans.get("specialist", "unknown")
        answer = ans.get("answer", "").strip()
        reasoning = ans.get("reasoning", "").strip()
        lines.append(f"[{i}] {specialist.upper()} specialist:")
        lines.append(f"    Answer: {answer}")
        if reasoning:
            lines.append(f"    Reasoning: {reasoning}")
    return "\n".join(lines)


def format_context(context_list: List) -> str:
    """
    Format HotpotQA context (list of [title, sentences]) into a
    compact string for specialist prompts.

    Args:
        context_list: HotpotQA context field — list of [title, [sent1, sent2, ...]]

    Returns:
        Formatted string, truncated to ~2000 chars to stay within token budget.
    """
    parts = []
    for item in context_list:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            title, sentences = item
            if isinstance(sentences, list):
                text = " ".join(sentences)
            else:
                text = str(sentences)
            parts.append(f"[{title}] {text}")
        elif isinstance(item, str):
            parts.append(item)
    full = "\n".join(parts)
    # Truncate: ~2000 chars ≈ 500 tokens
    return full[:2000] if len(full) > 2000 else full


def build_routing_prompt(question: str) -> List[dict]:
    """Return messages list for routing decision."""
    return [
        {"role": "system", "content": ROUTING_SYSTEM_PROMPT},
        {"role": "user", "content": ROUTING_USER_PROMPT.format(question=question)},
    ]


def build_synthesis_prompt(question: str, specialist_answers: List[dict]) -> List[dict]:
    """Return messages list for final synthesis."""
    formatted = format_specialist_answers(specialist_answers)
    return [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SYNTHESIS_USER_PROMPT.format(
                question=question, specialist_answers=formatted
            ),
        },
    ]


def build_specialist_prompt(
    specialist: str, question: str, context: List
) -> List[dict]:
    """
    Build the messages list for a given specialist.

    Args:
        specialist: "math" | "science" | "code"
        question: the sub-question or full question routed to this specialist
        context: HotpotQA context passages

    Returns:
        Messages list for vLLM chat completion.
    """
    ctx_str = format_context(context)

    if specialist == "math":
        system = MATH_SYSTEM_PROMPT
        user = MATH_USER_PROMPT.format(question=question, context=ctx_str)
    elif specialist == "science":
        system = SCIENCE_SYSTEM_PROMPT
        user = SCIENCE_USER_PROMPT.format(question=question, context=ctx_str)
    elif specialist == "code":
        system = CODE_SYSTEM_PROMPT
        user = CODE_USER_PROMPT.format(question=question, context=ctx_str)
    else:
        raise ValueError(f"Unknown specialist: {specialist}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
