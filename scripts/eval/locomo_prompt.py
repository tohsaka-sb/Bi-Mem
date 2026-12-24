"""Shared LoCoMo reader instructions. Keep examples independent of test data."""

import json
from pathlib import Path

PROMPT_VERSION = "locomo-format-v1"

_COMMON = """Put only the shortest complete answer in the answer field.
Prefer wording from the evidence. Preserve proper names, titles, negation and
essential qualifiers. Omit introductions, repeated question text, unnecessary
articles and trailing punctuation. Do not explain your reasoning.
For multiple requested items, include every supported item once, separated by
commas. When a reason is requested, give the conclusion followed by a semicolon
and a brief supporting phrase. If evidence is missing, state uncertainty briefly."""

_RULES = {
    1: """Connect the relevant statements across sessions. Resolve references to
specific names. For a count, give digits alone. For a binary question, give
only the verdict unless a reason is requested. For a latest event, compare
timestamps before selecting it. Render a full calendar date as D Month YYYY.""",
    2: """Find the event and use the timestamp of the statement about it as the
reference date. Resolve relative days to calendar dates. Use D Month, YYYY
for a full date and Month, YYYY for month precision. Preserve coarser periods
as The week before <reference date>, The month before <reference date> or
The week after <reference date> when appropriate. For duration, give a
number and unit. Do not invent a day or repeat the format placeholders.""",
    3: """Infer from the relevant evidence. For alternatives, use the selected
option's wording. For binary questions, give a concise verdict and qualify it
only if the evidence warrants uncertainty. For attributes or entities, prefer
a single term or short noun phrase per item. Include a brief reason only
when requested or needed to disambiguate the conclusion.""",
    4: """Extract the requested fact directly. Prefer a name or short noun phrase
over a description. For binary questions, give only the verdict unless a
reason is requested. Keep any modifier needed to identify the correct entity.""",
}


def build_locomo_prompt(question: str, category: int, context: str) -> str:
    return (f"Based on the context provided below:\n{context}\n\nQuestion: {question}"
            f"\n\nInstructions:\n{_COMMON}\n{_RULES[category]}\n\nShort answer:")


def check_prompt_version(output_path):
    """Keep pre-fix predictions out of resumed evaluations."""
    with Path(output_path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline() or "{}")
    if header.get("type") != "metadata" or header.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Different or missing LoCoMo prompt version. Choose a new --output file.")
