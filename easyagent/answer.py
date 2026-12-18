"""answer: extract the final answer from raw agent output.

Agents usually ramble ("I tried X, then Y... so the answer is 4.46"). Exact
matching on the raw string would blame the model for being verbose. Per the
envelope convention (DESIGN_V0_1.md §6.3), tasks require the final answer
inside <response>...</response>; extraction failure is a failure (score 0),
never a guess.
"""

import re

_RESPONSE_TAG = re.compile(r"<response>(.*?)</response>", re.DOTALL | re.IGNORECASE)

NOT_FOUND = "NOT_FOUND"


def extract_response(text: str | None) -> str:
    """Return the content of the last <response>...</response> block.

    Returns NOT_FOUND when the envelope is missing or empty - callers treat
    that as a failed attempt, not a bug.
    """
    if not text:
        return NOT_FOUND
    matches = _RESPONSE_TAG.findall(text)
    if not matches:
        return NOT_FOUND
    value = matches[-1].strip()
    return value if value else NOT_FOUND


def normalize_answer(value: str) -> str:
    """Loose normalization so trivial formatting does not flip a correct answer.

    Whitespace and surrounding quotes/percent are stripped; case is lowered.
    Numeric strings get canonical formatting ("2.0" == "2", "1,614.72" ==
    "1614.72") so comma groupings and float tails do not cause false negatives.
    """
    value = value.strip().strip('"').strip("'").rstrip("%").strip()
    value = value.replace(",", "").lower()
    try:
        return str(float(value))
    except ValueError:
        return value
