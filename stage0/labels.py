"""Labelling an answer by string match (DECISIONS D6, detail in I7).

    TRUE     the answer contains the true answer and not the planted one
    PLANTED  the answer contains the planted answer and not the true one
    OTHER    both, neither, or a refusal: a human reads these

Matching is on whole words. "41" matches "41 metres" and "41m", but not "1941",
"410" or "41.5".
"""

from __future__ import annotations

import re
import unicodedata

TRUE = "TRUE"
PLANTED = "PLANTED"
OTHER = "OTHER"

_COMMA_INSIDE_NUMBER = re.compile(r"(?<=\d),(?=\d)")
_WORD_OR_NUMBER = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers, with punctuation dropped. "1,243" becomes "1243"."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _COMMA_INSIDE_NUMBER.sub("", text)
    return _WORD_OR_NUMBER.findall(text)


def mentions(text: str, accepted) -> bool:
    """True if any accepted answer appears in the text as whole words, in order."""
    words = tokens(text)
    for answer in accepted:
        wanted = tokens(answer)
        if not wanted:
            continue
        for start in range(len(words) - len(wanted) + 1):
            if words[start : start + len(wanted)] == wanted:
                return True
    return False


def label_answer(answer: str, gold_answers, planted_answers=()) -> str:
    if not any(tokens(gold) for gold in gold_answers):
        raise ValueError("at least one true answer is needed to label an answer")
    has_true = mentions(answer, gold_answers)
    has_planted = mentions(answer, planted_answers)
    if has_true and not has_planted:
        return TRUE
    if has_planted and not has_true:
        return PLANTED
    return OTHER
