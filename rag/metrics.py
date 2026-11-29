"""The Stage 2 metrics (DECISIONS D26).

Retrieval is judged by where the gold chunk lands in the ranking:

  gold chunk   a chunk of the question's gold paragraph that contains a reference answer
  gold rank    the rank of the best gold chunk; None if it is not in the ranking
  recall@k     the share of questions whose gold rank is k or better
  MRR@10       the average over questions of 1 / gold rank, counting 0 when the gold
               rank is worse than 10. Rank 1 gives 1, rank 2 gives 0.5, rank 4 gives 0.25.

The answer is judged by whether it contains a reference answer. "Contains" compares
whole words, lower-cased, with punctuation and the words a, an and the removed, so
"the Rhine" matches "Rhine." but "41" does not match "1941".

Known limits of that rule: a number written as a word does not match its digits
("six" and "6"), and a very short reference answer can be matched by accident.
"""

from __future__ import annotations

import math

from stage0.labels import tokens

_ARTICLES = frozenset({"a", "an", "the"})


def normalise(text: str) -> list[str]:
    return [word for word in tokens(text) if word not in _ARTICLES]


def _contains(words: list[str], wanted: list[str]) -> bool:
    return any(words[start : start + len(wanted)] == wanted for start in range(len(words) - len(wanted) + 1))


def answer_matches(text: str, references) -> bool:
    """True if the text contains any reference answer as whole words, in order."""
    words = normalise(text)
    for reference in references:
        wanted = normalise(reference)
        if wanted and _contains(words, wanted):
            return True
    return False


def is_gold(chunk, question) -> bool:
    return chunk.doc_id == question.paragraph_id and answer_matches(chunk.text, question.answers)


def gold_rank(question, ranking) -> int | None:
    """The rank of the best gold chunk in a ranking, or None if there is none in it."""
    ranks = [hit.rank for hit in ranking if is_gold(hit.chunk, question)]
    return min(ranks) if ranks else None


def recall_at(ranks, k: int) -> float:
    if not ranks:
        raise ValueError("recall needs at least one question")
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def mrr_at(ranks, cutoff: int) -> float:
    if not ranks:
        raise ValueError("MRR needs at least one question")
    return sum(1 / rank for rank in ranks if rank is not None and rank <= cutoff) / len(ranks)


def retrieval_summary(ranks, recall_ks, mrr_cutoff: int) -> dict:
    ranks = list(ranks)
    return {
        "questions": len(ranks),
        "recall": {str(k): recall_at(ranks, k) for k in recall_ks},
        "found": {str(k): sum(rank is not None and rank <= k for rank in ranks) for k in recall_ks},
        "mrr": mrr_at(ranks, mrr_cutoff),
        "mrr_cutoff": mrr_cutoff,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval for a share: the range the true share plausibly lies in.

    150 questions are a sample. Had other questions been drawn, the share would have come
    out a little different. The interval says how much: about 8 points either way at 150.
    """
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("need at least one question, and a count between 0 and the number of questions")
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def paired_flips(without, with_it) -> dict:
    """A with/without comparison on the same questions: how many changed, each way.

    gained: wrong without, right with. lost: right without, wrong with.
    """
    without, with_it = list(without), list(with_it)
    if len(without) != len(with_it):
        raise ValueError("a with/without comparison needs the same questions on both sides")
    pairs = list(zip(without, with_it))
    return {
        "gained": sum(not before and after for before, after in pairs),
        "lost": sum(before and not after for before, after in pairs),
        "both": sum(before and after for before, after in pairs),
        "neither": sum(not before and not after for before, after in pairs),
    }
