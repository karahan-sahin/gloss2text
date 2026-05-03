import re
from typing import List


def _normalize(text: str) -> List[str]:
    return re.sub(r"\s+", " ", text.strip().lower()).split()


def _edit_distance(hyp: List[str], ref: List[str]) -> int:
    n, m = len(hyp), len(ref)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        new_dp = [i] + [0] * m
        for j in range(1, m + 1):
            if hyp[i - 1] == ref[j - 1]:
                new_dp[j] = dp[j - 1]
            else:
                new_dp[j] = 1 + min(dp[j], new_dp[j - 1], dp[j - 1])
        dp = new_dp
    return dp[m]


def wer(hypotheses: List[str], references: List[str]) -> float:
    """Word Error Rate: sum of edit distances divided by total reference words."""
    total_errors = 0
    total_words = 0
    for hyp, ref in zip(hypotheses, references):
        h = _normalize(hyp)
        r = _normalize(ref)
        total_errors += _edit_distance(h, r)
        total_words += len(r)
    return total_errors / max(total_words, 1)


def bleu1(hypotheses: List[str], references: List[str]) -> float:
    """Unigram precision — cheap sanity metric alongside WER."""
    correct = total = 0
    for hyp, ref in zip(hypotheses, references):
        ref_set = set(_normalize(ref))
        for tok in _normalize(hyp):
            total += 1
            if tok in ref_set:
                correct += 1
    return correct / max(total, 1)
