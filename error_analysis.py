"""
Error analysis for the main method: Learned (without BM25).

Usage:
    python error_analysis.py synthetic_pairs.csv

Uses the same 5-fold cross-validation as learn_weights.py (same seed, same
folds), so every lost report is ranked by a model that never saw its answer.

For every lost report whose correct item is NOT at rank 1 it prints:
  - the lost report, its correct partner, and the found report ranked #1
  - the features of the correct pair vs the #1 wrong one
  - a reason, from the features: which part made the wrong one win
At the end: a count of the reasons.

Synthetic data only. Never run this on the real file (that is the final exam).
"""

import random
import sys
from collections import Counter

from learn_weights import (FEATURES, K, SEED, SbertMatcher, build_features,
                           rank_of_correct, train)

COLS = [c for c in range(len(FEATURES)) if FEATURES[c] != "bm25"]


def reason(correct, wrong):
    """Main reason why the wrong report scored higher, from the features."""
    f = dict(zip(FEATURES, correct))
    w = dict(zip(FEATURES, wrong))
    if f["category"] < 1:
        return "category differs (owner and finder chose different categories)"
    if f["date"] < 1:
        return "date gap over 7 days (or found before lost)"
    if all(f[k] >= w[k] for k in ("category", "location", "date", "color")):
        return "look-alike: form fields tie or favor the correct one, text decided"
    if f["location"] < w["location"]:
        return "location: wrong one is closer to where it was lost"
    if f["color"] < w["color"]:
        return "color differs or missing"
    return "other"


def short(item, n=70):
    d = item["description"].replace("\n", " ")
    d = d if len(d) <= n else d[:n - 3] + "..."
    return (f'{item.get("item_code") or "-":<8} {item["category"]:<20} '
            f'{item["location"]:<28} {item["date"]}  {item.get("color") or "-":<7} '
            f'[{item.get("language", "")}] {d}')


def main(path):
    print("Loading SBERT and computing features ...")
    lost, found, X, target = build_features(path, SbertMatcher())
    rows = [i for i in range(len(lost)) if target[i] >= 0]

    shuffled = rows[:]
    random.Random(SEED).shuffle(shuffled)
    folds = [shuffled[k::K] for k in range(K)]

    misses = []          # (rank, i, top wrong j)
    for k, test_rows in enumerate(folds):
        train_rows = [i for f, fold in enumerate(folds) if f != k for i in fold]
        model = train(X, target, train_rows, COLS)
        for i in test_rows:
            scores = model.decision_function(X[i][:, COLS])
            rank = rank_of_correct(scores, target[i])
            if rank > 1:
                order = scores.argsort()[::-1]
                top_wrong = next(j for j in order if j != target[i])
                misses.append((rank, i, top_wrong))

    misses.sort(key=lambda m: -m[0])        # worst first
    n5 = sum(r > 5 for r, _, _ in misses)
    print(f"\n{len(misses)} of {len(rows)} lost reports not at rank 1 "
          f"({n5} outside the top 5). Worst first.\n")

    reasons = Counter()
    by_group = Counter()
    for rank, i, j in misses:
        l, t = lost[i], found[target[i]]
        why = reason(X[i, target[i]], X[i, j])
        reasons[why] += 1
        lang = "same-lang" if l.get("language") == t.get("language") else "cross-lang"
        by_group[(l.get("difficulty") or "-", lang)] += 1

        print(f"--- rank {rank}   ({l.get('difficulty') or '-'}, {lang})   reason: {why}")
        print(f"  LOST     {short(l)}")
        print(f"  correct  {short(t)}")
        print(f"  #1 wrong {short(found[j])}")
        print(f"  {'':9}" + "".join(f"{FEATURES[c]:>10}" for c in COLS))
        print(f"  {'correct':9}" + "".join(f"{X[i, target[i], c]:>10.2f}" for c in COLS))
        print(f"  {'#1 wrong':9}" + "".join(f"{X[i, j, c]:>10.2f}" for c in COLS))
        print()

    print("== Reasons")
    for why, n in reasons.most_common():
        print(f"  {n:>3}  {why}")
    print("\n== Misses by difficulty and language")
    for (d, lang), n in sorted(by_group.items()):
        print(f"  {n:>3}  {d:<8} {lang}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])