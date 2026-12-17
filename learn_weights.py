"""
Learn the weights of the weighted score with logistic regression.

Usage:
    python learn_weights.py synthetic_pairs.csv
        -> 5-fold cross-validation on synthetic data + learned weights

    python learn_weights.py synthetic_pairs.csv real_pairs_clean.csv
        -> the above, then train on ALL synthetic data and test ONCE on real data

How it works:
  1. For every (lost, found) pair compute 6 features, each 0..1:
        bm25, sbert, category, location, date, color
     (the same parts the hand-weighted score uses, from eval_matchers.py)
  2. Training examples (synthetic only): for each lost report,
        1 correct pair                 -> label 1
        every wrong found report       -> label 0  (look-alikes included)
  3. Logistic regression learns one weight per feature:
        z = w0 + w1*bm25 + w2*sbert + ... + w6*color
        p = 1 / (1 + e^-z)          probability that the pair is correct
     Found reports are ranked by p (highest first).
  4. 5-fold cross-validation: the lost reports are split into 5 groups; the
     model is trained on 4 groups and tested on the 5th, five times, so no
     lost report is ever scored by a model that trained on it.

Needs: pip install scikit-learn sentence-transformers
Put this file next to eval_matchers.py.
"""

import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from eval_matchers import (Bm25Matcher, SbertMatcher, color_score, date_score,
                           load, location_score)

FEATURES = ["bm25", "sbert", "category", "location", "date", "color"]

# The current main method, Weighted (SBERT), written as weights on the same
# features (BM25 gets 0 because it is not part of that score).
HAND = np.array([0.0, 0.5, 0.2, 0.15, 0.1, 0.05])

K = 5        # folds
SEED = 42    # fixed, so every run splits the folds the same way


# ------------------------------------------------------------------ features

def build_features(path, sbert):
    """X[i, j] = feature vector of lost report i vs found report j.
    target[i] = index of the correct found report, or -1 if none."""
    lost, found = load(path)
    bm25 = Bm25Matcher()
    bm25.fit(found)
    sbert.fit(found)
    col = {id(f): j for j, f in enumerate(found)}

    X = np.zeros((len(lost), len(found), len(FEATURES)))
    for i, l in enumerate(lost):
        for f, s in bm25.rank(l):
            X[i, col[id(f)], 0] = s
        for f, s in sbert.rank(l):
            X[i, col[id(f)], 1] = s
        for j, f in enumerate(found):
            X[i, j, 2] = l["category"].lower() == f["category"].lower()
            X[i, j, 3] = location_score(l["location"], f["location"])
            X[i, j, 4] = date_score(l, f)
            X[i, j, 5] = color_score(l.get("color"), f.get("color"))

    codes = [f["item_code"] for f in found]
    target = np.array([codes.index(l["item_code"])
                       if l["item_code"] and l["item_code"] in codes else -1
                       for l in lost])
    return lost, found, X, target


def same_language(lost, found, target, i):
    return lost[i].get("language") == found[target[i]].get("language")


# ------------------------------------------------------------------ training

def training_set(X, target, rows):
    """For each lost report: 1 correct pair (label 1) and ALL wrong found
    reports (label 0). The hardest wrong ones (look-alikes) are included.

    Why all of them, not only the hardest 10: the model later ranks EVERY found
    report. Trained only on look-alikes (same category, similar text), it learns
    "same category = wrong" and then ranks unrelated items first. Tested: with
    only hard negatives, R@1 collapsed."""
    xs, ys = [], []
    for i in rows:
        t = target[i]
        for j in range(X.shape[1]):
            xs.append(X[i, j]); ys.append(1 if j == t else 0)
    return np.array(xs), np.array(ys)


def train(X, target, rows, cols):
    xs, ys = training_set(X, target, rows)
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(xs[:, cols], ys)
    return model


def rank_of_correct(scores, t):
    """Ties count at the worst position (same rule as eval_matchers.py)."""
    return int((scores >= scores[t] - 1e-9).sum())


# ---------------------------------------------------------------- reporting

def print_table(title, results, groups):
    print(f"== {title}")
    print(f"{'matcher':<30}{'R@1':>14}{'R@5':>14}")
    for g_name, g_rows in groups:
        n = len(g_rows)
        if not n:
            continue
        print(f"  [{g_name}, n={n}]")
        for name, ranks in results.items():
            rk = [ranks[i] for i in g_rows]
            r1, r5 = sum(r <= 1 for r in rk), sum(r <= 5 for r in rk)
            print(f"  {name:<28}{r1 / n:>7.2f} {r1:>3}/{n:<3}{r5 / n:>7.2f} {r5:>3}/{n:<3}")
    print()


def print_weights(model, cols, title):
    print(f"== {title}")
    coef = model.coef_[0]
    share = np.abs(coef) / np.abs(coef).sum()
    print(f"  {'feature':<10}{'weight':>9}{'share':>9}   (hand weight)")
    for c, w, s in zip(cols, coef, share):
        print(f"  {FEATURES[c]:<10}{w:>9.2f}{s:>8.0%}    ({HAND[c]:.2f})")
    print(f"  {'intercept':<10}{model.intercept_[0]:>9.2f}")
    print("  share = |weight| / sum of |weights|, roughly comparable to the hand"
          " weights.\n  Caution: SBERT scores sit in a narrow range, so its weight"
          " looks larger than its real effect.\n")


# --------------------------------------------------------------------- main

def main(train_path, test_path=None):
    print("Loading SBERT and computing features ...")
    sbert = SbertMatcher()
    lost, found, X, target = build_features(train_path, sbert)
    rows = [i for i in range(len(lost)) if target[i] >= 0]
    print(f"{train_path}: {len(rows)} lost reports with a partner, "
          f"{len(found)} found reports\n")

    all_cols = list(range(len(FEATURES)))
    no_bm25 = [c for c in all_cols if FEATURES[c] != "bm25"]
    # Ablation: the main method (without BM25) with SBERT removed too, so only
    # the form fields are left. Shows how much SBERT really adds, despite its
    # small weight.
    no_text = [c for c in no_bm25 if FEATURES[c] != "sbert"]
    variants = {"Learned (all 6 features)": all_cols,
                "Learned (without BM25)": no_bm25,
                "Learned (without SBERT too)": no_text}

    # ---- 5-fold cross-validation on the training file
    shuffled = rows[:]
    random.Random(SEED).shuffle(shuffled)
    folds = [shuffled[k::K] for k in range(K)]

    results = {"Hand weights (Weighted SBERT)": {}}
    for name in variants:
        results[name] = {}
    for i in rows:
        results["Hand weights (Weighted SBERT)"][i] = rank_of_correct(X[i] @ HAND, target[i])
    for k, test_rows in enumerate(folds):
        train_rows = [i for f, fold in enumerate(folds) if f != k for i in fold]
        for name, cols in variants.items():
            model = train(X, target, train_rows, cols)
            for i in test_rows:
                scores = model.decision_function(X[i][:, cols])
                results[name][i] = rank_of_correct(scores, target[i])

    same = [i for i in rows if same_language(lost, found, target, i)]
    cross = [i for i in rows if not same_language(lost, found, target, i)]
    groups = [("all", rows), ("same-lang", same), ("cross-lang", cross)]
    print_table(f"{K}-fold cross-validation on {train_path}", results, groups)

    # ---- learned weights, trained on ALL training data
    final = {name: train(X, target, rows, cols) for name, cols in variants.items()}
    for name, cols in variants.items():
        print_weights(final[name], cols, f"{name}: weights trained on all of {train_path}")

    # ---- final exam: real data, run once
    if test_path:
        t_lost, t_found, tX, t_target = build_features(test_path, sbert)
        t_rows = [i for i in range(len(t_lost)) if t_target[i] >= 0]
        t_results = {"Hand weights (Weighted SBERT)":
                     {i: rank_of_correct(tX[i] @ HAND, t_target[i]) for i in t_rows}}
        for name, cols in variants.items():
            t_results[name] = {i: rank_of_correct(
                final[name].decision_function(tX[i][:, cols]), t_target[i])
                for i in t_rows}
        t_same = [i for i in t_rows if same_language(t_lost, t_found, t_target, i)]
        t_cross = [i for i in t_rows if not same_language(t_lost, t_found, t_target, i)]
        print_table(f"Trained on {train_path}, tested once on {test_path}", t_results,
                    [("all", t_rows), ("same-lang", t_same), ("cross-lang", t_cross)])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)