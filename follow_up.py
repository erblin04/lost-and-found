"""
Follow-up questions for the AI Lost & Found Matcher (version 1, no LLM).

Usage:
    python follow_up.py synthetic_pairs.csv

What it does, for every lost report (same 5 folds and learned model as
learn_weights.py, main method = Learned without BM25):

  1. WHEN to ask: if the top 2 candidates are close (score gap < GAP).
  2. WHICH question: from a fixed bank (contents / marks / attachments),
     the one that splits the top 5 candidates best (information gain:
     a question is useless if all candidates mention the same thing, or none
     do).
  3. The simulated owner answers from their HIDDEN DETAILS, only the part
     that fits the question. If nothing fits, they say "not sure" and
     nothing changes.
  4. The answer is compared with each candidate's description + the
     finder's hidden details using SBERT. The server does this; the owner
     never sees the finder's details, and the question never mentions them.
        new score = old score + W * answer_similarity
     NEUTRAL = True: a candidate whose finder said nothing about the asked
     thing gets the AVERAGE similarity (no evidence either way), like a
     missing color gets 0.5. NEUTRAL = False: it keeps its own (low)
     similarity, so "not mentioned" counts as evidence against it.
  5. Repeat up to MAX_Q questions while the top 2 are still close.

Prints Recall@1 / Recall@5 after 0, 1, 2, 3 questions, for several GAP and W
values, plus how often a question was asked.

Synthetic data only. Never tune these settings on the real file.
"""

import random
import sys
from collections import Counter

import numpy as np

from eval_matchers import tokenize
from learn_weights import (FEATURES, K, SEED, SbertMatcher, build_features,
                           rank_of_correct, train)

COLS = [c for c in range(len(FEATURES)) if FEATURES[c] != "bm25"]
TOP = 5        # candidates the question is chosen for
MAX_Q = 3      # at most this many questions per report

# ---------------------------------------------------------- question bank
# Keywords are written the way tokenize() sees them: lowercase, no ë/ç,
# Macedonian Cyrillic already turned into Latin (паричник -> paricnik).
#   "stems": a word that STARTS with this counts  (stiker, stikeri, stikerin)
#   "words": only this exact word counts          (short words like "ime")

QUESTIONS = {
    "contents": {
        "text": {
            "en": "Was there anything inside it or in its pockets?",
            "sq": "A kishte diçka brenda apo në xhepa?",
            "mk": "Дали имаше нешто внатре или во џебовите?",
        },
        "stems": ["inside", "brend", "vnatr", "xhep", "dzeb", "pocket", "card",
                  "kart", "leternjoftim", "licn", "denar", "money", "cash",
                  "photo", "foto", "slik", "notebook", "fletor", "termos",
                  "karikues", "charger", "monedh", "coin", "kluc", "celes",
                  "cels", "key"],
        "words": ["para", "pari", "pare"],
    },
    "marks": {
        "text": {
            "en": "Does it have any stickers, scratches, writing or other marks?",
            "sq": "A ka ndonjë ngjitëse, gërvishtje, shkrim apo shenjë tjetër?",
            "mk": "Дали има налепници, гребнатинки, натпис или други знаци?",
        },
        "stems": ["sticker", "stiker", "nalepnic", "ngjites", "scratch",
                  "gervisht", "grisur", "crack", "plasur", "krisur", "skrsen",
                  "dent", "njoll", "stain", "engrav", "gdhend", "name", "emer",
                  "written", "writing", "shkru", "shkrim", "napisan", "initial",
                  "inicijal", "logo", "marker", "broken", "demtuar", "pecat",
                  "flamur", "flag", "shirit", "tape", "lent", "says", "text",
                  "tekst", "grebn"],
        "words": ["ime", "emri"],
    },
    "attachments": {
        "text": {
            "en": "Did it have a case, cover, keychain or strap? What did it look like?",
            "sq": "A kishte këllëf, kapak, varëse apo rrip? Si dukej?",
            "mk": "Дали имаше футрола, маска, привезок или ремен? Како изгледаше?",
        },
        "stems": ["case", "cover", "kapak", "mask", "keychain", "keyring",
                  "vares", "privez", "strap", "rrip", "kutij", "kuti",
                  "silicon", "silikon", "holder", "kellef", "sleeve", "futrol",
                  "remen", "zinxhir", "chain"],
        "words": [],
    },
}


def mentions(text, qtype):
    q = QUESTIONS[qtype]
    for tok in tokenize(text):
        if tok in q["words"] or any(tok.startswith(s) for s in q["stems"]):
            return True
    return False


def owner_answer(lost_item, qtype):
    """Simulated owner: answers from their hidden details, only the parts that
    fit the question. None = "not sure / nothing" (no score change)."""
    parts = [p.strip() for p in lost_item.get("hidden_details", "").replace(";", ".").split(".")]
    fitting = [p for p in parts if p and mentions(p, qtype)]
    return ". ".join(fitting) if fitting else None


def entropy(q):
    return 0.0 if q <= 0 or q >= 1 else -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


def choose_question(scores, found_mentions, asked):
    """Question with the highest information gain over the top candidates.
    The answer splits the candidates into "mentions it" / "doesn't", so the
    gain is the entropy of that split, weighted by how likely each candidate is."""
    top = np.argsort(-scores)[:TOP]
    p = np.exp(scores[top] - scores[top].max())
    p /= p.sum()
    best, best_gain = None, 0.0
    for qtype in QUESTIONS:
        if qtype in asked:
            continue
        share = sum(pi for pi, j in zip(p, top) if found_mentions[qtype][j])
        gain = entropy(share)
        if gain > best_gain:
            best, best_gain = qtype, gain
    return best


def top_gap(scores):
    a, b = np.sort(scores)[-2:][::-1]
    return a - b


# ---------------------------------------------------------------- main

def main(path, gaps=(0.5, 1.0, 2.0, 99.0), weights=(5.0, 10.0)):
    print("Loading SBERT and computing features ...")
    sbert = SbertMatcher()
    lost, found, X, target = build_features(path, sbert)
    rows = [i for i in range(len(lost)) if target[i] >= 0]

    # what the server knows about each found report: description + finder's hidden details
    server_text = [(f["description"] + ". " + f.get("hidden_details", "")).strip(". ")
                   for f in found]
    found_emb = sbert.model.encode(server_text, normalize_embeddings=True)
    found_mentions = {q: np.array([mentions(t, q) for t in server_text]) for q in QUESTIONS}
    answer_emb = {}

    def embed(text):
        if text not in answer_emb:
            answer_emb[text] = sbert.model.encode([text], normalize_embeddings=True)[0]
        return answer_emb[text]

    # how often can the simulated owner answer each question?
    print("\nOwner can answer (from hidden details), out of", len(rows), "lost reports:")
    for q in QUESTIONS:
        n = sum(owner_answer(lost[i], q) is not None for i in rows)
        m = sum(found_mentions[q])
        print(f"  {q:<12} owner {n:>3}   |  found reports that mention it: {m}/{len(found)}")

    # base scores from the learned model, same folds as learn_weights.py
    shuffled = rows[:]
    random.Random(SEED).shuffle(shuffled)
    folds = [shuffled[k::K] for k in range(K)]
    base = {}
    for k, test_rows in enumerate(folds):
        train_rows = [i for f, fold in enumerate(folds) if f != k for i in fold]
        model = train(X, target, train_rows, COLS)
        for i in test_rows:
            base[i] = model.decision_function(X[i][:, COLS])

    n = len(rows)
    print(f"\n== Recall after follow-up questions (n={n} pairs; GAP 99 = always ask)")
    print(f"{'NEUTRAL':>8}{'GAP':>5}{'W':>6}{'asked':>9}{'avg Q':>7}   "
          + "".join(f"{'R@1 ' + str(q) + 'Q':>14}" for q in range(MAX_Q + 1))
          + f"{'R@5 final':>14}")
    examples = []
    for neutral in (False, True):
      for gap in gaps:
        for w in weights:
            r_after = [[] for _ in range(MAX_Q + 1)]
            asked_any, total_q = 0, 0
            for i in rows:
                scores = base[i].copy()
                asked = []
                r_after[0].append(rank_of_correct(scores, target[i]))
                for step in range(1, MAX_Q + 1):
                    qtype = None
                    if top_gap(scores) < gap:
                        qtype = choose_question(scores, found_mentions, asked)
                    if qtype:
                        asked.append(qtype)
                        ans = owner_answer(lost[i], qtype)
                        if ans:
                            sim = np.clip(found_emb @ embed(ans), 0, None)
                            has = found_mentions[qtype]
                            if neutral and has.any():
                                sim = np.where(has, sim, sim[has].mean())
                            scores = scores + w * sim
                        if neutral and gap == gaps[1] and w == weights[0] and len(examples) < 6 and ans:
                            lang = lost[i].get("language", "en")
                            examples.append((lost[i], QUESTIONS[qtype]["text"].get(lang, QUESTIONS[qtype]["text"]["en"]),
                                             ans, r_after[step - 1][-1], rank_of_correct(scores, target[i])))
                    r_after[step].append(rank_of_correct(scores, target[i]))
                asked_any += bool(asked)
                total_q += len(asked)
            r1 = [sum(r <= 1 for r in ra) for ra in r_after]
            r5 = sum(r <= 5 for r in r_after[-1])
            print(f"{str(neutral):>8}{gap:>5}{w:>6}{asked_any / n:>8.0%}{total_q / n:>7.2f}   "
                  + "".join(f"{x / n:>7.2f} {x:>3}/{n:<3}" for x in r1)
                  + f"{r5 / n:>7.2f} {r5:>3}/{n:<3}")
        print()

    # ---- ceiling: how many misses could a question fix at all?
    misses = [i for i in rows if rank_of_correct(base[i], target[i]) > 1]
    fixable = Counter()
    any_fixable = 0
    for i in misses:
        types = [q for q in QUESTIONS
                 if owner_answer(lost[i], q) is not None and found_mentions[q][target[i]]]
        for q in types:
            fixable[q] += 1
        any_fixable += bool(types)
    print(f"== Ceiling: {len(misses)} lost reports miss rank 1 before any question")
    print(f"  {any_fixable} of them COULD be helped: the owner can answer a question "
          f"AND the correct finder described the same kind of detail")
    print(f"  {len(misses) - any_fixable} cannot be helped by these questions at all")
    for q in QUESTIONS:
        print(f"    {q:<12} {fixable[q]:>3}")
    print()

    print("== A few example questions (NEUTRAL True, GAP", gaps[1], ", W", weights[0], ")")
    for l, q, ans, before, after in examples:
        print(f"  [{l.get('language')}] {l['description'][:60]}")
        print(f"     Q: {q}")
        print(f"     A: {ans}")
        print(f"     rank of correct item: {before} -> {after}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
