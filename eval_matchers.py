"""
Compare matching algorithms for the AI Lost & Found Matcher.

Usage:
    python eval_matchers.py reports.csv

CSV columns (one row per report):
    item_code    shared code for a lost/found pair, e.g. AB-01 (empty = no partner)
    type         lost | found
    description  free text, any language
    category     phone, wallet, keys, ...
    location     Form area + optional room number, e.g. "Classroom / Lecture hall 2.09"
    date         YYYY-MM-DD
    color        optional
    language     sq | en | mk
    source       real | synthetic   (optional; results split by it if present)

Prints Recall@1 and Recall@5 for each matcher, overall and split by
same-language vs cross-language and by real vs synthetic.

TF-IDF and BM25 use only the Python standard library.
SBERT runs only if `sentence-transformers` is installed:
    pip install sentence-transformers
"""

import csv
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date

# ---------------------------------------------------------------- text prep

STOPWORDS = {
    # en
    "a", "an", "the", "and", "or", "with", "of", "in", "on", "at", "it", "is",
    "my", "i", "was", "to", "for", "has", "had",
    # sq
    "e", "i", "të", "te", "me", "në", "ne", "dhe", "një", "nje", "ka", "kishte",
    "është", "eshte", "nga", "për", "per",
    # mk
    "и", "со", "на", "во", "од", "е", "беше", "го", "ги", "има", "мислам",
    "go", "gi", "so", "na", "vo", "od", "ima", "mislam",
}


# Macedonian Cyrillic -> Latin, the way students type it without diacritics
# ("паричник" -> "paricnik", "слушалки" -> "slusalki"), so Cyrillic and
# Latin Macedonian reports share words. Used by TF-IDF and BM25.
CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ѓ": "gj", "е": "e",
    "ж": "z", "з": "z", "ѕ": "dz", "и": "i", "ј": "j", "к": "k", "л": "l",
    "љ": "lj", "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "ќ": "kj", "у": "u", "ф": "f", "х": "h", "ц": "c",
    "ч": "c", "џ": "dz", "ш": "s",
}


def normalize(text):
    """Lowercase, fold Albanian letters (ë→e, ç→c), transliterate Cyrillic,
    drop accents (š→s, č→c)."""
    text = text.lower().replace("ë", "e").replace("ç", "c")
    text = "".join(CYR_TO_LAT.get(ch, ch) for ch in text)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


STOPS = {normalize(w) for w in STOPWORDS}


def tokenize(text):
    out, word = [], []
    for ch in normalize(text) + " ":
        if ch.isalnum():
            word.append(ch)
        elif word:
            out.append("".join(word))
            word = []
    return [w for w in out if w not in STOPS and len(w) > 1]


# ---------------------------------------------------------------- matchers
# Every matcher: fit(found_items), rank(lost_item) -> [(found_item, score), ...]
# best first, scores in 0..1.


class TfidfMatcher:
    name = "TF-IDF"

    def fit(self, found_items):
        self.items = found_items
        docs = [tokenize(f["description"]) for f in found_items]
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, tokens):
        tf = Counter(tokens)
        v = {t: c * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def rank(self, lost_item):
        q = self._vec(tokenize(lost_item["description"]))
        scores = [sum(q[t] * v.get(t, 0.0) for t in q) for v in self.vecs]
        return sorted(zip(self.items, scores), key=lambda p: -p[1])


class Bm25Matcher:
    name = "BM25"

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, found_items):
        self.items = found_items
        self.docs = [Counter(tokenize(f["description"])) for f in found_items]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        n = len(self.docs)
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def raw_scores(self, lost_item):
        q = set(tokenize(lost_item["description"]))
        out = []
        for d, L in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out

    def rank(self, lost_item):
        raw = self.raw_scores(lost_item)
        top = max(raw) or 1.0                      # scale to 0..1 per query
        scores = [s / top for s in raw]
        return sorted(zip(self.items, scores), key=lambda p: -p[1])


class SbertMatcher:
    name = "SBERT"
    MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # optional dep
        self.model = SentenceTransformer(self.MODEL)

    def fit(self, found_items):
        self.items = found_items
        self.emb = self.model.encode([f["description"] for f in found_items],
                                     normalize_embeddings=True)

    def rank(self, lost_item):
        q = self.model.encode([lost_item["description"]], normalize_embeddings=True)[0]
        scores = [max(0.0, float(q @ e)) for e in self.emb]
        return sorted(zip(self.items, scores), key=lambda p: -p[1])


# ---------------------------------------------------------- weighted matching

def floor_of(location):
    """Floor from the location text (Form areas + optional room number).

    "Classroom / Lecture hall 2.09" -> "2"   (room number decides)
    "Library", "Computer lab"       -> "1"
    "Parking", "Outside area"       -> "outside"
    Hallway / Stairs, Cafeteria, Student services, Other -> None (unknown floor,
    never counted as a mismatch). Adjust to the real SEEU layout.
    """
    loc = location.lower()
    m = re.search(r"\b([123])\.\d{2}\b", loc)
    if m:
        return m.group(1)
    if "library" in loc or "computer lab" in loc:
        return "1"
    if "parking" in loc or "outside" in loc:
        return "outside"
    return None


def location_score(a, b):
    if a.lower() == b.lower():
        return 1.0
    fa, fb = floor_of(a), floor_of(b)
    if fa is None or fb is None:       # stairs / unknown: never a mismatch
        return 0.6
    return 0.6 if fa == fb else 0.1


def date_score(lost, found):
    try:
        days = (date.fromisoformat(found["date"]) - date.fromisoformat(lost["date"])).days
    except ValueError:
        return 0.5
    if days < -1:                      # found before it was lost: impossible
        return 0.0
    if days <= 7:
        return 1.0
    return max(0.0, 1 - (days - 7) / 23)   # 1 at 7 days -> 0 at 30 days


def color_score(a, b):
    if not a or not b:
        return 0.5
    return 1.0 if normalize(a) == normalize(b) else 0.0


class WeightedMatcher:
    """score = w_text*text + w_cat*category + w_loc*location + w_date*date + w_color*color"""

    def __init__(self, text_matchers, name, w_text=0.5, w_cat=0.2, w_loc=0.15,
                 w_date=0.1, w_color=0.05):
        self.text = text_matchers          # list; their scores are averaged
        self.name = name
        self.w = (w_text, w_cat, w_loc, w_date, w_color)

    def fit(self, found_items):
        for m in self.text:
            m.fit(found_items)

    def rank(self, lost_item):
        text = defaultdict(float)
        for m in self.text:
            for item, s in m.rank(lost_item):
                text[id(item)] += s / len(self.text)
        wt, wc, wl, wd, wco = self.w
        out = []
        for f in self.text[0].items:
            s = (wt * text[id(f)]
                 + wc * (lost_item["category"].lower() == f["category"].lower())
                 + wl * location_score(lost_item["location"], f["location"])
                 + wd * date_score(lost_item, f)
                 + wco * color_score(lost_item.get("color"), f.get("color")))
            out.append((f, s))
        return sorted(out, key=lambda p: -p[1])


# --------------------------------------------------------------- evaluation


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(fh)]
    lost = [r for r in rows if r["type"].lower() == "lost"]
    found = [r for r in rows if r["type"].lower() == "found"]
    return lost, found


def evaluate(matcher, lost, found):
    """Returns {group: [rank of the correct item, ...]} (rank 1 = best)."""
    matcher.fit(found)
    found_codes = {f["item_code"] for f in found if f["item_code"]}
    ranks = defaultdict(list)
    for l in lost:
        if not l["item_code"] or l["item_code"] not in found_codes:
            continue                       # no partner: not part of Recall@k
        ranked = matcher.rank(l)
        # Ties count at the WORST position: rank = how many found items score
        # at least as high as the correct one (the correct one included).
        # Before, equal scores kept file order, which could put the correct
        # item first just because it came earlier in the CSV.
        correct = next(s for f, s in ranked if f["item_code"] == l["item_code"])
        rank = sum(s >= correct - 1e-9 for _, s in ranked)
        partner = next(f for f in found if f["item_code"] == l["item_code"])
        same_lang = l.get("language", "") == partner.get("language", "")
        groups = ["all", "same-lang" if same_lang else "cross-lang"]
        if "mk" in (l.get("language"), partner.get("language")):
            pair = "-".join(sorted({l["language"], partner["language"]}))
            groups += ["macedonian (any)", f"macedonian: {pair}"]
        if l.get("source"):
            groups.append(l["source"])
        if l.get("difficulty") and l["difficulty"] != l.get("source"):
            groups.append(f'difficulty: {l["difficulty"]}')
        for g in groups:
            ranks[g].append(rank)
    return ranks


def recall(ranks, k):
    return sum(r <= k for r in ranks) / len(ranks) if ranks else float("nan")


def main(path):
    lost, found = load(path)
    print(f"{len(lost)} lost, {len(found)} found reports "
          f"(a random guess gets R@5 = {min(1, 5 / max(1, len(found))):.0%})\n")

    matchers = [TfidfMatcher(), Bm25Matcher(),
                WeightedMatcher([Bm25Matcher()], "Weighted (BM25)")]
    try:
        sbert = SbertMatcher()
        matchers += [sbert,
                     WeightedMatcher([sbert], "Weighted (SBERT)"),
                     WeightedMatcher([Bm25Matcher(), sbert], "Weighted (BM25+SBERT)")]
    except ImportError:
        print("(SBERT skipped: run `pip install sentence-transformers` to include it)\n")

    results = {m.name: evaluate(m, lost, found) for m in matchers}
    groups = sorted({g for r in results.values() for g in r},
                    key=lambda g: (g != "all", g))

    for g in groups:
        n = len(next(iter(results.values())).get(g, []))
        print(f"== {g}  (n={n} pairs)")
        print(f"{'matcher':<24}{'R@1':>12}{'R@5':>12}")
        for name, r in results.items():
            rk = r.get(g, [])
            r1 = sum(x <= 1 for x in rk)
            r5 = sum(x <= 5 for x in rk)
            print(f"{name:<24}{recall(rk, 1):>7.2f} {r1:>2}/{n:<2}"
                  f"{recall(rk, 5):>7.2f} {r5:>2}/{n:<2}")
        print()



if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_reports.csv")