"""Print the script (Cyrillic / Latin) of both reports in each mk-mk pair.

Usage:
    python check_scripts.py synthetic_pairs.csv
"""

import csv
import sys
from collections import defaultdict


def script(text):
    cyr = sum("Ѐ" <= ch <= "ӿ" for ch in text)
    lat = sum(ch.isascii() and ch.isalpha() for ch in text)
    return "Cyrillic" if cyr > lat else "Latin"


pairs = defaultdict(dict)
with open(sys.argv[1], encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        if r["item_code"]:
            pairs[r["item_code"]][r["type"]] = r

for code, p in pairs.items():
    if "lost" in p and "found" in p and p["lost"]["language"] == p["found"]["language"] == "mk":
        print(code, "lost:", script(p["lost"]["description"]),
              "| found:", script(p["found"]["description"]))