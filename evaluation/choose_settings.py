"""Choose a configuration on one Choi sample and confirm it on another.

Usage: choose_settings.py <topic_segmentation repo> <choi data dir> <this folder> <output json>

Choi's data comes as independent samples of the same four sets. data/1 is
used to choose; data/2 is used once, to confirm.

Candidates: sentence vectors averaged in blocks of 3 or 4, with three ways of
setting the threshold on the depth scores:
  peaks   mean - std/2 of the local maxima (the rule in the post)
  all     mean + std/2 of every depth score
  otsu    the split of the local maxima into a "low" and a "high" group that
          best separates them (Otsu's method); needs no assumption about how
          many boundaries there are
"""
import glob
import json
import os
import sys

import numpy as np

repo, choi, script_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.argv = [sys.argv[0], repo, os.devnull]
sys.path.insert(0, script_dir)
import eval_segmentation as ev  # noqa: E402
from src.utils import get_depths, get_local_maxima  # noqa: E402

from sentence_transformers import SentenceTransformer  # noqa: E402

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
SETS = ("3-5", "6-8", "9-11", "3-11")


def cos_rows(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def blocks_text(sents, w):
    n = len(sents)
    left = [" ".join(sents[max(0, g - w):g]) for g in range(1, n)]
    right = [" ".join(sents[g:g + w]) for g in range(1, n)]
    return cos_rows(model.encode(left, show_progress_bar=False), model.encode(right, show_progress_bar=False))


def blocks_mean(vectors, w):
    n = len(vectors)
    left = np.array([vectors[max(0, g - w):g].mean(axis=0) for g in range(1, n)])
    right = np.array([vectors[g:g + w].mean(axis=0) for g in range(1, n)])
    return cos_rows(left, right)


def sliding(sents, w):
    texts = [" ".join(sents[i:i + w]) for i in range(len(sents) - w + 1)]
    v = model.encode(texts, show_progress_bar=False)
    return cos_rows(v[:-1], v[1:])


def otsu(values):
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) < 2 or v[0] == v[-1]:
        return v[0] if len(v) else 0.0
    best, cut = -1.0, v[0]
    for i in range(1, len(v)):
        lo, hi = v[:i], v[i:]
        between = len(lo) * len(hi) * (lo.mean() - hi.mean()) ** 2
        if between > best:
            best, cut = between, (v[i - 1] + v[i]) / 2
    return cut


RULES = {
    "peaks": lambda depth, peaks: np.mean(peaks) - np.std(peaks) / 2,
    "all": lambda depth, peaks: np.mean(depth) + np.std(depth) / 2,
    "all-mean": lambda depth, peaks: np.mean(depth),
    "otsu": lambda depth, peaks: otsu(peaks),
}


def cuts(coherence, rule, offset, n):
    depth = get_depths(list(coherence))
    filtered = get_local_maxima(depth, order=1)
    peaks = filtered[np.nonzero(filtered)]
    if len(peaks) == 0:
        return []
    threshold = RULES[rule](depth, peaks)
    return sorted(int(i) + offset for i in np.nonzero(filtered)[0]
                  if filtered[i] >= threshold and 0 < i + offset < n)


REFERENCE = [
    ("sliding windows of 3 (section b of the post)", ("sliding", 3, "peaks")),
    ("separate blocks of 2, joined text (earlier variant)", ("text", 2, "peaks")),
    ("blocks of 2, threshold = mean of all depths (rejected)", ("mean", 2, "all-mean")),
]
CANDIDATES = [(f"blocks of {w}, threshold: {rule}", ("mean", w, rule))
              for w in (3, 4) for rule in ("peaks", "all", "otsu")]


def evaluate(sample, methods):
    """Mean Pk / precision / recall / segments per set, for each method."""
    table = {label: {} for label, _ in methods}
    table["even split into the true number of segments"] = {}
    for set_name in SETS:
        files = sorted(glob.glob(os.path.join(choi, sample, set_name, "*.ref")),
                       key=lambda p: int(os.path.basename(p).split(".")[0]))
        rows = {label: [] for label in table}
        for f in files:
            sents, ref = ev.load(f)
            n = len(sents)
            k = max(2, int(round(n / (2 * (len(ref) + 1)))))
            vectors = model.encode(sents, show_progress_bar=False)
            cache = {}
            for label, (kind, w, rule) in methods:
                if (kind, w) not in cache:
                    cache[(kind, w)] = (sliding(sents, w) if kind == "sliding"
                                        else blocks_text(sents, w) if kind == "text"
                                        else blocks_mean(vectors, w))
                hyp = cuts(cache[(kind, w)], rule, w if kind == "sliding" else 1, n)
                p, r, _ = ev.prf(ref, hyp)
                rows[label].append((ev.pk(ref, hyp, n, k), p, r, len(hyp) + 1))
            even = sorted({int(round(i * n / (len(ref) + 1))) for i in range(1, len(ref) + 1)})
            p, r, _ = ev.prf(ref, even)
            rows["even split into the true number of segments"].append((ev.pk(ref, even, n, k), p, r, len(even) + 1))
        for label, items in rows.items():
            m = np.mean(items, axis=0)
            table[label][set_name] = dict(pk=float(m[0]), precision=float(m[1]), recall=float(m[2]),
                                          segments=float(m[3]), files=len(items))
    return table


def show(title, table, order=None):
    print(f"\n{title}")
    print(f"{'Pk by segment length':<58}" + "".join(f"{s:>8}" for s in SETS) + f"{'mean':>8}{'worst':>8}")
    labels = order or list(table)
    for label in labels:
        pks = [table[label][s]["pk"] for s in SETS]
        print(f"{label:<58}" + "".join(f"{p:>8.3f}" for p in pks) + f"{np.mean(pks):>8.3f}{max(pks):>8.3f}")


dev = evaluate("1", REFERENCE + CANDIDATES)
show("CHOOSING on sample 1 (50 documents per set)", dev)
mean_pk = lambda label: float(np.mean([dev[label][s]["pk"] for s in SETS]))
chosen = min((label for label, _ in CANDIDATES), key=mean_pk)
print(f"\nchosen on sample 1 by mean Pk: {chosen}")

final_methods = REFERENCE + [c for c in CANDIDATES if c[0] == chosen]
test = evaluate("2", final_methods)
show("CONFIRMING on sample 2 (not used for choosing)", test)
print(f"\n{'sample 2, per set':<58}{'set':>6}{'Pk':>7}{'P':>6}{'R':>6}{'segs':>6}")
for label in [REFERENCE[1][0], chosen]:
    for s in SETS:
        r = test[label][s]
        print(f"{label:<58}{s:>6}{r['pk']:>7.3f}{r['precision']:>6.2f}{r['recall']:>6.2f}{r['segments']:>6.1f}")

json.dump(dict(chosen=chosen, sample_1=dev, sample_2=test), open(out_path, "w"), indent=2)
