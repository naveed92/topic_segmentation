"""Segmentation accuracy of the post's two methods on the reference files in eval/.

Usage: eval_segmentation.py <topic_segmentation repo> <output json>

Each .ref file is ten snippets joined together, one sentence per line, with a
line of "==========" between snippets. The joins are the true boundaries.

Metrics (lower is better for both):
  Pk          probability that two sentences k apart are wrongly judged to be in
              the same / different segments (Beeferman et al. 1999)
  WindowDiff  share of windows of k sentences where the predicted number of
              boundaries differs from the true number (Pevzner and Hearst 2002)
k is half the mean true segment length, the usual choice.

The helper functions come from the repo's own src/utils.py, which is the code
shown in the post. Nothing in the repo is written to.
"""
import glob
import json
import os
import sys
from itertools import chain

import numpy as np

repo, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from src.utils import (compute_threshold, get_depths, get_local_maxima,  # noqa: E402
                       get_threshold_segments, window)

from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402
from sklearn.preprocessing import MultiLabelBinarizer  # noqa: E402

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- data
def load(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    segments = [[l.strip() for l in part.strip().split("\n") if l.strip()]
                for part in raw.split("==========") if part.strip()]
    sents = list(chain.from_iterable(segments))
    cuts, n = [], 0
    for seg in segments[:-1]:
        n += len(seg)
        cuts.append(n)            # a boundary "before sentence n"
    return sents, cuts


# ------------------------------------------------------------- metrics
def labels(cuts, n):
    out, seg = np.zeros(n, dtype=int), 0
    cutset = set(cuts)
    for i in range(n):
        if i in cutset:
            seg += 1
        out[i] = seg
    return out


def pk(ref_cuts, hyp_cuts, n, k):
    r, h = labels(ref_cuts, n), labels(hyp_cuts, n)
    errors = sum((r[i] == r[i + k]) != (h[i] == h[i + k]) for i in range(n - k))
    return errors / (n - k)


def windowdiff(ref_cuts, hyp_cuts, n, k):
    def gaps(cuts):
        b = np.zeros(n - 1, dtype=int)      # b[i] = boundary between i and i+1
        for c in cuts:
            b[c - 1] = 1
        return b
    r, h = gaps(ref_cuts), gaps(hyp_cuts)
    errors = sum(r[i:i + k].sum() != h[i:i + k].sum() for i in range(n - k))
    return errors / (n - k)


def prf(ref_cuts, hyp_cuts):
    ref, hyp = set(ref_cuts), set(hyp_cuts)
    tp = len(ref & hyp)
    p = tp / len(hyp) if hyp else 0.0
    r = tp / len(ref) if ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# Sanity checks on the metrics before using them.
assert pk([3, 6], [3, 6], 9, 2) == 0 and windowdiff([3, 6], [3, 6], 9, 2) == 0
assert pk([3, 6], [], 9, 2) > 0 and windowdiff([3, 6], [], 9, 2) > 0
assert windowdiff([3], [4], 8, 2) > 0 and pk([4], [4], 8, 2) == 0


# ------------------------------------------------------------- methods
def cuts_from_scores(coherence, offset, n):
    """The post's pipeline from coherence scores to boundaries.

    Score j becomes a boundary before sentence j + offset.
    """
    if len(coherence) < 3:
        return []
    depth = get_depths(coherence)
    filtered = get_local_maxima(depth, order=1)
    if not np.any(filtered):
        return []
    threshold = compute_threshold(filtered)
    ids = get_threshold_segments(filtered, threshold)
    return sorted({int(i) + offset for i in ids if 0 < int(i) + offset < n})


def adjacent(vectors):
    return [cosine_similarity([a], [b])[0][0] for a, b in zip(vectors, vectors[1:])]


def embedding_windows(model, sents, w):
    """Post, section b: overlapping windows of w sentences, one step apart."""
    texts = [" ".join(win) for win in window(sents, w)]
    return adjacent(model.encode(texts, show_progress_bar=False))


def embedding_blocks(model, sents, w):
    """Variant, not in the post: for each gap, the w sentences before it against
    the w sentences after it (no shared sentences), as in the TextTiling paper.
    Score j belongs to the gap before sentence j + 1."""
    n = len(sents)
    left = [" ".join(sents[max(0, g - w):g]) for g in range(1, n)]
    right = [" ".join(sents[g:g + w]) for g in range(1, n)]
    a = model.encode(left, show_progress_bar=False)
    b = model.encode(right, show_progress_bar=False)
    return [cosine_similarity([x], [y])[0][0] for x, y in zip(a, b)]


def lda_windows(nlp_docs, w, seed, n_topics=5, n_passes=5, min_length=3, top_k=3):
    """Post, section a: LDA trained on the document itself."""
    from gensim import corpora, models
    tokenized = [[t.lemma_.lower() for t in doc
                  if not t.is_stop and not t.is_punct and t.text.strip() and len(t) >= min_length]
                 for doc in nlp_docs]
    dictionary = corpora.Dictionary(tokenized)
    bow = [dictionary.doc2bow(s) for s in tokenized]
    np.random.seed(seed)
    lda = models.LdaModel(corpus=bow, id2word=dictionary, num_topics=n_topics, passes=n_passes)
    doc_topics = list(lda.get_document_topics(bow, minimum_probability=0.05))
    top = [[t[0] for t in sorted(st, key=lambda x: x[1], reverse=True)][:top_k] for st in doc_topics]
    win = [list(set(chain.from_iterable(x))) for x in window(top, n=w)]
    enc = MultiLabelBinarizer(classes=range(n_topics)).fit_transform(win)
    return adjacent(enc)


# ---------------------------------------------------------------- run
def main():
    import spacy
    from sentence_transformers import SentenceTransformer

    files = sorted(glob.glob(os.path.join(repo, "eval", "*.ref")),
                   key=lambda p: int(os.path.basename(p).split(".")[0]))
    docs = [load(f) for f in files]
    nlp = spacy.load("en_core_web_sm")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    lda_seeds = [0, 1, 2, 3, 4]
    rows = {}

    def add(name, ref, hyp, n, k):
        p, r, f = prf(ref, hyp)
        rows.setdefault(name, []).append(
            dict(pk=pk(ref, hyp, n, k), wd=windowdiff(ref, hyp, n, k),
                 precision=p, recall=r, f1=f, segments=len(hyp) + 1))

    for sents, ref in docs:
        n = len(sents)
        k = max(2, int(round(n / (2 * (len(ref) + 1)))))

        # Baselines
        add("no boundaries", ref, [], n, k)
        add("every 4 sentences", ref, list(range(4, n, 4)), n, k)
        even = sorted({int(round(i * n / (len(ref) + 1))) for i in range(1, len(ref) + 1)})
        add("even split, true number of segments", ref, even, n, k)
        for _ in range(100):
            rnd = sorted(RNG.choice(np.arange(1, n), size=len(ref), replace=False).tolist())
            add("random, true number of segments", ref, rnd, n, k)

        # The post's embedding method, and where score j is placed
        for w in (2, 3):
            coh = embedding_windows(model, sents, w)
            for offset in range(1, w + 1):
                tag = " (as in the post)" if (w == 3 and offset == 3) else ""
                add(f"embeddings, overlapping windows, w={w}, boundary at j+{offset}{tag}",
                    ref, cuts_from_scores(coh, offset, n), n, k)

        # Variant: non-overlapping blocks either side of each gap
        for w in (2, 3):
            coh = embedding_blocks(model, sents, w)
            add(f"embeddings, separate blocks, w={w} (variant)",
                ref, cuts_from_scores(coh, 1, n), n, k)

        # The post's LDA method, several seeds
        nlp_docs = list(nlp.pipe(sents))
        for seed in lda_seeds:
            coh = lda_windows(nlp_docs, 3, seed)
            add("LDA on the document, w=3, boundary at j+3 (as in the post)",
                ref, cuts_from_scores(coh, 3, n), n, k)

    summary = {}
    for name, items in rows.items():
        summary[name] = {m: float(np.mean([x[m] for x in items])) for m in items[0]}
        summary[name]["pk_std"] = float(np.std([x["pk"] for x in items]))
        summary[name]["runs"] = len(items)

    meta = dict(files=len(docs), sentences=int(np.mean([len(s) for s, _ in docs])),
                true_segments=int(np.mean([len(r) + 1 for _, r in docs])),
                lda_seeds=lda_seeds)
    json.dump(dict(meta=meta, results=summary), open(out_path, "w"), indent=2)

    print(f"{meta['files']} files, about {meta['sentences']} sentences and "
          f"{meta['true_segments']} segments each. Lower Pk and WindowDiff are better.\n")
    print(f"{'method':<72}{'Pk':>7}{'WD':>7}{'P':>6}{'R':>6}{'F1':>6}{'segs':>6}")
    for name, s in sorted(summary.items(), key=lambda kv: kv[1]["pk"]):
        print(f"{name:<72}{s['pk']:>7.3f}{s['wd']:>7.3f}{s['precision']:>6.2f}"
              f"{s['recall']:>6.2f}{s['f1']:>6.2f}{s['segments']:>6.1f}")


if __name__ == "__main__":
    main()
