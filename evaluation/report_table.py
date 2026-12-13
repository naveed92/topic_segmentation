"""Numbers for the table in the post, on the half of Choi's benchmark that was
not used to choose the settings (data/2: 50 documents in each of four sets).

Usage: report_table.py <repo> <choi data dir> <this folder> <sample> <embed|lda> <output json>

embed  section b of the post (sliding windows), separate blocks with the post's
       original threshold, and the improved version. The improved version is run
       from improved_method.py, the exact code shown in the post.
lda    section a of the post (LDA trained on the document), five seeds.
"""
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

repo, choi, script_dir, sample, mode, out_path = sys.argv[1:7]
sys.argv = [sys.argv[0], repo, os.devnull]
sys.path.insert(0, script_dir)
import eval_segmentation as ev  # noqa: E402
from src.utils import compute_threshold, get_depths, get_local_maxima, get_threshold_segments  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

SETS = ("3-5", "6-8", "9-11", "3-11")
PROPOSED = compile(open(os.path.join(script_dir, "improved_method.py")).read(), "improved_method.py", "exec")

if mode == "embed":
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    class Quiet:
        def encode(self, texts):
            return model.encode(texts, show_progress_bar=False)
    quiet = Quiet()
else:
    import spacy
    nlp = spacy.load("en_core_web_sm")


def proposed(sent_texts):
    ns = dict(model=quiet, sents=[SimpleNamespace(text=t) for t in sent_texts], np=np,
              cosine_similarity=cosine_similarity, get_depths=get_depths,
              get_local_maxima=get_local_maxima, get_threshold_segments=get_threshold_segments)
    exec(PROPOSED, ns)
    n = len(sent_texts)
    return sorted(int(i) for i in ns["segment_indices"] if 0 < i < n)


def blocks_old_threshold(sent_texts, w=4):
    v = quiet.encode(sent_texts)
    n = len(sent_texts)
    coh = [cosine_similarity([v[max(0, i - w):i].mean(axis=0)], [v[i:i + w].mean(axis=0)])[0][0]
           for i in range(1, n)]
    return ev.cuts_from_scores(coh, 1, n)


results = {}
for set_name in SETS:
    files = sorted(glob.glob(os.path.join(choi, sample, set_name, "*.ref")),
                   key=lambda p: int(os.path.basename(p).split(".")[0]))
    rows = {}

    def add(name, ref, hyp, n, k):
        p, r, _ = ev.prf(ref, hyp)
        rows.setdefault(name, []).append((ev.pk(ref, hyp, n, k), ev.windowdiff(ref, hyp, n, k), p, r, len(hyp) + 1))

    for f in files:
        sents, ref = ev.load(f)
        n = len(sents)
        k = max(2, int(round(n / (2 * (len(ref) + 1)))))
        if mode == "embed":
            add("sliding windows (section b)", ref, ev.cuts_from_scores(ev.embedding_windows(model, sents, 3), 3, n), n, k)
            add("separate blocks of 4, original threshold", ref, blocks_old_threshold(sents), n, k)
            add("separate blocks of 4, new threshold (code in the post)", ref, proposed(sents), n, k)
            even = sorted({int(round(i * n / (len(ref) + 1))) for i in range(1, len(ref) + 1)})
            add("even split, true number of segments", ref, even, n, k)
            add("no boundaries", ref, [], n, k)
        else:
            nlp_docs = list(nlp.pipe(sents))
            for seed in range(5):
                add("LDA (section a), 5 seeds", ref, ev.cuts_from_scores(ev.lda_windows(nlp_docs, 3, seed), 3, n), n, k)
    results[set_name] = {name: dict(zip(("pk", "wd", "precision", "recall", "segments"),
                                        map(float, np.mean(items, axis=0))), runs=len(items))
                         for name, items in rows.items()}

print(f"sample {sample}, mode {mode}")
print(f"{'':<58}" + "".join(f"{s:>8}" for s in SETS) + f"{'mean':>8}")
for name in results[SETS[0]]:
    for metric in ("pk", "precision", "recall", "segments"):
        vals = [results[s][name][metric] for s in SETS]
        fmt = "{:>8.1f}" if metric == "segments" else "{:>8.3f}"
        print(f"{(name if metric == 'pk' else '   ' + metric):<58}" + "".join(fmt.format(v) for v in vals)
              + fmt.format(float(np.mean(vals))))
json.dump(results, open(out_path, "w"), indent=2)
