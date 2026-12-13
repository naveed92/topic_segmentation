"""Split a list of sentences into topically coherent segments.

This is the method that scored best in evaluation/. For each gap between two
sentences, the mean embedding of the sentences before the gap is compared with
the mean embedding of the sentences after it. The text is cut at the gaps where
that similarity dips the most.
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .utils import get_depths, get_local_maxima


def find_boundaries(sentences, model, block_size=4):
    """Return the indices of the sentences that start a new segment.

    sentences   list of strings, one sentence each
    model       anything with an encode(list_of_strings) method that returns one
                vector per string, such as a SentenceTransformer
    block_size  number of sentences compared on each side of a gap; keep it
                smaller than the segments you expect
    """
    sentences = list(sentences)
    if len(sentences) < 4:
        return []

    vectors = np.asarray(model.encode(sentences))
    coherence = []
    for i in range(1, len(vectors)):
        before = vectors[max(0, i - block_size):i].mean(axis=0)
        after = vectors[i:i + block_size].mean(axis=0)
        coherence.append(cosine_similarity([before], [after])[0][0])

    depths = get_depths(coherence)
    peaks = get_local_maxima(depths, order=1)
    threshold = np.mean(depths) + np.std(depths) / 2

    # Score i belongs to the gap before sentence i + 1.
    return [int(i) + 1 for i in np.nonzero(peaks)[0] if peaks[i] >= threshold]


def segment(sentences, model, block_size=4):
    """Return the sentences grouped into segments, as a list of lists."""
    sentences = list(sentences)
    cuts = [0] + find_boundaries(sentences, model, block_size) + [len(sentences)]
    return [sentences[start:end] for start, end in zip(cuts, cuts[1:])]
