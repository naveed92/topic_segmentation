# The improved method from the blog post: compare the block of sentences before
# each gap with the block after it, and take the threshold over all depth scores.
# This is a fragment, run by report_table.py. It expects `sents` (objects with a
# .text attribute), `model` (a SentenceTransformer) and the helpers from src/utils.py.
BLOCK_SIZE = 4
sent_vectors = model.encode([sent.text for sent in sents])

coherence_scores = []
for i in range(1, len(sent_vectors)):
    before = sent_vectors[max(0, i - BLOCK_SIZE):i].mean(axis=0)
    after = sent_vectors[i:i + BLOCK_SIZE].mean(axis=0)
    coherence_scores.append(cosine_similarity([before], [after])[0][0])

depth_scores = get_depths(coherence_scores)
filtered_scores = get_local_maxima(depth_scores, order=1)
threshold = np.mean(depth_scores) + np.std(depth_scores) / 2
segment_ids = get_threshold_segments(filtered_scores, threshold)
segment_indices = segment_ids + 1
