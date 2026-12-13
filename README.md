# Unsupervised topic segmentation

Split a document into topically coherent segments, with no training data and no
calls to a generative model. The segments can be used as chunks for retrieval
(RAG), for per-topic summaries, or to break a long document into sections.

The method follows [TextTiling](https://aclanthology.org/J97-1003.pdf) and
[TopicTiling](https://aclanthology.org/W12-3307.pdf): score how similar the text
is on either side of each sentence boundary, and cut where the similarity dips
the most. Similarity comes from either LDA topics or sentence embeddings.

- **Explanation:** [Unsupervised Topic Segmentation in Python: Semantic Chunking for RAG](https://naveedafzal.com/posts/an-introduction-to-unsupervised-topic-segmentation-with-implementation/)
- **Demo:** [Hugging Face Space](https://huggingface.co/spaces/naveed92/topic_segmentation) (LDA variant)

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

```python
import spacy
from sentence_transformers import SentenceTransformer

from src.segment import segment

nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

text = open("input/sample.txt").read()
sentences = [sent.text.strip()
             for paragraph in text.split("\n") if paragraph.strip()
             for sent in nlp(paragraph).sents]

for part in segment(sentences, model):
    print("\n".join(part))
    print("-" * 40)
```

On `input/sample.txt` (19 sentences) this gives three segments of 7, 4 and 8
sentences. Run it from the root of the repository.

`segment` takes a `block_size` argument, the number of sentences compared on
each side of a boundary (default 4). Keep it smaller than the segments you
expect.

## How it works

1. Split the text into sentences.
2. For each gap between two sentences, compute a coherence score: the similarity
   between the text before the gap and the text after it.
3. Turn each dip in the coherence scores into a depth score, which measures how
   far the dip sits below the peaks on either side.
4. Keep the local maxima of the depth scores and cut at those above a threshold
   computed from the scores themselves.

There are three versions of step 2 in this repository:

| Version | Where | Coherence score |
| :--- | :--- | :--- |
| LDA topics | `notebook.ipynb`, `app.py` | Overlap of the topics in two sliding windows of sentences |
| Sentence embeddings, sliding windows | `notebook.ipynb` | Cosine similarity of the embeddings of two overlapping windows |
| Sentence embeddings, separate blocks | `src/segment.py` | Cosine similarity of the mean embeddings of the sentences before and after the gap |

## Results

Pk on 200 documents from the benchmark in Choi (2000),
[Advances in domain independent linear text segmentation](https://aclanthology.org/A00-2004/).
Pk is the probability that two sentences a fixed distance apart are wrongly
placed in the same segment or in different segments, so lower is better. The
columns are the four sets, named after the number of sentences per segment.

| Method | 3-5 | 6-8 | 9-11 | 3-11 |
| :--- | ---: | ---: | ---: | ---: |
| No boundaries | 0.48 | 0.49 | 0.48 | 0.47 |
| Even split into the true number of segments | 0.40 | 0.23 | 0.19 | 0.47 |
| LDA topics, mean of 5 runs | 0.46 | 0.48 | 0.49 | 0.48 |
| Sentence embeddings, sliding windows | 0.42 | 0.35 | 0.40 | 0.37 |
| Sentence embeddings, separate blocks (`src/segment.py`) | **0.12** | **0.05** | **0.08** | **0.08** |

The benchmark joins unrelated texts, which is easier than finding topic shifts
inside one document, so expect weaker results on real documents. Only
`all-MiniLM-L6-v2` was tested. The scripts, the full results and how to run them
are in [`evaluation/`](evaluation/).

## Repository layout

| Path | Contents |
| :--- | :--- |
| `src/segment.py` | The separate-blocks method as a function |
| `src/utils.py` | Sliding window, depth scores, local maxima and threshold helpers |
| `notebook.ipynb` | The code from the blog post, step by step, for the LDA and sliding-window versions |
| `app.py` | Streamlit demo (LDA version) |
| `input/`, `output/` | Two sample articles and the notebook's output for the first one |
| `eval/` | 30 reference documents from Choi's benchmark (the 3-5 set) |
| `evaluation/` | Evaluation scripts and results |

To run the demo locally: `streamlit run app.py`.

## References

1. Marti A. Hearst. [TextTiling: Segmenting Text into Multi-paragraph Subtopic Passages](https://aclanthology.org/J97-1003.pdf). Computational Linguistics, 1997.
2. Martin Riedl and Chris Biemann. [TopicTiling: A Text Segmentation Algorithm based on LDA](https://aclanthology.org/W12-3307.pdf). ACL Student Research Workshop, 2012.
3. Freddy Y. Y. Choi. [Advances in domain independent linear text segmentation](https://aclanthology.org/A00-2004/). NAACL, 2000.

## License

[MIT](LICENSE)
