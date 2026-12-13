# Evaluation

Scripts and results behind the "Model Evaluation" section of the
[blog post](https://naveedafzal.com/posts/an-introduction-to-unsupervised-topic-segmentation-with-implementation/).

They measure how well each method finds the true boundaries in documents made
of ten snippets joined together. The metric is Pk: the probability that two
sentences a fixed distance apart are wrongly placed in the same segment or in
different segments. Lower is better.

## Results

Pk on 200 documents from the benchmark in Choi (2000),
[Advances in domain independent linear text segmentation](https://aclanthology.org/A00-2004/).
The columns are the four sets, named after the number of sentences per segment.
The settings of the last row were chosen on a different 200 documents.

| Method | 3-5 | 6-8 | 9-11 | 3-11 |
| :--- | ---: | ---: | ---: | ---: |
| No boundaries | 0.48 | 0.49 | 0.48 | 0.47 |
| Even split into the true number of segments | 0.40 | 0.23 | 0.19 | 0.47 |
| LDA trained on the document (`notebook.ipynb`), mean of 5 runs | 0.46 | 0.48 | 0.49 | 0.48 |
| Embeddings, sliding windows (`notebook.ipynb`, `app.py`) | 0.42 | 0.35 | 0.40 | 0.37 |
| Embeddings, separate blocks, original threshold | 0.18 | 0.08 | 0.08 | 0.09 |
| Embeddings, separate blocks, new threshold (`improved_method.py`) | 0.12 | 0.05 | 0.08 | 0.08 |

The benchmark joins unrelated texts, which is easier than finding topic shifts
inside one document, so expect weaker results on real documents. Only
`all-MiniLM-L6-v2` was tested.

## Files

| File | What it does |
| :--- | :--- |
| `eval_segmentation.py` | Pk, WindowDiff, precision and recall; the two methods from the notebook and several baselines on the 30 files in `eval/` |
| `choose_settings.py` | Compares six settings of the separate-blocks method on one half of the benchmark and confirms the best one on the other half |
| `improved_method.py` | The improved method, as shown in the blog post |
| `report_table.py` | Produces the numbers in the table above |
| `results/` | Output of the runs: `.txt` as printed, `.json` with all metrics |

## Running

The 30 files in `eval/` are the first 30 documents of the 3-5 set. The rest of
the benchmark is not included here; it is in the package released with the
paper, of which there is a copy at <https://github.com/logological/C99>.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
git clone https://github.com/logological/C99 ../C99

# from the root of this repository
python evaluation/eval_segmentation.py . evaluation/results/eval_folder.json
python evaluation/choose_settings.py . ../C99/data evaluation evaluation/results/choose_settings.json
python evaluation/report_table.py . ../C99/data evaluation 2 embed evaluation/results/table_embeddings.json
python evaluation/report_table.py . ../C99/data evaluation 2 lda evaluation/results/table_lda.json
```

The LDA run trains 1,000 small topic models and takes a while.
