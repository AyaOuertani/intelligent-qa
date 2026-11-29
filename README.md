# LEXIA — Intelligent Question Answering for English Documents

*The Meaning Revealed.*

LEXIA answers English questions about a document by **retrieving** the most relevant passages and
**extracting** the exact answer span from them, together with the passage that supports it — or by
saying that the document contains **no reliable answer**. No generative model and no external LLM API
is used: every answer is a span copied from the document.

```
PDF / TXT ──► text extraction ──► sentence-aware passages (~120 words) ──► BM25 index
                                                                              │
question ─────────────────────────────────────────────────► BM25 top-3 passages
                                                                              │
                                          RoBERTa reader: best span + no-answer score
                                                                              │
                                score difference > threshold ?  ──► answer + supporting passage + page
                                                                └─► "No reliable answer found"
```

## Results (all numbers from `experiments/results/`)

**Retrieval** — SQuAD 2.0 validation, 8,309 answerable questions, search inside the question's own article (≈ 40 passages):

| Retriever | Recall@1 | Recall@5 | MRR | ms / question |
| --- | --- | --- | --- | --- |
| Random baseline | 2.3% | 11.5% | 0.098 | — |
| TF-IDF (best, A7: stemming + bigrams + sublinear tf) | 83.9% | 96.3% | 0.894 | 0.9 |
| **BM25 (k1 = 1.2, b = 0.75)** | **83.8%** | **96.1%** | **0.892** | **0.3** |
| GloVe average | 52.4% | 80.6% | 0.651 | 0.1 |
| Sentence-BERT (MS MARCO, clean) | 62.0% | 84.2% | 0.721 | 10.0 |
| Hybrid BM25 + Sentence-BERT (RRF) | 74.7% | 93.4% | 0.831 | 8.8 |

Over all 1,895 validation passages, BM25 reaches 79.9% Recall@1 vs 76.6% for the best TF-IDF.

**Reading** — 2,000 test questions (official dev set), gold paragraph given:

| Reader | EM | F1 | HasAns F1 | NoAns F1 |
| --- | --- | --- | --- | --- |
| DistilBERT fine-tuned by us (20k questions, 1 epoch) | 48.6 | 50.9 | 47.9 | 53.8 |
| **RoBERTa-base SQuAD 2.0 (deepset), tuned threshold** | **80.2** | **82.7** | **80.9** | **84.4** |

**Full system** — 1,000 test questions, BM25 → RoBERTa: **F1 78.5 (K = 1), 77.3 (K = 3, demo setting)**.

See [`reports/results.md`](reports/results.md) for the full analysis.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
# 1. PyTorch: take the command for your GPU from pytorch.org (Get Started)
# 2. everything else:
pip install -r requirements.txt
pip install -e .
pytest
```

## Run

| Step | Command |
| --- | --- |
| Splits + data statistics | `python experiments/m1_make_splits.py` |
| Retrieval experiments A, B, C | `python experiments/m4_tfidf_retrieval.py` · `m5_bm25_retrieval.py` · `m6_semantic_retrieval.py` |
| Train the DistilBERT reader | `python experiments/m7_2_train_reader.py --output_dir models/reader_20k --max_examples 20000 --epochs 1 --batch_size 8` |
| Evaluate readers | `python experiments/m7_3_evaluate_reader.py --readers models/reader_20k/final deepset/roberta-base-squad2` |
| Evaluate the full pipeline | `python experiments/m8_pipeline_evaluation.py --reader deepset/roberta-base-squad2` |
| **Demo** | `python app/app.py` then open http://127.0.0.1:7860 |

## Repository structure

```
configs/       article-level splits, tuned no-answer thresholds
data/          not committed (rebuilt by the scripts) - see data/README.md
experiments/   one script per experiment + results/*.json
notebooks/     data exploration, Colab setup
src/qa/        the package: data, preprocessing, segmentation, retrieval/, reader/, evaluation/, pipeline, ingestion
app/           LEXIA Gradio interface (calls src/qa only) + brand assets
tests/         pytest unit tests
reports/       data exploration, results, open questions
models/        trained models - not committed
```

## Limitations

- Extractive only: no yes/no, counting or multi-passage synthesis.
- English, text-based PDFs only (no OCR, tables or figures).
- Our own DistilBERT reader is under-trained (20k questions, 1 epoch on a laptop GPU, ~51 min); the demo uses a public RoBERTa SQuAD 2.0 checkpoint.
- SQuAD questions reuse the paragraph's wording, which favours lexical retrieval; results on real user questions may differ.

## Milestones

- [x] M0 Repository · [x] M1 Data and splits · [x] M2 Preprocessing and segmentation · [x] M3 Evaluation framework
- [x] M4 TF-IDF · [x] M5 BM25 · [x] M6 Semantic retrieval
- [x] M7 Reader: features, training, evaluation · [x] M8 Pipeline · [x] M9 Document ingestion · [x] M10 LEXIA interface
