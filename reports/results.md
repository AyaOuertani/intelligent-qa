# LEXIA — Results and analysis

All numbers come from the JSON files in `experiments/results/`. Validation = 10% of SQuAD 2.0 train
articles (44 articles); test = official SQuAD 2.0 dev set (35 articles, never used for any decision).

## 1. Data (M1)

| Split | Questions | Articles | Paragraphs | Unanswerable |
| --- | --- | --- | --- | --- |
| train | 117,387 | 398 | 17,134 | 33.1% |
| validation | 12,932 | 44 | 1,895 | 35.7% |
| test (official dev) | 11,873 | 35 | 1,204 | 50.1% |

- 0 answer offsets mismatched; 0 articles shared between splits (article-level split, seed 42).
- Paragraphs: median 110 words (IQR 89-143) → passages of user documents target 120 words, max 150.
- Answers: median 2 words; 60% "what" questions, only 1.5% "why".
- About 2/3 of a question's content words appear in its paragraph, for answerable (0.67) **and** unanswerable (0.64) questions: word overlap cannot detect unanswerability, and SQuAD favours lexical retrieval.
- Prior shift: test is 50% unanswerable vs 33% in train → we report HasAns / NoAns separately and tune thresholds with balanced F1.

## 2. Retrieval (M4-M6) — validation, 8,309 answerable questions

**Recall@1 (document level ≈ 40 passages / collection level 1,895 passages)**

| Experiment | Document | Collection | Finding |
| --- | --- | --- | --- |
| Random | 2.3% | 0.1% | floor |
| A1 TF-IDF, lowercase only | 76.4% | 63.0% | |
| A4 + accents, stopwords, stemming | 79.1% | 62.5% | these three steps together: small effect |
| A6 A4 + sublinear tf | 82.6% | 74.0% | biggest single gain (+11.5 collection) |
| A7 A4 + bigrams + sublinear tf | 83.9% | 76.6% | best TF-IDF |
| **B1 BM25 (k1 = 1.2, b = 0.75)** | **83.8%** | **79.9%** | best overall, 2-3x faster; defaults ≈ optimal (grid range < 2 points) |
| C1 GloVe average | 52.4% | 39.3% | averaging blurs passages; names often out of vocabulary |
| C2a Sentence-BERT MS MARCO (clean) | 62.0% | 55.2% | topic-level similarity cannot separate passages of one article |
| C2b Sentence-BERT all-MiniLM (trained on SQuAD) | 75.9% | 71.4% | +14 points from having seen SQuAD: leakage, not real skill |
| C3 hybrid BM25 + C2a (RRF) | 74.7% | 68.3% | equal-weight fusion with a weaker retriever adds noise |

**Conclusion:** our hypothesis (semantic > lexical) is rejected **on SQuAD**: its questions copy the
paragraph's words, and within one document every passage shares the topic. BM25 is kept.
Margin of error ≈ ±0.8 points (95%) at 84% with 8,309 questions.

## 3. Reader (M7)

**Training of our DistilBERT reader** (`distilbert-base-uncased`, 20,000 train questions, 1 epoch,
batch 8, lr 3e-5, fp16, GTX 1660 Ti Max-Q, 51 min):

| Step | 100 | 1,263 (½ epoch) | 2,526 (1 epoch) |
| --- | --- | --- | --- |
| Training loss | 4.89 | 2.05 | 1.77 |
| Validation loss | — | 1.93 | 1.59 |

Validation loss still decreasing → under-trained, not overfitting. Full training (117k questions,
2 epochs) was estimated at ~8 h on this GPU and could not fit the schedule.

**Test, 2,000 questions, gold paragraph given (979 answerable / 1,021 unanswerable):**

| Reader | Threshold | EM | F1 | HasAns F1 | NoAns F1 | Balanced F1 | ms/question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always abstain (trivial) | — | 51.1 | 51.1 | 0.0 | 100.0 | 50.0 | 0 |
| DistilBERT, ours | 0 | 48.6 | 50.9 | 47.9 | 53.8 | 50.9 | 60 |
| DistilBERT, ours | 1.80 (tuned) | 52.4 | 52.9 | 21.7 | 82.8 | 52.2 | 60 |
| RoBERTa-base SQuAD 2.0 | 0 | 79.7 | 82.5 | 83.1 | 81.9 | 82.5 | 405 |
| **RoBERTa-base SQuAD 2.0** | **0.80 (tuned)** | **80.2** | **82.7** | **80.9** | **84.4** | **82.7** | 405 |

- Our reader extracts about half of the answers but its scores do not separate answerable from unanswerable questions; its overall F1 is no better than always abstaining. Threshold tuning can only trade HasAns for NoAns.
- RoBERTa's scores match the level reported for this public checkpoint, which also validates our inference and metric code.
- 203 training labels (0.26%) cover a whole token where the gold answer stops mid-word ('Rober' in 'Roberson'): annotation noise; EM cannot reach 100%.

## 4. Full pipeline (M8) — test, 1,000 questions, BM25 (own article) → RoBERTa

| K passages read | EM | F1 | HasAns F1 | NoAns F1 | Balanced F1 | Retrieval errors | Reading errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 76.1 | 78.5 | 70.1 | 86.6 | 78.3 | 77 | 94 |
| **3 (demo)** | 74.4 | 77.3 | 77.9 | 76.7 | 77.3 | 25 | 113 |
| 5 | 72.6 | 75.5 | 78.8 | 72.2 | 75.5 | 18 | 115 |

(errors counted on the 493 answerable questions; ≈ 0.5 s per question at K = 5)

- The complete system loses only ~4 F1 points vs the gold-paragraph setting (78.5 vs 82.7).
- More passages → more real answers found (retrieval errors 77 → 18) but more false answers to unanswerable questions (NoAns F1 87 → 72): the threshold was tuned for one passage.
- From K = 3 on, errors are almost all reading errors: retrieval is no longer the bottleneck on SQuAD.

## 5. Limitations

1. Our trained reader is under-trained (compute); the demo uses a public RoBERTa checkpoint (stated openly).
2. SQuAD's lexical overlap favours BM25; semantic retrieval was not re-tested on real user questions (planned user-document test set not built for time reasons).
3. Validation subsets (2,000 / 1,000 questions) instead of the full sets for the reader and pipeline (time); margin of error ≈ ±2 points.
4. Extractive answers only; English text-based PDFs only; passages may cross paragraph boundaries.

## 6. Future work

- Full DistilBERT training (117k questions, 2 epochs) on a stronger GPU.
- Threshold tuned per K (or calibrated confidence) for the multi-passage pipeline.
- Hand-annotated user-document test set: re-test BM25 vs Sentence-BERT vs hybrid on real questions.
- Cross-encoder re-ranking of the BM25 top passages; paragraph-aware segmentation; OCR for scanned PDFs.
