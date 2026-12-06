# HateXplain official test evaluation

Both frozen classifiers scored the same 1,924 official test posts.
Validation macro-F1 is included for reference.

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Unigram TF-IDF | 0.6292 | 0.6521 | 0.6715 |
| DistilBERT | 0.6827 | 0.6827 | 0.6933 |

## Hate-speech and offensive confusion on test

| Model | Hate speech predicted as offensive | Offensive predicted as hate speech | Total |
|---|---:|---:|---:|
| Unigram TF-IDF | 71 | 94 | 165 |
| DistilBERT | 88 | 103 | 191 |

Both models were correct on 1,121 posts and both missed 419. Unigram TF-IDF alone was correct on 171 posts, and DistilBERT alone was correct on 213.

[Per-class metrics and confusion matrices](classification_metrics.json) · [Per-post predictions](classification_predictions.jsonl)
