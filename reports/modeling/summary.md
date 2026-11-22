# HateXplain baseline validation

Fit on 15,344 posts and scored on 1,921 validation posts.

| Model | Macro-F1 | Accuracy | Hate speech recall |
|---|---:|---:|---:|
| majority | 0.1925 | 0.4060 | 0.0000 |
| tfidf_unigrams | 0.6292 | 0.6471 | 0.6897 |
| tfidf_unigrams_bigrams | 0.6288 | 0.6486 | 0.6880 |

## Hate speech and offensive language

Confusion counts below are read from the actual label to the predicted label.
The majority reference predicts the same label for every post.

| Model | Hate speech → offensive | Offensive → hate speech | Combined |
|---|---:|---:|---:|
| majority | 0 | 0 | 0 |
| tfidf_unigrams | 66 | 100 | 166 |
| tfidf_unigrams_bigrams | 69 | 102 | 171 |

Adding two-word phrases changed the combined confusion count from 166 to 171.

The metrics JSON records per-class precision, recall, F1, and support, plus the full confusion matrices and their label order.

## Selected baseline

Selected **tfidf_unigrams** by validation macro-F1 (0.6292).
