# HateXplain DistilBERT validation

Compared both models on the same **1,921** validation posts.
Fit DistilBERT on 15,344 training posts for two epochs and selected epoch 2 by validation macro-F1.
The 128-token limit truncated 1 of the training posts and 0 of the validation posts.

| Epoch | Macro-F1 | Accuracy | Validation loss |
|---:|---:|---:|---:|
| 1 | 0.6720 | 0.6809 | 0.7290 |
| 2 | 0.6827 | 0.6913 | 0.7226 |

| Model | Macro-F1 | Accuracy | Hate speech → offensive | Offensive → hate speech |
|---|---:|---:|---:|---:|
| Unigram TF-IDF | 0.6292 | 0.6471 | 66 | 100 |
| DistilBERT | 0.6827 | 0.6913 | 74 | 89 |

DistilBERT changed macro-F1 by **+0.0535**. Hate-speech/offensive swaps went from **166** to **163**.

| Label | Baseline precision | Baseline recall | Baseline F1 | DistilBERT precision | DistilBERT recall | DistilBERT F1 |
|---|---:|---:|---:|---:|---:|---:|
| hatespeech | 0.7252 | 0.6897 | 0.7070 | 0.7706 | 0.7875 | 0.7790 |
| normal | 0.6432 | 0.7718 | 0.7016 | 0.7221 | 0.7295 | 0.7258 |
| offensive | 0.5511 | 0.4234 | 0.4788 | 0.5541 | 0.5328 | 0.5433 |

The metrics file contains the full confusion matrices, label order, and training configuration. [Unigram baseline](../summary.md)
