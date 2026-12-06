# HateXplain explanation comparison

All three methods explain DistilBERT's predicted class on the same 30 test posts.

| Method | Human-reference posts | Mean token F1 | Masked posts | Mean probability drop | Mean random drop | Drop above random |
|---|---:|---:|---:|---:|---:|---:|
| SHAP | 20 | 0.8986 | 30 | +0.4933 | +0.2393 | +0.2540 |
| LIME | 20 | 0.7958 | 30 | +0.4886 | +0.2393 | +0.2493 |
| Attention | 20 | 0.6992 | 30 | +0.4513 | +0.2393 | +0.2120 |

**SHAP** had the highest overlap with human highlights (0.8986 mean token F1).
**SHAP** had the largest mean probability drop above random (+0.2540).

## Test sample

Posts fit the 128-subword limit without truncation. Sampling used seed 42 and included up to the quota for each group.

| Group | Selected | Quota |
|---|---:|---:|
| Correct hate-speech prediction | 10 | 10 |
| Correct offensive prediction | 10 | 10 |
| Correct normal prediction | 6 | 6 |
| Hate speech predicted as offensive | 2 | 2 |
| Offensive predicted as hate speech | 2 | 2 |

## How we measured it

- **Human agreement.** On correctly classified hate-speech and offensive posts, a token counts as highlighted if at least half of the available annotators selected it. Each method ranks the same number of token positions.
- **Score sensitivity.** Replace up to 5 top-ranked tokens with `[MASK]` and measure the drop in the predicted-class probability. Compare with the average drop from 10 equally sized random masks shared by all methods.
- **Attention.** Use the final-layer CLS row averaged across heads and sum its subword weights into the original token positions.

## Example figures

- [Correct hate-speech prediction](figures/correct_hatespeech.png)
- [Correct offensive prediction](figures/correct_offensive.png)
- [Hate speech predicted as offensive](figures/hatespeech_as_offensive.png)
- [Offensive predicted as hate speech](figures/offensive_as_hatespeech.png)
- [Final-layer attention heatmap for the correct hate-speech example](figures/attention_heatmap.png)

On error examples, human highlights refer to the annotated class and SHAP and LIME explain the model's predicted class.
Characters unavailable in the plot font appear as their Unicode code points.
