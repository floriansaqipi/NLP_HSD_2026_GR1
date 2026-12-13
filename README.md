<table border="0">
  <tr>
    <td><img src="https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/University_of_Prishtina_logo.svg/250px-University_of_Prishtina_logo.svg.png" width="150" alt="Logo of the University of Prishtina" /></td>
    <td>
      <p>Universiteti i Prishtinës “Hasan Prishtina”</p>
      <p>Fakulteti i Inxhinierisë Elektrike dhe Kompjuterike</p>
      <p>Inxhinieri Kompjuterike dhe Softuerike - Programi Master</p>
      <p><strong>Profesori</strong> Prof. Asst. Dr. Mërgim H. HOTI</p>
      <p><strong>Asistenti</strong> MSc Blend Berisha</p>
      <p><strong>Lënda</strong> Procesimi i gjuhëve natyrale (NLP)</p>
      <p><strong>Viti akademik</strong> 2026/27</p>
    </td>
  </tr>
</table>

# Explainable AI Techniques for Transparent Hate Speech Detection Models

## Contents

- [1. Overview](#1-overview)
  - [1.1 Team Members](#11-team-members)
  - [1.2 Institutional Metadata](#12-institutional-metadata)
  - [1.3 Problem Statement](#13-problem-statement)
  - [1.4 Project Snapshot](#14-project-snapshot)
  - [1.5 Current Status](#15-current-status)
- [2. Technical Details](#2-technical-details)
  - [2.1 Repository Map](#21-repository-map)
  - [2.2 Repository Tree](#22-repository-tree)
  - [2.3 End-to-End Workflow](#23-end-to-end-workflow)
- [3. Technologies Used](#3-technologies-used)
- [4. Phase I - Data Gathering and Preprocessing](#4-phase-i---data-gathering-and-preprocessing)
  - [4.1 Dataset and Raw Schema](#41-dataset-and-raw-schema)
  - [4.2 Preprocessing Pipeline](#42-preprocessing-pipeline)
    - [4.2.1 Stage 01 - Load the Corpus](#421-stage-01---load-the-corpus)
    - [4.2.2 Stage 02 - Check Data Quality](#422-stage-02---check-data-quality)
    - [4.2.3 Stage 03 - Resolve Labels and Validate Highlights](#423-stage-03---resolve-labels-and-validate-highlights)
    - [4.2.4 Stage 04 - Prepare Text and Preserve Token Positions](#424-stage-04---prepare-text-and-preserve-token-positions)
    - [4.2.5 Stage 05 - Clean the Splits](#425-stage-05---clean-the-splits)
    - [4.2.6 Stage 06 - Profile Lengths and Export the Handoff](#426-stage-06---profile-lengths-and-export-the-handoff)
- [5. Phases II and III - Model Training and Benchmarking](#5-phases-ii-and-iii---model-training-and-benchmarking)
  - [5.1 Shared Evaluation Protocol](#51-shared-evaluation-protocol)
  - [5.2 Validation Benchmark](#52-validation-benchmark)
  - [5.3 Model-by-Model Results](#53-model-by-model-results)
    - [5.3.1 Majority-Class Reference](#531-majority-class-reference)
    - [5.3.2 Unigram TF-IDF Logistic Regression](#532-unigram-tf-idf-logistic-regression)
    - [5.3.3 Unigram and Bigram TF-IDF Logistic Regression](#533-unigram-and-bigram-tf-idf-logistic-regression)
    - [5.3.4 DistilBERT](#534-distilbert)
- [6. Phases IV and V - Explainability, Final Evaluation, and Demo](#6-phases-iv-and-v---explainability-final-evaluation-and-demo)
  - [6.1 Explanation Target and Token Alignment](#61-explanation-target-and-token-alignment)
  - [6.2 SHAP](#62-shap)
  - [6.3 LIME](#63-lime)
  - [6.4 Attention](#64-attention)
  - [6.5 Fixed Sampling and Explanation Metrics](#65-fixed-sampling-and-explanation-metrics)
  - [6.6 Explanation Results](#66-explanation-results)
  - [6.7 Official Test Evaluation](#67-official-test-evaluation)
  - [6.8 Test Examples and Attention Heatmap](#68-test-examples-and-attention-heatmap)
    - [6.8.1 Correct Hate-Speech Prediction](#681-correct-hate-speech-prediction)
    - [6.8.2 Correct Offensive Prediction](#682-correct-offensive-prediction)
    - [6.8.3 Hate Speech Predicted as Offensive](#683-hate-speech-predicted-as-offensive)
    - [6.8.4 Offensive Predicted as Hate Speech](#684-offensive-predicted-as-hate-speech)
    - [6.8.5 Final-Layer Attention Heatmap](#685-final-layer-attention-heatmap)
  - [6.9 Local Defense Demo](#69-local-defense-demo)
- [7. How to Run](#7-how-to-run)
  - [7.1 Set Up Python and Dependencies](#71-set-up-python-and-dependencies)
  - [7.2 Rebuild the Data and Train the Models](#72-rebuild-the-data-and-train-the-models)
  - [7.3 Replay the Frozen Test Run](#73-replay-the-frozen-test-run)
  - [7.4 Run the Demo and Tests](#74-run-the-demo-and-tests)
- [8. Final Outputs of Completed Phases](#8-final-outputs-of-completed-phases)
- [9. Final Conclusion and Future Work](#9-final-conclusion-and-future-work)
- [10. Contributors](#10-contributors)
- [11. Acknowledgments](#11-acknowledgments)

## 1. Overview

### 1.1 Team Members

| Student | GitHub |
| --- | --- |
| Florian Saqipi | [floriansaqipi](https://github.com/floriansaqipi) |
| Adonis Xhemajli | [adonisthedev](https://github.com/adonisthedev) |

### 1.2 Institutional Metadata

| Item | Value |
| --- | --- |
| University | University of Prishtina “Hasan Prishtina” |
| Faculty | Faculty of Electrical and Computer Engineering |
| Study level and program | Master’s in Computer and Software Engineering |
| Course | Natural Language Processing |
| Instructor | Prof. Asst. Dr. Mërgim H. Hoti |
| Teaching assistant | MSc Blend Berisha |
| Academic year | 2026/27 |

### 1.3 Problem Statement

We classify English social media posts using three HateXplain labels, `hatespeech`, `normal`, and `offensive`. We compare a logistic regression model trained on TF-IDF features with a fine-tuned DistilBERT model. The project asks two questions.

1. How well do the models classify held-out posts, especially when they have to distinguish hate speech from offensive language?
2. Which words does DistilBERT use for its predictions, and how closely do the positions selected by SHAP, LIME, and attention agree with the words human annotators highlighted?

A detector can improve a headline score while making more errors of a particular kind. The classification analysis therefore tracks each direction of hate-speech/offensive confusion. The explanation analysis measures agreement with human highlights and checks how the model’s probability changes when selected words are masked.

### 1.4 Project Snapshot

| Item | Result |
| --- | --- |
| Dataset | HateXplain, 20,148 original posts from Twitter and Gab |
| Model handoff | 19,189 posts with labels and split assignments |
| Train / validation / official test | 15,344 / 1,921 / 1,924 |
| Selected baseline | Unigram TF-IDF with logistic regression |
| Selected transformer | DistilBERT checkpoint from epoch 2 |
| Explanation methods | Permutation SHAP, LIME, and final-layer attention |
| Explanation sample per split | 30 posts for masking, including 20 with human-reference token F1 |
| Final application | Local command-line classifier and token-highlight plot |

### 1.5 Current Status

| Phase | Completed work |
| --- | --- |
| I. Dataset and preprocessing | Validated the corpus and produced six snapshots, a cleaned handoff, and an exclusion log. |
| II. Baseline benchmarking | Compared the majority reference and two TF-IDF configurations on the same validation posts. |
| III. Transformer training | Fine-tuned DistilBERT, chose the epoch 2 checkpoint, and verified its saved predictions. |
| IV. Explanation methods | Compared three position-level explanation methods on a fixed validation sample. |
| V. Final evaluation and demo | Evaluated both saved classifiers on the official test set, repeated the explanation comparison, and built the local demo. |

## 2. Technical Details

### 2.1 Repository Map

| Area | Responsibility |
| --- | --- |
| [Raw data](data/raw) and [preprocessed snapshots](data/preprocessed) | Published posts, official split IDs, and the six-stage modeling handoff. |
| [Entry scripts and modules](src) | Corpus preparation, model training, explanation generation, test replay, and the demo. |
| [Reports](reports) | Data-quality results, validation and test predictions, explanation scores, and figures. |
| [Tests](tests) | Checks for label and split handling, training and inference, token alignment, and evaluation. |
| Local model artifacts | Saved baseline and DistilBERT files under `artifacts/modeling/`. Obtain these from the project team for checkpoint replay. |

### 2.2 Repository Tree

```text
.
├── data/
│   ├── raw/                     # Posts and official split IDs
│   └── preprocessed/            # Six JSONL stage snapshots
├── src/
│   ├── preview_hatexplain.py
│   ├── preprocess_hatexplain.py
│   ├── train_baseline.py
│   ├── train_transformer.py
│   ├── explain_distilbert.py
│   ├── evaluate_final.py
│   ├── predict_post.py
│   ├── preprocessing/          # Dataset stages
│   └── modeling/
│       └── explainability/     # Token scoring, masking, and plots
├── reports/
│   ├── preprocessing/
│   ├── modeling/
│   │   └── distilbert/
│   ├── explainability/
│   └── final/
├── tests/
├── requirements.txt
├── requirements-transformer.txt
├── requirements-explainability.txt
└── README.md
```

### 2.3 End-to-End Workflow

```mermaid
flowchart TD
    A["HateXplain posts and official split IDs"] --> B["Six preprocessing stages"]
    B --> C["Model handoff with original tokens and rationale masks"]
    C --> D["Training split"]
    C --> E["Validation split"]
    C --> F["Official test split"]
    D --> G["Fit TF-IDF candidates and fine-tune DistilBERT"]
    G --> H["Select checkpoints by validation macro-F1"]
    E --> H
    H --> I["Freeze the selected models and input fingerprints"]
    I --> J["Score both models on test"]
    F --> J
    E --> K["Validation explanation sample"]
    H --> K
    J --> L["Test explanation sample"]
    K --> M["SHAP, LIME, and attention comparisons"]
    L --> M
    I --> N["Local defense demo using DistilBERT"]
```

The split stored in the handoff determines each post’s role. The model inputs use text joined from the original tokens. Those tokens and their rationale masks stay in the handoff so that each explanation can be compared with the corresponding human token positions.

## 3. Technologies Used

| Tool | Role in the project |
| --- | --- |
| Python 3.12 and pandas 3.0.1 | Read the two raw JSON files, validate and transform records, and write JSONL snapshots. |
| scikit-learn 1.8.0 and joblib 1.5.3 | Train the majority reference and TF-IDF pipelines, compute classification metrics, and save the selected baseline. |
| PyTorch 2.10.0 | Fine-tune DistilBERT and run batched inference and attention extraction. |
| Transformers 4.57.6 and Accelerate 1.12.0 | Tokenize posts with offsets, run the training loop, and export the selected checkpoint. |
| SHAP 0.54.1 and LIME 0.2.0.1 | Estimate how original token positions affect the predicted-class score. |
| Matplotlib 3.11.2 | Render token highlights, attention matrices, and summary charts. |
| Python `unittest` | Verify model data, explanation alignment, and the frozen evaluation workflow. |

## 4. Phase I - Data Gathering and Preprocessing

### 4.1 Dataset and Raw Schema

We used the published **HateXplain** corpus. It provides **20,148 English posts** with a three-class label vocabulary and human word highlights. These highlights give us a reference for comparing explanations. The raw post JSON is **12.3 MB**. The separate split file provides the authors’ train, validation, and test IDs. [HateXplain paper](https://arxiv.org/abs/2012.10289) · [Original dataset repository](https://github.com/hate-alert/HateXplain) · [Download the posts](https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json) · [Download the splits](https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/post_id_divisions.json)

| Field within each post | Contents |
| --- | --- |
| `post_id` | Identifier also used as the outer JSON key. |
| `post_tokens` | Ordered list of the original tokens. |
| `annotators` | Three records with annotator ID, label vote, and target groups. |
| `rationales` | Token masks. A 1 marks a selected position and a 0 leaves it unselected. |

This illustrative record shows how the masks line up with the tokens. Both masks select `rude`, the third token, and two votes assign the label `offensive`.

```json
{
  "post_id": "example_twitter",
  "post_tokens": ["that", "was", "rude"],
  "annotators": [
    {"annotator_id": 1, "label": "offensive", "target": []},
    {"annotator_id": 2, "label": "offensive", "target": []},
    {"annotator_id": 3, "label": "normal", "target": []}
  ],
  "rationales": [[0, 0, 1], [0, 0, 1]]
}
```

### 4.2 Preprocessing Pipeline

The pipeline writes one JSONL row per post at every stage. The snapshots show where records were excluded and which data the classifiers receive. [Preprocessing entry point](src/preprocess_hatexplain.py) · [Data-quality report](reports/preprocessing/summary.md) · [Exclusion log](reports/preprocessing/exclusions.jsonl)

![Post counts for all six preprocessing stages, with 919 removed during label resolution and 40 during duplicate handling](reports/preprocessing/figures/stage_row_counts.png)

*Figure 1. Loading and validation keep all 20,148 records. Label resolution and duplicate handling account for the two drops. The final handoff contains 19,189 posts.*

#### 4.2.1 Stage 01 - Load the Corpus

**Input and decision.** Read the published post file and the official split file with pandas. The post JSON’s outer keys become row identifiers, which makes it possible to check the identifier in each record and later attach its split. Keep the original tokens, votes, and masks together.

**Output and result.** The [loaded snapshot](data/preprocessed/01_loaded.jsonl) contains all **20,148** posts. The official split IDs are passed to the validation stage.

#### 4.2.2 Stage 02 - Check Data Quality

**Input and decision.** Check unique post IDs, three valid annotator votes per post, nonempty token lists, official split membership, and whether each mask is binary and matches the number of tokens. Assign the platform from the ID suffix when the suffix identifies Twitter or Gab.

**Output and result.** The [validated snapshot](data/preprocessed/02_validated.jsonl) keeps **20,148** posts and records **19,229** official split assignments. It flags one malformed mask and records the platform as `unknown` for 28 posts. The vote counts show how many labels have a clear majority.

| Highest vote count for one label | Posts |
| --- | ---: |
| 3 of 3 | 9,845 |
| 2 of 3 | 9,384 |
| 1 of 3 | 919 |

#### 4.2.3 Stage 03 - Resolve Labels and Validate Highlights

**Input and decision.** Use a two-of-three majority vote for classification. Record exclusions when the three annotators chose different classes. Filter malformed masks independently so a post with an agreed label can still be used for classification.

```python
votes = posts["annotators"].map(vote_summary)
has_majority = votes.map(lambda vote: vote[1] >= 2)
```

**Output and result.** The [labeled snapshot](data/preprocessed/03_labeled.jsonl) keeps **19,229** labeled posts after removing **919** without a majority. The pipeline removes **one** malformed mask and marks **11,413** posts as having at least one valid highlighted token at this stage.

#### 4.2.4 Stage 04 - Prepare Text and Preserve Token Positions

**Input and decision.** Join tokens with spaces to create the input used by both models. Build a second text column using NFKC Unicode normalization and collapsed whitespace for matching duplicate posts. Keep the original list as the coordinate system for the human and model highlights.

```python
text = posts["post_tokens"].str.join(" ")
prepared = posts.assign(
    text=text,
    text_normalized=text.map(normalize_text),
    token_count=posts["post_tokens"].str.len(),
)
```

**Output and result.** The [text-prepared snapshot](data/preprocessed/04_text_prepared.jsonl) contains **19,229** posts. Normalization changes **44** text rows. Both models use the joined original text.

#### 4.2.5 Stage 05 - Clean the Splits

**Input and decision.** Group posts by identical normalized text. When a group crosses splits, give priority to test, then validation, then training. Inside training, keep one copy when labels agree and exclude the training group when its labels conflict. All official test IDs are retained.

**Output and result.** The [split-cleaned snapshot](data/preprocessed/05_split_cleaned.jsonl) contains **19,189** posts. Seven duplicate groups crossed split boundaries. The procedure removed nine lower-priority rows, twelve repeated training rows with matching labels, and nineteen training rows with conflicting labels. One duplicate group remains within a held-out split.

#### 4.2.6 Stage 06 - Profile Lengths and Export the Handoff

**Input and decision.** Use the cleaned training split to compute the 1.5×IQR fences, then apply the same thresholds across all three splits. The training quartiles are 12 and 34 tokens, giving an IQR of 22 and fences of −21 and 67. Keep the flagged posts and record their length status.

**Output and result.** The [model handoff](data/preprocessed/06_model_handoff.jsonl) keeps all **19,189** split-cleaned posts and flags **four** unusual lengths. It contains the final label, split, model text, tokens, and rationale masks needed downstream.

| Split | Hate speech | Normal | Offensive | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,743 | 6,229 | 4,372 | 15,344 |
| Validation | 593 | 780 | 548 | 1,921 |
| Test | 594 | 782 | 548 | 1,924 |

## 5. Phases II and III - Model Training and Benchmarking

### 5.1 Shared Evaluation Protocol

All candidates fit on the same **15,344 training posts** and use the same **1,921 validation posts** for comparison or checkpoint selection. The **1,924 official test posts** are used for the final evaluation in Section 6. Prediction files use the label order `hatespeech`, `normal`, `offensive`.

| Metric | How to read it |
| --- | --- |
| Accuracy | Fraction of all posts classified correctly. |
| Precision for a class | Fraction of predictions for that class that are correct. |
| Recall for a class | Fraction of actual posts in that class found by the model. |
| Class F1 | Harmonic mean of precision and recall for a class. |
| Macro-F1 | Average of the three class F1 scores, giving each class equal weight. |
| Confusion matrix | Counts by actual class (rows) and predicted class (columns). |

We select by macro-F1 because a detector should perform across all three classes. Accuracy is also useful for reporting the total number of correct predictions. The per-class scores and confusion matrix show which errors contribute to those overall results.

### 5.2 Validation Benchmark

| Configuration | Macro-F1 | Accuracy | Hate-speech recall |
| --- | ---: | ---: | ---: |
| Majority-class reference | 0.1925 | 0.4060 | 0.0000 |
| Unigram TF-IDF | 0.6292 | 0.6471 | 0.6897 |
| Unigram and bigram TF-IDF | 0.6288 | 0.6486 | 0.6880 |
| DistilBERT, epoch 2 | 0.6827 | 0.6913 | 0.7875 |

[Baseline validation report](reports/modeling/summary.md) · [DistilBERT validation report](reports/modeling/distilbert/summary.md)

### 5.3 Model-by-Model Results

#### 5.3.1 Majority-Class Reference

The dummy classifier predicts the most frequent training label for every post. In this dataset it predicts `normal`, the label of **6,229** training posts. This gives a reference for how far a model gets using class frequency alone. It reaches **0.4060** validation accuracy and correctly retrieves zero hate-speech or offensive posts.

#### 5.3.2 Unigram TF-IDF Logistic Regression

The pipeline assigns a TF-IDF weight to each single-word feature. Words that appear frequently in a post and occur in fewer training documents receive more weight. A logistic regression classifier uses the resulting sparse features to estimate the three class probabilities. The vectorizer fits inside the training pipeline, so the validation text is transformed using the training vocabulary and weights.

```python
def make_tfidf_model(ngram_range: tuple[int, int] = (1, 1)) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=str.split,
                    token_pattern=None,
                    lowercase=False,
                    min_df=2,
                    ngram_range=ngram_range,
                ),
            ),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000)),
        ]
    )
```

We use whitespace tokenization, the supplied casing, a minimum document frequency of 2, and logistic regression with `C=1.0` and `max_iter=1000`. With `ngram_range=(1, 1)`, it scores **0.6292** validation macro-F1 and makes **166** direct swaps between hate speech and offensive language.

#### 5.3.3 Unigram and Bigram TF-IDF Logistic Regression

Setting `ngram_range=(1, 2)` adds adjacent two-word features to that same pipeline. This tests whether short phrases help with the differences between the two sensitive classes. The run reaches slightly higher validation accuracy at **0.6486**, with **0.6288** macro-F1 and **171** direct hate-speech/offensive swaps. The unigram model wins on the primary selection metric and is saved as the baseline. [Baseline pipeline](src/modeling/baseline.py) · [Training script](src/train_baseline.py)

#### 5.3.4 DistilBERT

DistilBERT represents each subword in context, so the classifier can use surrounding words when interpreting a token. We fine-tuned the base uncased model at revision `12040ac` on the joined original text. The fast tokenizer uses a **128-subword limit**, including special tokens, and each batch is padded to its longest sequence. The run recorded one truncated training post and zero truncated validation posts.

| Setting | Reported run |
| --- | --- |
| Epochs | 2 |
| Seed and learning rate | 42 and 2e-5 |
| Device and precision | CUDA on RTX 3050 Ti, FP16 |
| Batch and gradient accumulation | 4 posts per batch, 4 batches per update |
| Selection criterion | Highest validation macro-F1 |

| Epoch | Validation macro-F1 | Accuracy | Validation loss |
| --- | ---: | ---: | ---: |
| 1 | 0.6720 | 0.6809 | 0.7290 |
| 2 | 0.6827 | 0.6913 | 0.7226 |

Epoch **2** is the selected checkpoint. On validation, it raises macro-F1 by **0.0535** over the unigram baseline and reduces direct hate-speech/offensive swaps from **166 to 163**. We verified the original saved baseline and DistilBERT against their recorded validation predictions before scoring test. [Transformer training](src/train_transformer.py) · [Frozen evaluation protocol](reports/final/protocol.json)

## 6. Phases IV and V - Explainability, Final Evaluation, and Demo

### 6.1 Explanation Target and Token Alignment

SHAP and LIME receive the probability of the class DistilBERT predicted for the original post. When the model makes an error, the explanation still addresses that prediction. The human row comes from the annotators, so it refers to the annotated class.

The explanation unit is an **original token position**. For example, two occurrences of the same word can get different scores. DistilBERT works with subwords, so the attention method uses the tokenizer’s character offsets to map them back to the original words. All three model explanation rows can then be compared with the human mask on the same positions.

### 6.2 SHAP

Permutation SHAP estimates how much each original position contributes to the predicted-class probability. The reference is the post with all positions masked. It measures score changes as positions become visible in different orders and averages those changes. The run uses **five permutation passes** with seed **42**.

```python
background = np.zeros((1, size), dtype=bool)
explainer = shap.PermutationExplainer(
    score_visible_tokens, shap.maskers.Independent(background), seed=SEED
)
```

The script checks that the reference probability plus the sum of the contributions reconstructs the original predicted-class probability within numerical tolerance. Positive and negative scores show support for and opposition to that class. [SHAP implementation](src/modeling/explainability/shap_method.py)

### 6.3 LIME

LIME builds variations of the post by masking positions, gathers DistilBERT’s probabilities for those variations, and fits a local linear model for the predicted class. The fitted weights give each position a signed score. The run uses **256 perturbations**, seed **42**, and `bow=False` to keep repeated word occurrences independent.

```python
result = explainer.explain_instance(
    post.text, predict, labels=(post.target_index,),
    num_features=len(post.tokens), num_samples=LIME_SAMPLES,
)
```

The script checks that the resulting weights cover every original position. [LIME implementation](src/modeling/explainability/lime_method.py)

### 6.4 Attention

We average the attention heads in the final layer and take the row for the classification token `[CLS]`. That row contains weights over the tokens that the classification token attends to. We sum the weights of subwords belonging to the same original token and normalize the resulting position scores.

```python
weights = last_layer_average(details)[0]
spans = original_token_spans(tokens)
scores = np.zeros(len(tokens), dtype=float)
```

The heatmap shows the full subword-to-subword matrix from that layer. The token comparison plots show the projected `[CLS]` weights as a single row. The masking experiment measures how sensitive the predicted class is to the highly ranked positions. [Attention implementation](src/modeling/explainability/attention_method.py)

### 6.5 Fixed Sampling and Explanation Metrics

We used the same five groups and seed **42** for validation and test. Candidates are sorted by post ID before sampling. Test candidates are restricted to posts that fit the 128-subword input limit without truncation. Each group reached its quota on each split.

| Group | Validation | Test | Used for human-token F1 |
| --- | ---: | ---: | --- |
| Correct hate-speech prediction with highlights | 10 | 10 | Yes |
| Correct offensive prediction with highlights | 10 | 10 | Yes |
| Correct normal prediction | 6 | 6 | |
| Hate speech predicted as offensive | 2 | 2 | |
| Offensive predicted as hate speech | 2 | 2 | |
| **Total** | **30** | **30** | **20 posts per split** |

**Human-token F1** uses the **20 human-reference posts per split**. An original token enters the human set when at least half of the available rationale masks mark it. For each explanation method we take the same number of highest-ranked positions as there are human highlights. Token F1 measures the overlap between those two sets.

**Masking sensitivity** uses **all 30 sampled posts per split**. We replace up to five of the highest-ranked positions with `[MASK]` and measure the drop in the predicted-class probability. The reference is the mean drop from ten equally sized random masks, shared across the three methods on each post. Subtracting that reference gives the improvement over random masking.

```python
def mask_text(tokens: list[str], hidden_positions, mask_token: str) -> str:
    hidden = set(hidden_positions)
    return " ".join(
        mask_token if position in hidden else token
        for position, token in enumerate(tokens)
    )
```

Masking by index keeps duplicate word occurrences independent. [Sampling code](src/modeling/explainability/samples.py) · [Masking evaluation](src/modeling/explainability/evaluation.py)

### 6.6 Explanation Results

Probability drops in the table are in probability units. For example, **0.2540** represents **25.4 percentage points**.

| Split | Method | Mean human-token F1 | Mean top-position drop | Mean random drop | Drop above random |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | SHAP | 0.8128 | 0.5321 | 0.2489 | 0.2833 |
| Validation | LIME | 0.8194 | 0.5210 | 0.2489 | 0.2721 |
| Validation | Attention | 0.7969 | 0.4440 | 0.2489 | 0.1952 |
| Test | SHAP | 0.8986 | 0.4933 | 0.2393 | 0.2540 |
| Test | LIME | 0.7958 | 0.4886 | 0.2393 | 0.2493 |
| Test | Attention | 0.6992 | 0.4513 | 0.2393 | 0.2120 |

LIME had the highest mean human-token F1 on validation. SHAP led on test and had the largest mean drop above random on both splits. These results describe the fixed samples and the chosen masking procedure. [Validation comparison](reports/explainability/summary.md) · [Test comparison](reports/final/explanations/summary.md)

### 6.7 Official Test Evaluation

We scored the two frozen classifiers on the **same 1,924 official test posts**. Each classifier produced one prediction per ID, with probabilities in the same three-class order.

| Model | Test macro-F1 | Test accuracy | Hate speech predicted as offensive | Offensive predicted as hate speech | Total direct swaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unigram TF-IDF | 0.6521 | 67.15% | 71 | 94 | 165 |
| DistilBERT | 0.6827 | 69.33% | 88 | 103 | 191 |

![Side-by-side confusion matrices using the same count scale, with the two hate-speech and offensive misclassifications outlined](reports/final/figures/test_confusion_matrices.png)

*Figure 2. Rows show the annotated class and columns show the prediction. The outlined cells show each direction of direct hate-speech/offensive confusion. Both matrices sum to 1,924.*

| Test label | TF-IDF recall | DistilBERT recall | TF-IDF F1 | DistilBERT F1 |
| --- | ---: | ---: | ---: | ---: |
| Hate speech | 0.7391 | 0.7912 | 0.7409 | 0.7749 |
| Normal | 0.7903 | 0.7391 | 0.7258 | 0.7434 |
| Offensive | 0.4288 | 0.5219 | 0.4896 | 0.5296 |

DistilBERT recovered more of the true hate-speech and offensive posts. In particular, the number of hate-speech posts predicted as normal fell from **84 to 36**, and the number of offensive posts predicted as normal fell from **219 to 159**. It made more direct swaps between hate speech and offensive language, and it assigned the offensive label to more normal posts, **158 versus 106**. These shifts explain why the overall score and the direct swap count both increased.

The paired comparison shows that both models got **1,121** posts right and missed **419**. DistilBERT got **213** right that TF-IDF missed, while TF-IDF got **171** right that DistilBERT missed. [Test report](reports/final/summary.md) · [Full metrics and matrices](reports/final/classification_metrics.json) · [Per-post test predictions](reports/final/classification_predictions.jsonl)

### 6.8 Test Examples and Attention Heatmap

Each numbered column in the token plots is one original position. Green shows human highlights. In the SHAP and LIME rows, red indicates support for the prediction and blue indicates opposition. Darker purple indicates higher attention weight. Color intensity is scaled separately for each method within the figure.

#### 6.8.1 Correct Hate-Speech Prediction

![Human and model token highlights for a correctly classified hate-speech post](reports/final/explanations/figures/correct_hatespeech.png)

*Figure 3. DistilBERT predicted hate speech with 80.3% probability. SHAP recovered both human-highlighted positions at the two-token cutoff. LIME and attention each recovered one.*

#### 6.8.2 Correct Offensive Prediction

![Human and model token highlights for a correctly classified offensive post](reports/final/explanations/figures/correct_offensive.png)

*Figure 4. DistilBERT predicted offensive with 49.9% probability, the highest of its three scores. All three methods recovered the 19 human-highlighted positions at that cutoff.*

#### 6.8.3 Hate Speech Predicted as Offensive

![Human highlights for a hate-speech post and the model highlights for its offensive prediction](reports/final/explanations/figures/hatespeech_as_offensive.png)

*Figure 5. The annotated class is hate speech. DistilBERT assigned 54.4% to offensive, so SHAP and LIME explain the score for offensive.*

#### 6.8.4 Offensive Predicted as Hate Speech

![Human highlights for an offensive post and the model highlights for its hate-speech prediction](reports/final/explanations/figures/offensive_as_hatespeech.png)

*Figure 6. The annotated class is offensive. DistilBERT assigned 84.2% to hate speech. Masking the five highest-ranked SHAP positions reduced that score by 72.9 percentage points on this post.*

#### 6.8.5 Final-Layer Attention Heatmap

![Final DistilBERT layer attention from each attending subword to each attended subword](reports/final/explanations/figures/attention_heatmap.png)

*Figure 7. The heatmap is from Figure 3’s post. Rows are attending tokens and columns are attended tokens. The token plot’s attention row is derived from the `[CLS]` row after combining subword weights.*

### 6.9 Local Defense Demo

The demo accepts one post, prints its predicted class and all three probabilities, and reports up to five ranked original positions for each explanation method. It saves a three-row PNG to `artifacts/modeling/demo/prediction.png`. It checks for empty text and for input beyond the 128-subword limit, including special tokens. [Demo script](src/predict_post.py)

For `kind words, kind reply`, the model predicts `normal` with probability **0.948305**. The two occurrences of `kind` are scored independently.

| Original position | Word | SHAP | LIME | Attention |
| ---: | --- | ---: | ---: | ---: |
| 1 | kind | +0.166615 | +0.126537 | 0.207212 |
| 3 | kind | +0.127007 | +0.106246 | 0.210969 |

## 7. How to Run

### 7.1 Set Up Python and Dependencies

Use **Python 3.12** and Windows PowerShell. Run commands from the repository root. For a fresh checkout, the Git configuration below preserves the bytes used for the frozen input fingerprints.

```powershell
git clone -c core.autocrlf=false https://github.com/floriansaqipi/NLP_HSD_2026_GR1.git
Set-Location NLP_HSD_2026_GR1
py -3.12 -m venv .venv
```

The reported run used a CUDA 12.8 build of PyTorch 2.10.0. For that setup on a compatible NVIDIA GPU, install the CUDA wheel before the requirements. [PyTorch 2.10.0 installation options](https://pytorch.org/get-started/previous-versions/#v2100)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the pinned dependencies for your setup. [Project requirements](requirements-explainability.txt)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-explainability.txt
```

### 7.2 Rebuild the Data and Train the Models

Use a separate checkout for a training run. These entry points write the stage snapshots, validation reports, and model artifacts to that checkout. The two raw JSON files are in `data/raw/`.

```powershell
.\.venv\Scripts\python.exe src/preview_hatexplain.py
.\.venv\Scripts\python.exe src/preprocess_hatexplain.py
.\.venv\Scripts\python.exe src/train_baseline.py
.\.venv\Scripts\python.exe src/train_transformer.py --smoke
.\.venv\Scripts\python.exe src/train_transformer.py
```

The preview reads ten posts. The transformer smoke run checks four training steps. The full run expects an unused DistilBERT export directory and selects its checkpoint on validation. The following commands rescore a saved checkpoint on validation and regenerate the three validation explanation reports.

```powershell
.\.venv\Scripts\python.exe src/train_transformer.py --evaluate-only
.\.venv\Scripts\python.exe src/explain_distilbert.py
```

### 7.3 Replay the Frozen Test Run

Get the original model artifacts from the project team. Place the baseline at `artifacts/modeling/baseline.joblib` and the full DistilBERT export, including the weights, tokenizer, and run metadata, in `artifacts/modeling/distilbert/`. The evaluator checks both models, the source data and split inputs, and the validation reports against the recorded SHA-256 fingerprints. Use the committed inputs and the matching saved checkpoints for replay. [Frozen protocol](reports/final/protocol.json)

```powershell
.\.venv\Scripts\python.exe src/evaluate_final.py
```

This writes the classifier predictions, metrics, and explanation artifacts under `reports/final/`. The CPU option is `--cpu`.

### 7.4 Run the Demo and Tests

The demo uses the DistilBERT export and also accepts `--cpu`.

```powershell
.\.venv\Scripts\python.exe src/predict_post.py --text "kind words, kind reply"
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## 8. Final Outputs of Completed Phases

| Phase | Main outputs |
| --- | --- |
| I. Preprocessing | [Six snapshots](data/preprocessed), [model handoff](data/preprocessed/06_model_handoff.jsonl), [quality report](reports/preprocessing/summary.md), and [exclusion log](reports/preprocessing/exclusions.jsonl). |
| II. Baseline benchmarking | [Validation metrics](reports/modeling/metrics.json) and [prediction rows](reports/modeling/validation_predictions.jsonl), plus the local baseline artifact. |
| III. Transformer training | [Checkpoint selection and validation metrics](reports/modeling/distilbert/metrics.json) and [DistilBERT validation predictions](reports/modeling/distilbert/validation_predictions.jsonl), plus the local model and tokenizer. |
| IV. Explanations | [Validation sample](reports/explainability/sample.jsonl), [masking results](reports/explainability/masking_results.jsonl), and [figures and token scores](reports/explainability). |
| V. Final test and demo | [Test sample](reports/final/explanations/sample.jsonl), [test masking results](reports/final/explanations/masking_results.jsonl), [test explanation figures and scores](reports/final/explanations), and the [classifier reports and predictions](reports/final). |

## 9. Final Conclusion and Future Work

DistilBERT improved macro-F1 on the 1,924 official test posts from **0.6521 to 0.6827**. It also increased direct hate-speech/offensive misclassifications from **165 to 191**. Together, those results show why the overall score and the specific errors both matter when assessing a moderation classifier.

The explanation comparison adds a way to inspect those predictions. SHAP had the highest overlap with human highlights on the test sample and the largest probability drop above random masking on both splits. LIME led on human overlap in validation. The explanation results cover 30 posts per split, with human overlap measured on 20 correctly classified posts per split. The error figures show which positions stand out for a wrong prediction and how that differs from the annotators’ highlights.

A larger stratified sample could show how stable the explanation rankings are. Further tests could also examine whether the error pattern varies by platform or targeted group, and whether the masking conclusions hold when we change how words are hidden.

## 10. Contributors

- [Florian Saqipi](https://github.com/floriansaqipi)
- [Adonis Xhemajli](https://github.com/adonisthedev)

## 11. Acknowledgments

- Prof. Asst. Dr. Mërgim H. Hoti and teaching assistant MSc Blend Berisha for the Natural Language Processing course at the University of Prishtina.
- The HateXplain authors and annotators for making the data, split assignments, and human rationales available. [HateXplain project](https://github.com/hate-alert/HateXplain)
