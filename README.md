# NLP_HSD_2026_GR1

## To-do

- [x] Find a labeled dataset with enough posts to train and test our hate speech detector. It should help us check which words drive predictions and give us some data to clean and prepare.

### Datasets we looked at

- **HateXplain** has about 20k posts with word highlights. Some posts repeat or have disputed labels.
- **Contextual Abuse Dataset** has about 26.5k Reddit entries with highlights and reply context. The threads take extra work to piece together.
- **Measuring Hate Speech** has about 39.6k comments and detailed ratings. We would have to evaluate explanations without human word highlights.

### What we could test

Before we pick a dataset, all three of us should look at each option and note which experiments we could run.

- **HateXplain** lets us see how often the model confuses offensive posts with hate speech. We can also compare the words it highlights with the ones people picked.
- **Contextual Abuse Dataset** gives us a way to test whether reading the parent comment helps. We can also check if the model wrongly flags replies that push back against hate.
- **Measuring Hate Speech** lets us compare how people rated the same comment. We can also try different hate speech score cutoffs and see which comments get flagged.

### Dataset we picked

We chose **HateXplain**. It has 20,148 English posts from Twitter and Gab, with annotator votes for hate speech, offensive, or normal. It also includes which groups were targeted and which words people highlighted when labeling a post.

The word highlights are the main reason we picked it. We can train and test the detector, compare SHAP and LIME with what people highlighted, and look at attention maps for the same posts. There is still some prep work to do. We need to handle split votes, check for duplicates across splits, and make sure the highlights still line up after cleaning.

[Download the dataset JSON](https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json) · [Download the train, validation, and test splits](https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/post_id_divisions.json) · [Dataset documentation](https://github.com/hate-alert/HateXplain/blob/master/Data/README.md)
