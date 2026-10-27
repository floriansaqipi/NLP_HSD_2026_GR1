# NLP_HSD_2026_GR1

## To-do

- [ ] Find a labeled dataset with enough posts to train and test our hate speech detector. It should help us check which words drive predictions and give us some data to clean and prepare.

### Datasets we looked at

- **HateXplain** has about 20k posts with word highlights. Some posts repeat or have disputed labels.
- **Contextual Abuse Dataset** has about 26.5k Reddit entries with highlights and reply context. The threads take extra work to piece together.
- **Measuring Hate Speech** has about 39.6k comments and detailed ratings. We would have to evaluate explanations without human word highlights.

### What we could test

Before we pick a dataset, all three of us should look at each option and note which experiments we could run.

- **HateXplain** lets us see how often the model confuses offensive posts with hate speech. We can also compare the words it highlights with the ones people picked.
- **Contextual Abuse Dataset** gives us a way to test whether reading the parent comment helps. We can also check if the model wrongly flags replies that push back against hate.
- **Measuring Hate Speech** lets us compare how people rated the same comment. We can also try different hate speech score cutoffs and see which comments get flagged.
