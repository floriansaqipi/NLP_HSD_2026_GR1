# HateXplain preprocessing

## Data quality

Validated 20,148 posts and 19,229 official assignments.
Found 1 rationale masks with invalid length or values.

Majority labels by platform

```text
         hatespeech  no majority  normal  offensive
gab            5227          670    2044       3152
twitter         699          249    5756       2323
unknown           9            0      14          5
```

Votes for the most common label per post

```text
vote_agreement
1     919
2    9384
3    9845
```

Rationale coverage before cleaning

```text
rationale_status
highlighted    11412
missing         8733
empty              2
invalid            1
```

## Labels and human highlights

Kept 19,229 posts with at least two matching votes.
Excluded 919 posts with three different votes.
Removed 1 malformed rationale masks.
Kept 11,413 posts with a valid highlight.

```text
label
normal        7814
hatespeech    5935
offensive     5480
```

## Text preparation

Joined the original tokens with spaces to create the default model text.
NFKC and whitespace normalization changed 44 text rows.
The original tokens still define the positions of human highlights.

## Duplicate handling

Found 7 groups crossing official splits.
Used test, then validation, then training to decide which split keeps the text.
Removed 9 lower-priority rows.
Removed 12 repeated training rows with matching labels.
Removed 19 training rows with conflicting labels.
Kept 1 duplicate groups within a single held-out split.

```text
split
train    15344
test      1924
val       1921
```
