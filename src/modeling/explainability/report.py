"""Format the validation comparison and link to the example figures."""

from .evaluation import METHODS, RANDOM_MASKS, TOKENS_TO_MASK
from .samples import SAMPLE_GROUPS

FIGURE_GROUPS = tuple(
    group for group, actual, _, _ in SAMPLE_GROUPS if actual != "normal"
)
METHOD_NAMES = {"shap": "SHAP", "lime": "LIME", "attention": "Attention"}


def summarize(metrics: dict) -> str:
    methods = metrics["methods"]
    lines = [
        "# HateXplain explanation comparison",
        "",
        f"All three methods explain DistilBERT's predicted class on the same "
        f"{metrics['sample_posts']} validation posts.",
        "",
        "| Method | Human-reference posts | Mean token F1 | Masked posts | "
        "Mean probability drop | Mean random drop | Drop above random |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = methods[method]
        lines.append(
            f"| {METHOD_NAMES[method]} | {row['human_posts']} | {row['mean_human_token_f1']:.4f} | "
            f"{row['masking_posts']} | {row['mean_probability_drop']:+.4f} | "
            f"{row['mean_random_drop']:+.4f} | {row['mean_drop_over_random']:+.4f} |"
        )

    best_agreement = max(METHODS, key=lambda name: methods[name]["mean_human_token_f1"])
    best_sensitivity = max(METHODS, key=lambda name: methods[name]["mean_drop_over_random"])
    lines.extend(
        [
            "",
            f"**{METHOD_NAMES[best_agreement]}** had the highest overlap with human highlights "
            f"({methods[best_agreement]['mean_human_token_f1']:.4f} mean token F1).",
            f"**{METHOD_NAMES[best_sensitivity]}** had the largest mean probability drop "
            f"above random ({methods[best_sensitivity]['mean_drop_over_random']:+.4f}).",
            "",
            "## How we measured it",
            "",
            "- **Human agreement.** On correctly classified hate-speech and offensive posts, "
            "a token counts as highlighted if at least half of the available annotators "
            "selected it. Each method ranks the same number of token positions.",
            f"- **Score sensitivity.** Replace up to {TOKENS_TO_MASK} top-ranked tokens with "
            f"`{metrics['mask_token']}` and measure the drop in the predicted-class probability. "
            f"Compare with the average drop from {RANDOM_MASKS} equally sized random masks "
            "shared by all methods.",
            "- **Attention.** Use the final-layer CLS row averaged across heads and sum its "
            "subword weights into the original token positions.",
            "",
            "## Example figures",
            "",
        ]
    )
    labels = {
        "correct_hatespeech": "Correct hate-speech prediction",
        "correct_offensive": "Correct offensive prediction",
        "hatespeech_as_offensive": "Hate speech predicted as offensive",
        "offensive_as_hatespeech": "Offensive predicted as hate speech",
    }
    lines.extend(f"- [{labels[group]}](figures/{group}.png)" for group in FIGURE_GROUPS)
    lines.extend(
        [
            "- [Final-layer attention heatmap for the correct hate-speech example](figures/attention_heatmap.png)",
            "",
            "On error examples, human highlights refer to the annotated class and "
            "SHAP and LIME explain the model's predicted class.",
            "Characters unavailable in the plot font appear as their Unicode code points.",
        ]
    )
    return "\n".join(lines) + "\n"
