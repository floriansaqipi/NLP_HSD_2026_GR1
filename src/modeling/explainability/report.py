"""Format the explanation comparison and link to the example figures."""

from .evaluation import METHODS, RANDOM_MASKS, TOKENS_TO_MASK
from .samples import SAMPLE_GROUPS

FIGURE_GROUPS = tuple(
    group for group, actual, _, _ in SAMPLE_GROUPS if actual != "normal"
)
METHOD_NAMES = {"shap": "SHAP", "lime": "LIME", "attention": "Attention"}
GROUP_NAMES = {
    "correct_hatespeech": "Correct hate-speech prediction",
    "correct_offensive": "Correct offensive prediction",
    "correct_normal": "Correct normal prediction",
    "hatespeech_as_offensive": "Hate speech predicted as offensive",
    "offensive_as_hatespeech": "Offensive predicted as hate speech",
}


def formatted_score(value: float | None, specification: str) -> str:
    return "—" if value is None else format(value, specification)


def summarize(metrics: dict) -> str:
    methods = metrics["methods"]
    split_name = "validation" if metrics["split"] == "val" else metrics["split"]
    lines = [
        "# HateXplain explanation comparison",
        "",
        f"All three methods explain DistilBERT's predicted class on the same "
        f"{metrics['sample_posts']} {split_name} posts.",
        "",
        "| Method | Human-reference posts | Mean token F1 | Masked posts | "
        "Mean probability drop | Mean random drop | Drop above random |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = methods[method]
        f1 = formatted_score(row["mean_human_token_f1"], ".4f")
        drops = [
            formatted_score(row[key], "+.4f")
            for key in ("mean_probability_drop", "mean_random_drop", "mean_drop_over_random")
        ]
        lines.append(
            f"| {METHOD_NAMES[method]} | {row['human_posts']} | {f1} | "
            f"{row['masking_posts']} | {' | '.join(drops)} |"
        )

    lines.append("")
    agreement = {
        name: row["mean_human_token_f1"] for name, row in methods.items() if row["human_posts"]
    }
    if agreement:
        best = max(agreement, key=agreement.__getitem__)
        lines.append(
            f"**{METHOD_NAMES[best]}** had the highest overlap with human highlights "
            f"({agreement[best]:.4f} mean token F1)."
        )
    if metrics["sample_posts"]:
        best = max(METHODS, key=lambda name: methods[name]["mean_drop_over_random"])
        lines.append(
            f"**{METHOD_NAMES[best]}** had the largest mean probability drop "
            f"above random ({methods[best]['mean_drop_over_random']:+.4f})."
        )

    groups = metrics.get("sample_groups")
    shown_groups = set(FIGURE_GROUPS)
    if groups is not None:
        shown_groups = {row["group"] for row in groups if row["sampled"]}
        lines.extend([
            "",
            "## Test sample",
            "",
            "Posts fit the 128-subword limit without truncation. Sampling used seed 42 "
            "and included up to the quota for each group.",
            "",
            "| Group | Selected | Quota |",
            "|---|---:|---:|",
        ])
        lines.extend(
            f"| {GROUP_NAMES[row['group']]} | {row['sampled']} | {row['quota']} |"
            for row in groups
        )
    lines.extend(
        [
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
        ]
    )

    figure_links = [
        f"- [{GROUP_NAMES[group]}](figures/{group}.png)"
        for group in FIGURE_GROUPS if group in shown_groups
    ]
    if "correct_hatespeech" in shown_groups:
        figure_links.append(
            "- [Final-layer attention heatmap for the correct hate-speech example](figures/attention_heatmap.png)"
        )
    if figure_links:
        lines.extend([
            "", "## Example figures", "", *figure_links, "",
            "On error examples, human highlights refer to the annotated class and "
            "SHAP and LIME explain the model's predicted class.",
            "Characters unavailable in the plot font appear as their Unicode code points.",
        ])
    return "\n".join(lines) + "\n"
