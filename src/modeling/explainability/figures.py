"""Save standalone PNG figures for the explanation report."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import findfont
from matplotlib.ft2font import FT2Font

from .attention_method import last_layer_average
from .samples import Example


def save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        FigureCanvasAgg(figure)
        figure.savefig(temporary, dpi=160, bbox_inches="tight")
        temporary.replace(path)


def display_tokens(tokens: list[str]) -> list[str]:
    glyphs = FT2Font(findfont("DejaVu Sans")).get_charmap()
    return [
        "".join(char if ord(char) in glyphs else f"[U+{ord(char):04X}]" for char in token)
        for token in tokens
    ]


def write_attention_heatmap(path: Path, details: dict) -> None:
    labels = display_tokens(details["tokens"])
    positions = range(len(labels))
    width = max(7.0, 2.7 + len(labels) * 0.24)
    with rc_context({"font.family": "DejaVu Sans", "text.parse_math": False}):
        figure = Figure(figsize=(width, width), layout="constrained")
        axes = figure.subplots()
        image = axes.imshow(last_layer_average(details), cmap="viridis", vmin=0)
        axes.set_xticks(positions, labels=labels, rotation=90, fontsize=8)
        axes.set_yticks(positions, labels=labels, fontsize=8)
        axes.set_xlabel("Attended token (key)")
        axes.set_ylabel("Attending token (query)")
        axes.set_title("DistilBERT final-layer attention")
        figure.colorbar(image, ax=axes, shrink=0.8, label="Mean attention across heads")
        save_figure(figure, path)


def signed_intensity(scores: list[float]) -> np.ndarray:
    values = np.asarray(scores)
    scale = np.abs(values).max()
    return values / scale if scale else values


def write_token_figure(path: Path, post: Example, scores: dict) -> None:
    attention = np.asarray(scores["attention"])
    color_rows = [
        colormaps["RdBu_r"]((signed_intensity(scores["shap"]) + 1) / 2),
        colormaps["RdBu_r"]((signed_intensity(scores["lime"]) + 1) / 2),
        colormaps["Purples"](attention / attention.max()),
    ]
    row_labels = ["SHAP", "LIME", "Attention"]
    title = f"Predicted {post.predicted_label} ({post.probabilities[post.target_index]:.1%})"
    if post.true_label is not None:
        human = np.zeros(len(post.tokens))
        human[post.human_positions] = 1
        color_rows.insert(0, colormaps["Greens"](human * 0.7))
        row_labels.insert(0, "Human highlights")
        title = f"Annotated {post.true_label} · {title}"
    colors = np.stack(color_rows)
    labels = [
        f"{index}. {token}" for index, token in enumerate(display_tokens(post.tokens), start=1)
    ]
    columns = min(26, len(labels))
    block_starts = range(0, len(labels), columns)
    width = max(8.5, 2.2 + columns * 0.42)
    height = 0.9 + len(block_starts) * (2.3 + max(map(len, labels)) * 0.08)
    with rc_context({"font.family": "DejaVu Sans", "text.parse_math": False}):
        figure = Figure(figsize=(width, height), layout="constrained")
        panels = figure.subplots(nrows=len(block_starts), squeeze=False)[:, 0]
        figure.suptitle(title)
        for axes, start in zip(panels, block_starts, strict=True):
            block_labels = labels[start : start + columns]
            axes.imshow(
                colors[:, start : start + columns], aspect="auto", interpolation="none"
            )
            axes.set_yticks(range(len(row_labels)), labels=row_labels)
            axes.set_xticks(range(len(block_labels)), labels=block_labels, rotation=90, fontsize=8)
            axes.set_xlim(-0.5, columns - 0.5)
        panels[-1].set_xlabel(
            "Original token positions\n"
            "SHAP and LIME: red supports, blue opposes. "
            "Attention: darker purple means more weight.\n"
            "Color intensity is scaled within each method."
        )
        save_figure(figure, path)
