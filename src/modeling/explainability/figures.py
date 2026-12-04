"""Save standalone PNG figures for the explanation report."""

from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .attention_method import last_layer_average


def save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        FigureCanvasAgg(figure)
        figure.savefig(temporary, dpi=160, bbox_inches="tight")
        temporary.replace(path)


def write_attention_heatmap(path: Path, details: dict) -> None:
    labels = details["tokens"]
    positions = range(len(labels))
    width = max(7.0, 2.7 + len(labels) * 0.24)
    with rc_context({"text.parse_math": False}):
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
