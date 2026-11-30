from __future__ import annotations

import csv
import html
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "paper_outputs" / "figures"
SOURCE = ROOT / "CONFERENCE_PAPER_RENDERED.md"
OUTPUT = ROOT / "SmartTour_Final_Submission_Final_Format_Updated.pdf"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 240,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def add_box(ax, xy, width, height, text, facecolor="#edf3f8", fontsize=9):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.04",
        facecolor=facecolor,
        edgecolor="#38536b",
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#182b3a",
        wrap=True,
    )
    return (x, y, width, height)


def connect(ax, first, second, color="#526d82", rad=0.0):
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    start = (x1 + w1, y1 + h1 / 2)
    end = (x2, y2 + h2 / 2)
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.3,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)


def connect_down(ax, first, second, color="#526d82"):
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    arrow = FancyArrowPatch(
        (x1 + w1 / 2, y1),
        (x2 + w2 / 2, y2 + h2),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.3,
        color=color,
    )
    ax.add_patch(arrow)


def create_framework() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    data = add_box(
        ax,
        (0.3, 5.0),
        2.5,
        0.85,
        "10-site destination data\nThree provenance classes",
        "#e7f0f8",
        8,
    )
    audit = add_box(
        ax,
        (3.55, 5.0),
        2.5,
        0.85,
        "Validate provenance\nSelect 1,005 source-file records",
        "#edf3f8",
        8,
    )
    prep = add_box(
        ax,
        (6.8, 5.0),
        4.5,
        0.85,
        "Within-site evaluation\n10 seeds • 80/20 split • fit normalization on train only",
        "#edf3f8",
        8,
    )
    correlation = add_box(
        ax,
        (0.45, 3.55),
        4.5,
        0.9,
        "Pearson correlation matrix\n13 indicators + formula-derived STP",
        "#eaf2fa",
        8,
    )
    formula = add_box(
        ax,
        (6.85, 3.55),
        4.5,
        0.9,
        "Six-component STP calculation\nTraining-fitted min-max • fixed weights",
        "#f3eefb",
        8,
    )
    stp_eval = add_box(
        ax,
        (0.45, 1.85),
        4.5,
        0.9,
        "STP formula reconstruction\nBaselines + regression/tree models",
        "#f3eefb",
        8,
    )
    demand = add_box(
        ax,
        (6.85, 1.85),
        4.5,
        0.9,
        "Annual-demand comparison\n12 non-crowd indicators • model metrics",
        "#eaf5ee",
        8,
    )
    result = add_box(
        ax,
        (3.6, 0.3),
        4.8,
        0.75,
        "Report correlations, actual vs predicted STP, model metrics,\nrank sensitivity, and limitations",
        "#fff4df",
        8,
    )

    connect(ax, data, audit)
    connect(ax, audit, prep)
    links = [
        ((4.8, 5.0), (2.7, 4.45), 0.0),
        ((9.05, 5.0), (9.05, 4.45), 0.0),
        ((9.05, 3.55), (2.7, 2.75), 0.0),
        ((11.15, 5.0), (11.35, 2.3), -0.45),
        ((2.7, 1.85), (5.0, 1.05), 0.0),
        ((9.05, 1.85), (7.0, 1.05), 0.0),
        ((2.7, 3.55), (5.0, 1.05), 0.12),
    ]
    for start, end, rad in links:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.2,
                color="#526d82",
                connectionstyle=f"arc3,rad={rad}",
            )
        )
    ax.text(
        0.3,
        6.15,
        "Source-file STP calculation and annual-demand evaluation framework",
        fontsize=14,
        weight="bold",
        color="#1e3b52",
    )
    ax.text(
        0.3,
        0.02,
        "STP reconstruction is not independent sustainability forecasting: annual crowd density is an STP input.",
        fontsize=8,
        color="#4d6273",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "conference_framework.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_random_split_chart() -> None:
    rows = read_csv(ROOT / "paper_outputs" / "tables" / "T12_crowd_prediction_benchmark.csv")
    selected = [
        "Global Mean Baseline",
        "Site Mean Baseline",
        "Linear Regression (Plain)",
        "Random Forest (Plain)",
        "Extra Trees (Plain)",
        "Gradient Boosting (Plain)",
        "ANN 64->32->1 (Plain)",
    ]
    by_name = {row["Model"]: row for row in rows}
    chosen = [by_name[name] for name in selected]
    labels = [
        "Global\nmean",
        "Site\nmean",
        "Linear\nregression",
        "Random\nForest",
        "Extra\nTrees",
        "Gradient\nBoosting",
        "ANN\n64-32-1",
    ]
    r2 = np.array([float(row["R2_mean"]) for row in chosen])
    r2_std = np.array([float(row["R2_std"]) for row in chosen])
    mae = np.array([float(row["MAE_mean"]) / 1000 for row in chosen])
    mae_std = np.array([float(row["MAE_std"]) / 1000 for row in chosen])
    colors_by_model = [
        "#a7b3bd",
        "#e5aa3a",
        "#7f9db5",
        "#5b8db8",
        "#26734d",
        "#789b78",
        "#8f80b4",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.35))
    positions = np.arange(len(labels))
    axes[0].bar(
        positions,
        r2,
        yerr=r2_std,
        capsize=3,
        color=colors_by_model,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylabel("Mean R-squared")
    axes[0].set_title("(a) Random-split fit")
    axes[0].axhline(0, color="#454545", linewidth=0.8)
    axes[0].set_ylim(-0.08, 0.72)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].annotate(
        "Known-site mean\nbaseline",
        xy=(1, r2[1]),
        xytext=(1.2, 0.68),
        ha="center",
        fontsize=7.5,
        arrowprops={"arrowstyle": "->", "color": "#67501d", "lw": 0.8},
    )

    axes[1].bar(
        positions,
        mae,
        yerr=mae_std,
        capsize=3,
        color=colors_by_model,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1].set_xticks(positions, labels)
    axes[1].set_ylabel("Mean absolute error (thousand visitors/year)")
    axes[1].set_title("(b) Prediction error")
    axes[1].grid(axis="y", alpha=0.22)
    fig.suptitle("Annual visitor-demand prediction: ten repeated random splits", weight="bold")
    fig.tight_layout()
    fig.savefig(
        FIGURES / "conference_random_split_performance.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def create_spatial_chart() -> None:
    rows = read_csv(ROOT / "paper_outputs" / "tables" / "T12_crowd_leave_site_out.csv")
    selected = [
        "Global Mean Baseline",
        "Linear Regression (Plain)",
        "Random Forest (Plain)",
        "Extra Trees (Plain)",
        "Gradient Boosting (Plain)",
        "ANN 64->32->1 (Plain)",
    ]
    by_name = {row["Model"]: row for row in rows}
    chosen = [by_name[name] for name in selected]
    labels = [
        "Global mean",
        "Linear regression",
        "Random Forest",
        "Extra Trees",
        "Gradient Boosting",
        "ANN 64-32-1",
    ]
    values = np.array([float(row["Mean_R2"]) for row in chosen])
    deviations = np.array([float(row["Std_R2"]) for row in chosen])
    order = np.argsort(values)
    labels = [labels[index] for index in order]
    values = values[order]
    deviations = deviations[order]
    bar_colors = ["#9a695f" if value < -0.5 else "#e5aa3a" for value in values]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(labels))
    ax.barh(y, values, xerr=deviations, capsize=3, color=bar_colors, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.axvline(0, color="#303030", linewidth=1)
    ax.set_xlabel("Mean R-squared (five leave-two-sites-out folds)")
    ax.set_title("Demand prediction on destinations excluded from training", weight="bold")
    ax.grid(axis="x", alpha=0.22)
    ax.text(
        0.99,
        0.03,
        "Every mean R-squared is below zero.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#7c332c",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "conference_spatial_transfer.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_stp_footfall_chart() -> None:
    rows = read_csv(ROOT / "paper_outputs" / "tables" / "T13_stp_vs_demand_correlation.csv")
    origin_style = {
        "original": ("#26734d", "Original"),
        "model_augmented": ("#3a78a8", "Model-augmented"),
        "documented_external": ("#bd6b46", "Documented-external"),
    }
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    label_offsets = {
        "Panchghagh Falls": (-64, 8),
        "Dassam Falls": (-30, 11),
        "Hundru Falls": (18, 12),
        "Purnapani Falls": (19, 20),
        "Tiru Falls": (-20, -24),
        "Jonha Falls": (10, -31),
        "Sita Falls": (-28, -24),
        "Perwaghagh Falls": (9, 12),
        "Upper Ghaghri Waterfall": (8, 12),
        "Lodh Waterfall": (8, 8),
    }
    for origin, (color, label) in origin_style.items():
        subset = [row for row in rows if row["Data Origin"] == origin]
        x = [float(row["Annual Footfall"]) / 1000 for row in subset]
        y = [float(row["Mean STP"]) for row in subset]
        ax.scatter(x, y, s=64, color=color, label=label, edgecolor="white", linewidth=0.7, zorder=3)
        for row, x_value, y_value in zip(subset, x, y):
            name = row["Waterfall Site"].replace(" Falls", "").replace(" Waterfall", "")
            offset = label_offsets[row["Waterfall Site"]]
            ax.annotate(
                name,
                (x_value, y_value),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.5,
                arrowprops={"arrowstyle": "-", "color": "#8795a0", "lw": 0.45},
            )

    ax.set_xlabel("Annual footfall proxy (thousand visitors/year)")
    ax.set_ylabel("Mean Sustainable Tourism Potential (STP)")
    ax.set_title("Site-level STP does not simply track visitor popularity", weight="bold")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0.405, 0.565)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "conference_stp_vs_footfall.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def register_fonts() -> None:
    from matplotlib import font_manager

    regular = Path(font_manager.findfont("DejaVu Sans"))
    bold = regular.with_name("DejaVuSans-Bold.ttf")
    italic = regular.with_name("DejaVuSans-Oblique.ttf")
    mono = regular.with_name("DejaVuSansMono.ttf")
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(regular)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(italic)))
    pdfmetrics.registerFont(TTFont("DejaVuSansMono", str(mono)))


def latex_to_text(value: str) -> str:
    value = value.replace("±", "+/-").replace("×", "x")
    value = value.replace(r"\(", "").replace(r"\)", "")
    value = value.replace(r"\[", "").replace(r"\]", "")
    value = value.replace(r"\text{", "").replace("}", "")
    replacements = {
        r"\pm": "±",
        r"\times": "×",
        r"\approx": "approximately ",
        r"\geq": "≥",
        r"\leq": "≤",
        r"\rho": "rho",
        r"\tau": "tau",
        r"\theta": "theta",
        r"\sum": "sum",
        r"\in": "in",
        r"\%": "%",
        "^2": " squared",
        "^*": "*",
        "_{": " ",
        "}": "",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value.replace("$", "").strip()


def inline_markup(value: str) -> str:
    value = latex_to_text(value)
    value = html.escape(value, quote=False)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"`([^`]+)`", r'<font name="DejaVuSansMono">\1</font>', value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", value)
    value = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        r'<link href="\2" color="#23618a">\1</link>',
        value,
    )
    return value


def cell_paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(inline_markup(text), style)


def parse_table(lines: list[str], start: int, styles) -> tuple[Table, int]:
    raw_rows = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
            raw_rows.append(cells)
        index += 1
    max_cols = max(len(row) for row in raw_rows)
    wrapped = []
    for row_index, row in enumerate(raw_rows):
        row = row + [""] * (max_cols - len(row))
        style = styles["TableHeader"] if row_index == 0 else styles["TableCell"]
        wrapped.append([cell_paragraph(cell, style) for cell in row])
    table = Table(wrapped, colWidths=[None] * max_cols, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef3")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1e3b52")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#bdc9d2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafb")]),
            ]
        )
    )
    return table, index


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    width, _ = letter
    canvas.setFont("DejaVuSans", 8)
    canvas.setFillColor(colors.HexColor("#637381"))
    canvas.drawString(doc.leftMargin, 0.4 * inch, "SmartTour")
    canvas.drawRightString(width - doc.rightMargin, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    register_fonts()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="DraftTitle",
            parent=styles["Title"],
            fontName="DejaVuSans-Bold",
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#173b56"),
            alignment=TA_LEFT,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Heading1Custom",
            parent=styles["Heading1"],
            fontName="DejaVuSans-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#173b56"),
            spaceBefore=14,
            spaceAfter=7,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Heading2Custom",
            parent=styles["Heading2"],
            fontName="DejaVuSans-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#315d7a"),
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Heading3Custom",
            parent=styles["Heading3"],
            fontName="DejaVuSans-Bold",
            fontSize=10.2,
            leading=13,
            textColor=colors.HexColor("#315d7a"),
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            fontName="DejaVuSans",
            fontSize=9.1,
            leading=13.2,
            alignment=TA_LEFT,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletCustom",
            parent=styles["BodyCustom"],
            leftIndent=13,
            firstLineIndent=-10,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="EquationCustom",
            parent=styles["BodyCustom"],
            fontName="DejaVuSans",
            fontSize=11,
            leading=16,
            alignment=TA_CENTER,
            backColor=colors.HexColor("#f3f6f8"),
            borderPadding=8,
            spaceBefore=5,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeCustom",
            fontName="DejaVuSansMono",
            fontSize=7.7,
            leading=10,
            backColor=colors.HexColor("#f4f6f8"),
            borderColor=colors.HexColor("#d5dfe6"),
            borderWidth=0.4,
            borderPadding=7,
            leftIndent=5,
            rightIndent=5,
            spaceBefore=3,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableHeader",
            fontName="DejaVuSans-Bold",
            fontSize=7.3,
            leading=9,
            textColor=colors.HexColor("#1e3b52"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCell",
            fontName="DejaVuSans",
            fontSize=7.1,
            leading=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CaptionCustom",
            parent=styles["BodyCustom"],
            fontSize=8,
            leading=10.5,
            textColor=colors.HexColor("#506777"),
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=9,
        )
    )

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        rightMargin=0.68 * inch,
        leftMargin=0.68 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Sustainable Tourism Potential and Visitor-Demand Analysis for Jharkhand Waterfalls",
        author="SmartTour project",
    )
    story = []
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    index = 0
    in_code = False
    code_lines: list[str] = []
    equation_lines: list[str] = []
    in_equation = False

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                code = "\n".join(code_lines)
                wrapped = "\n".join(
                    textwrap.fill(item, width=104, subsequent_indent="    ") if len(item) > 104 else item
                    for item in code.splitlines()
                )
                story.append(Preformatted(wrapped, styles["CodeCustom"], maxLineLength=110))
                code_lines = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue

        if stripped == r"\[":
            in_equation = True
            equation_lines = []
            index += 1
            continue
        if in_equation:
            if stripped == r"\]":
                equation = " ".join(equation_lines)
                story.append(Paragraph(inline_markup(equation), styles["EquationCustom"]))
                in_equation = False
            else:
                equation_lines.append(stripped)
            index += 1
            continue

        if stripped.startswith("|"):
            table, index = parse_table(lines, index, styles)
            story.extend([Spacer(1, 3), table, Spacer(1, 8)])
            continue
        if not stripped:
            index += 1
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            image_path = ROOT / Path(image_match.group(2).replace("/", "\\"))
            if image_path.exists():
                image = Image(str(image_path))
                max_width = doc.width * 0.96
                max_height = 4.35 * inch
                scale = min(max_width / image.imageWidth, max_height / image.imageHeight, 1.0)
                image.drawWidth = image.imageWidth * scale
                image.drawHeight = image.imageHeight * scale
                story.append(KeepTogether([image, Spacer(1, 2)]))
            else:
                story.append(Paragraph(f"[Figure asset missing: {html.escape(str(image_path))}]", styles["BodyCustom"]))
            index += 1
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(inline_markup(stripped[2:]), styles["DraftTitle"]))
        elif stripped.startswith("### "):
            story.append(Paragraph(inline_markup(stripped[4:]), styles["Heading3Custom"]))
        elif stripped.startswith("## "):
            story.append(Paragraph(inline_markup(stripped[3:]), styles["Heading1Custom"]))
        elif stripped.startswith("#"):
            heading_level = len(stripped) - len(stripped.lstrip("#"))
            heading_text = stripped[heading_level:].strip()
            style = styles["Heading2Custom"] if heading_level == 4 else styles["Heading3Custom"]
            story.append(Paragraph(inline_markup(heading_text), style))
        elif stripped.startswith("- "):
            story.append(Paragraph("&#8226; " + inline_markup(stripped[2:]), styles["BulletCustom"]))
        elif re.match(r"\d+\.\s", stripped):
            number, body = stripped.split(".", 1)
            story.append(Paragraph(f"{number}. {inline_markup(body.strip())}", styles["BulletCustom"]))
        elif stripped.startswith("**Figure ") and stripped.endswith("**"):
            story.append(Paragraph(inline_markup(stripped), styles["CaptionCustom"]))
        elif stripped.startswith("> "):
            story.append(Paragraph(inline_markup(stripped[2:]), styles["BodyCustom"]))
        else:
            story.append(Paragraph(inline_markup(stripped), styles["BodyCustom"]))
        index += 1

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)


def main() -> None:
    set_plot_style()
    create_framework()
    create_random_split_chart()
    create_stp_footfall_chart()
    build_pdf()
    print(f"PDF created: {OUTPUT}")
    print(f"Figures created: {FIGURES / 'conference_framework.png'}")
    print(f"               {FIGURES / 'conference_random_split_performance.png'}")
    print(f"               {FIGURES / 'conference_stp_vs_footfall.png'}")


if __name__ == "__main__":
    main()
