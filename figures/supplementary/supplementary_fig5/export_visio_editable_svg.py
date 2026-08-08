from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Supplementary_Fig5_architecture.svg"
OUTPUT = HERE / "Supplementary_Fig5_architecture_Visio_editable.svg"
REPORT = HERE / "Supplementary_Fig5_Visio_SVG_QA.md"


def add_attribute(tag: str, name: str, value: str) -> str:
    if re.search(rf"\b{name}=", tag):
        return tag
    return tag[:-1] + f' {name}="{value}">'


def export_visio_svg() -> None:
    svg = SOURCE.read_text(encoding="utf-8")
    source_text_count = len(re.findall(r"<text\b", svg))
    source_path_count = len(re.findall(r"<path\b", svg))
    source_rect_count = len(re.findall(r"<rect\b", svg))
    source_image_count = len(re.findall(r"<image\b", svg))

    # Keep Matplotlib geometry unchanged and add explicit Visio-oriented object
    # metadata. Text remains SVG text; it is never converted to outlines.
    svg = re.sub(
        r"(<svg\b[^>]*>)",
        lambda m: add_attribute(
            add_attribute(m.group(1), "shape-rendering", "geometricPrecision"),
            "text-rendering",
            "geometricPrecision",
        ),
        svg,
        count=1,
    )
    svg = svg.replace(
        '<g id="figure_1">',
        '<title>Supplementary Figure 5 - editable architecture audit</title>\n'
        ' <desc>All labels are editable SVG text. Boxes, connectors and panels '
        'remain separate vector objects for Visio import.</desc>\n'
        ' <g id="figure_1" data-visio-role="figure">',
        1,
    )
    svg = re.sub(
        r'<g id="axes_(\d+)">',
        lambda m: f'<g id="panel_{m.group(1)}" data-visio-role="panel">',
        svg,
    )
    svg = re.sub(
        r'<g id="patch_(\d+)">',
        lambda m: f'<g id="vector_shape_{m.group(1)}" data-visio-role="shape-or-connector">',
        svg,
    )
    svg = re.sub(
        r'<g id="line2d_(\d+)">',
        lambda m: f'<g id="vector_line_{m.group(1)}" data-visio-role="connector-or-axis">',
        svg,
    )

    text_index = 0

    def label_text(match: re.Match[str]) -> str:
        nonlocal text_index
        text_index += 1
        tag = match.group(0)
        tag = add_attribute(tag, "id", f"editable_text_{text_index:03d}")
        tag = add_attribute(tag, "data-visio-role", "editable-text")
        tag = add_attribute(tag, "font-family", "Arial, Helvetica, sans-serif")
        return tag

    svg = re.sub(r"<text\b[^>]*>", label_text, svg)
    svg = svg.replace(
        "<!-- VISIO_EDITABLE_SVG -->",
        "",
    )
    svg = svg.replace(
        '<svg ',
        "<!-- VISIO_EDITABLE_SVG: ungroup after importing into Visio to edit "
        "individual text and vector objects. -->\n<svg ",
        1,
    )
    OUTPUT.write_text(svg, encoding="utf-8", newline="\n")

    # Structural QA: a valid SVG, no raster images, identical text/path/rect
    # counts, and an explicit editable identifier on every text object.
    ET.parse(OUTPUT)
    rendered = OUTPUT.read_text(encoding="utf-8")
    output_text_count = len(re.findall(r"<text\b", rendered))
    output_path_count = len(re.findall(r"<path\b", rendered))
    output_rect_count = len(re.findall(r"<rect\b", rendered))
    output_image_count = len(re.findall(r"<image\b", rendered))
    editable_text_count = len(re.findall(r'data-visio-role="editable-text"', rendered))
    assert output_text_count == source_text_count
    assert output_path_count == source_path_count
    assert output_rect_count == source_rect_count
    assert source_image_count == output_image_count == 0
    assert editable_text_count == output_text_count
    assert "svg.fonttype" not in rendered

    REPORT.write_text(
        "\n".join(
            [
                "# Supplementary Fig. 5 Visio-editable SVG QA",
                "",
                f"- Source SVG: `{SOURCE.name}`",
                f"- Visio-oriented SVG: `{OUTPUT.name}`",
                f"- Editable text objects: {output_text_count}",
                f"- Independent path objects: {output_path_count}",
                f"- Independent rectangle objects: {output_rect_count}",
                f"- Embedded raster images: {output_image_count}",
                "- SVG version: 1.1",
                "- Text conversion to outlines: not used",
                "- Font preference: Arial, then Helvetica/sans-serif fallback",
                "- Geometry changes relative to the audited source SVG: none",
                "- Import note: in Microsoft Visio, ungroup the imported SVG "
                "once or twice to select individual labels, boxes and connectors.",
                "",
                "All structural checks passed.",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    export_visio_svg()
