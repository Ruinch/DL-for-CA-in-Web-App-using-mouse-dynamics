"""Build the assignment PDF from its Markdown source and recorded figures."""

import argparse
import hashlib
from html import escape
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = "reports/Assignment1_Report.md"
PDF = "reports/Assignment1_Report.pdf"
IMAGE = re.compile(r"!\[([^]]*)\]\(([^)]+)\)")


def report_fingerprint(project):
    project = Path(project)
    source = project / REPORT
    digest = hashlib.sha256(source.read_bytes())
    for name in sorted({match[1] for match in IMAGE.findall(source.read_text(encoding="utf-8"))}):
        path = (source.parent / name).resolve()
        if not path.is_relative_to(project.resolve()):
            raise ValueError(f"Report image is outside the project: {name}")
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update((project / "scripts/build_report.py").read_bytes())
    return "DLC-SOURCE-SHA256:" + digest.hexdigest()


def pdf_is_current(project):
    path = Path(project) / PDF
    if not path.is_file():
        return False
    data = path.read_bytes()
    return data.startswith(b"%PDF-") and report_fingerprint(project).encode("ascii") in data


def inline(text):
    text = escape(text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-"))
    text = re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#222222">\1</link>', text)
    text = re.sub(r"`([^`]+)`", r'<font name="ReportMono" size="8">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def build_report(project=ROOT):
    # Checking the bundle and reusing an unchanged PDF require only standard Python.
    try:
        import reportlab
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak,
                                       Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
    except ImportError as error:
        raise RuntimeError("Install the PDF build dependencies: python -m pip install -r config/requirements-build.txt") from error
    windows_fonts = Path("C:/Windows/Fonts")
    if all((windows_fonts / name).is_file() for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf", "cour.ttf")):
        font_paths = [windows_fonts / name for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf", "cour.ttf")]
    else:
        bundled = Path(reportlab.__file__).parent / "fonts"
        font_paths = [bundled / name for name in ("Vera.ttf", "VeraBd.ttf", "VeraIt.ttf", "VeraBI.ttf", "Vera.ttf")]
    for name, path in zip(("ReportSerif", "ReportSerif-Bold", "ReportSerif-Italic", "ReportSerif-BoldItalic", "ReportMono"), font_paths):
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("ReportSerif", normal="ReportSerif", bold="ReportSerif-Bold",
                                  italic="ReportSerif-Italic", boldItalic="ReportSerif-BoldItalic")
    project = Path(project).resolve()
    source = project / REPORT
    text = source.read_text(encoding="utf-8")
    cover, body = text.split("[[PAGEBREAK]]", 1)
    fields = re.findall(r"^\*\*(.*?)\*\*", cover, re.MULTILINE)
    if len(fields) < 7:
        raise ValueError("The report title page is missing its course, authors, group or date.")
    output = project / PDF
    page_width, _ = A4
    width = page_width - 36 * mm
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("BodyReport", fontName="ReportSerif", fontSize=10.2, leading=13.4,
                              spaceAfter=6, alignment=TA_LEFT))
    styles.add(ParagraphStyle("TitleReport", fontName="ReportSerif-Bold", fontSize=13.5, leading=17,
                              alignment=TA_CENTER, spaceAfter=7))
    styles.add(ParagraphStyle("CoverReport", parent=styles["BodyReport"], alignment=TA_CENTER,
                              leading=15, spaceAfter=4))
    styles.add(ParagraphStyle("CaptionReport", fontName="ReportSerif", fontSize=8.8, leading=11.3,
                              spaceAfter=7))
    styles.add(ParagraphStyle("TableTitleReport", parent=styles["CaptionReport"], keepWithNext=True))
    styles.add(ParagraphStyle("ReferenceReport", parent=styles["BodyReport"],
                              leftIndent=12, firstLineIndent=-12))
    styles.add(ParagraphStyle("CellReport", fontName="ReportSerif", fontSize=7.7, leading=10,
                              spaceAfter=0, splitLongWords=True))
    for level, size in ((1, 15), (2, 13), (3, 11.3)):
        styles.add(ParagraphStyle(f"HeadingReport{level}", fontName="ReportSerif-Bold", fontSize=size,
                                  leading=size + 3, spaceBefore=10, spaceAfter=6, keepWithNext=True))

    def picture(path, maximum_height=80 * mm, maximum_width=width):
        item = RLImage(str(path))
        factor = min(maximum_width / item.imageWidth, maximum_height / item.imageHeight)
        item.drawWidth, item.drawHeight = item.imageWidth * factor, item.imageHeight * factor
        item.hAlign = "CENTER"
        return item

    story = [Spacer(1, 10 * mm), picture(project / "reports/aitu_logo_mono.png", 28 * mm, 55 * mm),
             Spacer(1, 18 * mm), Paragraph("DLC - Deep Learning in Cybersecurity Report", styles["TitleReport"])]
    story.extend(Paragraph(inline(value), styles["CoverReport"]) for value in fields[:4])
    story.append(Spacer(1, 35 * mm))
    story.extend(Paragraph("<b>" + inline(value) + "</b>", styles["CoverReport"]) for value in fields[4:-2])
    story.extend([Paragraph(inline(fields[-2]), styles["CoverReport"]), Spacer(1, 25 * mm),
                  Paragraph(inline(fields[-1]), styles["CoverReport"]), PageBreak()])
    lines = body.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line == "[[PAGEBREAK]]":
            story.append(PageBreak())
            index += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)", line)
        if heading:
            level = max(1, len(heading[1]) - 1)
            story.append(Paragraph(inline(heading[2]), styles[f"HeadingReport{level}"]))
            index += 1
            continue
        match = IMAGE.fullmatch(line)
        if match:
            image = picture((source.parent / match[2]).resolve())
            index += 1
            while index < len(lines) and not lines[index].strip():
                index += 1
            if index < len(lines) and lines[index].strip().startswith("**Figure"):
                caption = Paragraph(inline(lines[index].strip()), styles["CaptionReport"])
                story.append(KeepTogether([image, Spacer(1, 3), caption]))
                index += 1
            else:
                story.append(image)
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [value.strip() for value in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", value) for value in cells):
                    rows.append(cells)
                index += 1
            count = len(rows[0])
            if any(len(row) != count for row in rows):
                raise ValueError("Report table has inconsistent column counts.")
            weights = [1.5] + [1.0] * (count - 1)
            if count == 3 and rows[0][0] == "Audit item":
                weights = [1.0, 1.0, 2.2]
            elif count == 3 and rows[0][0] == "Original label":
                weights = [2.2, 1.0, 1.0]
            rendered = []
            for row_index, row in enumerate(rows):
                rendered.append([])
                for value in row:
                    value = inline(value)
                    if count >= 7:
                        value = value.replace(" +/- ", "<br/>+/- ")
                    if row_index == 0:
                        value = "<b>" + value + "</b>"
                    rendered[-1].append(Paragraph(value, styles["CellReport"]))
            table = Table(rendered, colWidths=[width * weight / sum(weights) for weight in weights],
                          repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                       ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                                       ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                       ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                       ("TOPPADDING", (0, 0), (-1, -1), 4),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            story.extend([table, Spacer(1, 7)])
            continue
        if line.startswith("- "):
            story.append(Paragraph("&#8226; " + inline(line[2:]), styles["BodyReport"]))
            index += 1
            continue
        if re.match(r"^\d+\.\s", line):
            story.append(Paragraph(inline(line), styles["ReferenceReport"]))
            index += 1
            continue
        paragraph = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not lines[index].lstrip().startswith(("#", "|", "![", "[[PAGEBREAK]]", "- ")):
            paragraph.append(lines[index].strip())
            index += 1
        value = " ".join(paragraph)
        style = styles["TableTitleReport"] if value.startswith("**Table") else styles["BodyReport"]
        story.append(Paragraph(inline(value), style))

    def footer(canvas, document):
        if document.page > 1:
            canvas.saveState()
            canvas.setFont("ReportSerif", 9)
            canvas.drawRightString(page_width - 18 * mm, 10 * mm, str(document.page))
            canvas.restoreState()

    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                                 topMargin=18 * mm, bottomMargin=18 * mm,
                                 title="Assignment 1: Data preparation and MLP-based intrusion detection",
                                 author="; ".join(fields[4:-2]), subject=report_fingerprint(project))
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    if not pdf_is_current(project):
        raise ValueError("Generated PDF did not preserve its source fingerprint.")
    print("Built", output, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build_report()
