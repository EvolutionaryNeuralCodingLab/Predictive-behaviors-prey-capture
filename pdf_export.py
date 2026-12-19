"""Compose figure PDFs and normalize MATLAB panel exports."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import (
    ContentStream, DictionaryObject, FloatObject, NameObject, RectangleObject,
)


def compose(a, b):
    """Compose PDF affine transforms: apply b, then a."""
    aa, ab, ac, ad, ae, af = map(float, a)
    ba, bb, bc, bd, be, bf = map(float, b)
    return (aa*ba+ac*bb, ab*ba+ad*bb, aa*bc+ac*bd,
            ab*bc+ad*bd, aa*be+ac*bf+ae, ab*be+ad*bf+af)


def inverse(matrix):
    a, b, c, d, e, f = map(float, matrix)
    det = a*d-b*c
    assert abs(det) > 1e-12
    return (d/det, -b/det, -c/det, a/det,
            (c*f-d*e)/det, (b*e-a*f)/det)


def embed_pattern_images(page, reader):
    """Replace single-image tiling fills with clipped Image XObjects.

    Keep the original image bytes and placement. Only the PDF encoding
    changes: no independently antialiased cells and no periodic pattern
    origin for Inkscape to misinterpret. Text and line art remain vector.
    Run before the page-size translation, so all matrices share the same
    original default coordinate system.
    """
    resources = page['/Resources'].get_object()
    patterns = resources.get('/Pattern', {})
    if not patterns:
        return 0
    patterns = patterns.get_object()
    images = resources.setdefault(NameObject('/XObject'), DictionaryObject()).get_object()
    placement = {}
    for number, (name, reference) in enumerate(patterns.items()):
        pattern = reference.get_object()
        assert pattern['/PatternType'] == 1
        ops = ContentStream(pattern, reader).operations
        assert len(ops) == 2 and ops[0][1] == b'cm' and ops[1][1] == b'Do'
        image_name = ops[1][0][0]
        image_ref = pattern['/Resources']['/XObject'][image_name]
        assert image_ref.get_object()['/Subtype'] == '/Image'
        new_name = NameObject(f'/EmbeddedHeatmap{number}')
        assert new_name not in images
        images[new_name] = image_ref
        matrix = compose(pattern.get('/Matrix', (1, 0, 0, 1, 0, 0)), ops[0][0])
        placement[name] = (new_name, matrix)

    stream = ContentStream(page.get_contents(), reader)
    ctm = (1, 0, 0, 1, 0, 0)
    active = None
    stack, output = [], []
    painted = 0
    color_spaces = resources.get('/ColorSpace', {})
    for operands, operator in stream.operations:
        if operator == b'q':
            stack.append((ctm, active))
        elif operator == b'Q':
            ctm, active = stack.pop()
        elif operator == b'cm':
            ctm = compose(ctm, operands)
        elif operator == b'cs':
            active = None
            if color_spaces.get(operands[0]) == '/Pattern':
                continue
        elif operator == b'scn' and len(operands) == 1 and operands[0] in placement:
            active = operands[0]
            continue
        elif operator in (b'f', b'f*') and active is not None:
            image_name, matrix = placement[active]
            relative = compose(inverse(ctm), matrix)
            output.extend([
                ([], b'q'), ([], b'W*' if operator == b'f*' else b'W'),
                ([], b'n'), ([FloatObject(v) for v in relative], b'cm'),
                ([image_name], b'Do'), ([], b'Q'),
            ])
            painted += 1
            continue
        output.append((operands, operator))
    assert not stack and painted == len(patterns)
    stream.operations = output
    page[NameObject('/Contents')] = stream
    del resources['/Pattern']
    return painted


def finalize_pdf(path, width_cm, height_cm):
    reader = PdfReader(path)
    assert len(reader.pages) == 1
    page = reader.pages[0]
    embed_pattern_images(page, reader)
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    target_width, target_height = width_cm / 2.54 * 72, height_cm / 2.54 * 72
    assert abs(width - target_width) < 1 and abs(height - target_height) < 1
    page.add_transformation(Transformation().translate(
        (target_width - width) / 2, (target_height - height) / 2
    ))
    page.mediabox = RectangleObject([0, 0, target_width, target_height])
    page.cropbox = RectangleObject([0, 0, target_width, target_height])
    writer = PdfWriter()
    writer.add_page(page)
    temporary = path.with_suffix(".sized.pdf")
    with temporary.open("wb") as stream:
        writer.write(stream)
    temporary.replace(path)


def finalize_matlab_panels(directory):
    for path in sorted(directory.glob("*.pdf")):
        width, height = map(float, path.with_suffix(".size.csv").read_text().split(","))
        finalize_pdf(path, width, height)


def fix_packed_image_predictors(page):
    """Set the PNG predictor's sample width for sub-byte Matplotlib images."""
    for reference in page["/Resources"].get("/XObject", {}).values():
        image = reference.get_object()
        bits = image.get("/BitsPerComponent")
        parameters = image.get("/DecodeParms")
        if (image.get("/Subtype") == "/Image" and bits in (1, 2, 4)
                and isinstance(parameters, DictionaryObject)
                and parameters.get("/Predictor", 1) >= 10):
            parameters.setdefault(NameObject("/BitsPerComponent"), bits)


def assemble_figure(destination, rows, gap):
    """Place the panels on one page at their original print sizes."""
    writer = PdfWriter()
    panel_rows = []
    for row in rows:
        pages = []
        for path in row:
            reader = PdfReader(path)
            if len(reader.pages) != 1:
                raise ValueError(f"Expected a single page in {path}.")
            writer.pdf_header = max(writer.pdf_header, reader.pdf_header)
            panel = reader.pages[0]
            fix_packed_image_predictors(panel)
            pages.append(panel)
        panel_rows.append(pages)

    width = max(sum(float(panel.mediabox.width) for panel in row) + gap * (len(row) - 1)
                for row in panel_rows)
    row_heights = [max(float(panel.mediabox.height) for panel in row) for row in panel_rows]
    height = sum(row_heights) + gap * (len(row_heights) - 1)
    page = writer.add_blank_page(width=width, height=height)

    top = height
    for row, row_height in zip(panel_rows, row_heights):
        left = 0
        for panel in row:
            page.merge_translated_page(panel, left, top - float(panel.mediabox.height))
            left += float(panel.mediabox.width) + gap
        top -= row_height + gap

    with TemporaryDirectory(dir=destination.parent, prefix=".predictive_pdf_") as directory:
        temporary = Path(directory) / destination.name
        with temporary.open("wb") as stream:
            writer.write(stream)
        temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    assemble = commands.add_parser("assemble")
    assemble.add_argument("destination", type=Path)
    assemble.add_argument("rows", type=json.loads)
    assemble.add_argument("gap", type=float)
    finalize = commands.add_parser("finalize-matlab")
    finalize.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "assemble":
        assemble_figure(args.destination, args.rows, args.gap)
    else:
        finalize_matlab_panels(args.directory)
