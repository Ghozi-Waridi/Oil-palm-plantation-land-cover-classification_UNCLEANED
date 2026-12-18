"""Buat tabel Word seluruh gambar ROI A-E-J dari Excel hasil evaluasi."""

from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import sys

from openpyxl import load_workbook


def paragraph(text, heading=False):
    style = '<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/></w:pPr>' if heading else '<w:pPr><w:spacing w:after="0"/></w:pPr>'
    size = '<w:b/><w:sz w:val="24"/>' if heading else '<w:sz w:val="14"/>'
    return f'<w:p>{style}<w:r><w:rPr>{size}</w:rPr><w:t>{escape(str(text))}</w:t></w:r></w:p>'


def cell(value):
    return ("<w:tc><w:tcPr><w:tcW w:w=\"0\" w:type=\"auto\"/></w:tcPr>"
            f"{paragraph(value)}</w:tc>")


def table(rows):
    yield '<w:tbl><w:tblPr><w:tblBorders>'
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        yield f'<w:{side} w:val="single" w:sz="4" w:color="999999"/>'
    yield '</w:tblBorders></w:tblPr><w:tblGrid/>'
    for i, row in enumerate(rows):
        repeat = '<w:trPr><w:tblHeader w:val="true"/></w:trPr>' if i == 0 else ""
        yield '<w:tr>' + repeat + ''.join(cell(value) for value in row) + '</w:tr>'
    yield '</w:tbl>'


def roi_rows(sheet):
    grouped = {}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        image, fold, _, _, _, pixels, *rest = row
        cls = rest[10]
        grouped.setdefault(fold, {}).setdefault(image, [pixels, rest[9], {}])[2][cls] = rest[11:15]
    return grouped


def main(source, destination):
    if destination.exists():
        raise FileExistsError(f"Tidak menimpa file yang sudah ada: {destination}")
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        grouped = roi_rows(workbook["ROI"])
    finally:
        workbook.close()
    header = ["Gambar", "Piksel", "Akurasi (%)"] + [
        f"{name} {metric}" for name in ("Background", "Green", "Red")
        for metric in ("TP", "FP", "FN", "TN")
    ]
    if set(grouped) != set(range(1, 6)):
        raise ValueError("Data ROI tidak mencakup fold 1–5.")
    sections = [paragraph("Confusion Matrix Per Gambar — ROI A-E-J", heading=True),
                paragraph("Setiap baris: satu gambar pada satu fold. TP, FP, FN, TN dihitung per kelas (one-vs-rest), dalam piksel."),
                paragraph("Seluruh gambar ROI, termasuk kemungkinan data training; bukan hasil test-only."),
                paragraph("Sumber: " + source.name)]
    for fold in sorted(grouped):
        images = grouped[fold]
        sections.append(paragraph(f"Fold {fold} — {len(images)} gambar", heading=True))
        rows = [header]
        for image, (pixels, accuracy, classes) in sorted(images.items()):
            if set(classes) != {"Background", "Green", "Red"}:
                raise ValueError(f"Data kelas tidak lengkap: {image}, fold {fold}")
            rows.append([image, pixels, f"{accuracy * 100:.2f}",
                         *(value for name in ("Background", "Green", "Red") for value in classes[name])])
        sections.extend(table(rows))
        print(f"Fold {fold}: {len(images)} gambar", flush=True)
    sections.append('<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/>'
                    '<w:pgMar w:top="720" w:right="400" w:bottom="720" w:left="400"/></w:sectPr>')
    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body>' + ''.join(sections) + '</w:body></w:document>')
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="xml" ContentType="application/xml"/>'
                     '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                     '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)
    print(f"Word tersimpan: {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Gunakan: python ekspor_roi_word.py sumber.xlsx keluaran.docx")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
