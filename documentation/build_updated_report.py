"""Build the synchronized updated PyBI Studio report deliverables.

The canonical content remains in ``documentation/_parts/*.md``. This wrapper
reuses ``build_report.py`` and only redirects its three output constants so the
original ``Technical_Report_PyBI_Studio.*`` artifacts are preserved.

Run from the project root:

    .venv/bin/python documentation/build_updated_report.py
"""

from __future__ import annotations

from pathlib import Path

import build_report


DOC = Path(__file__).resolve().parent

build_report.MD_OUT = DOC / "PyBI_Studio_Project_Report_Updated.md"
build_report.DOCX_OUT = DOC / "PyBI_Studio_Project_Report_Updated.docx"
build_report.PDF_OUT = DOC / "PyBI_Studio_Project_Report_Updated.pdf"


if __name__ == "__main__":
    cover, body = build_report.assemble()
    build_report.build_docx(cover, body)
    build_report.build_pdf(cover, body)
    print("done")
