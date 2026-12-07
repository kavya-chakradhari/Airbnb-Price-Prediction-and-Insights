from __future__ import annotations

import io

from docx import Document


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from paragraphs and tables in a .docx file."""
    doc = Document(io.BytesIO(file_bytes))
    lines = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if len(cells) >= 2:
                lines.append(f"{cells[0]}: {cells[1]}")
            elif len(cells) == 1:
                lines.append(cells[0])

    return "\n".join(lines)
