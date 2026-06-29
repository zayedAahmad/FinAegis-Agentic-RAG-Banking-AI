from __future__ import annotations

from pathlib import Path
from typing import BinaryIO


def load_policy_text(uploaded_file: BinaryIO) -> str:
    name = getattr(uploaded_file, "name", "")
    suffix = Path(name).suffix.lower()
    data = uploaded_file.read()

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            import io

            reader = PdfReader(io.BytesIO(data))
            pages = []
            for index, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append(f"[Page {index}]\n{text}")
            return "\n\n".join(pages)
        except Exception as exc:
            return f"PDF parsing failed: {exc}. Please upload TXT/MD policy text or install pypdf."

    return data.decode("utf-8", errors="ignore")
