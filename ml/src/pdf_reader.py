# ml/src/pdf_reader.py
# Reads actual PDF and DOCX resume files
# Converts them to plain text so our parser can process them

import pdfplumber
import docx
import os
from typing import Optional


def read_pdf(file_path: str) -> Optional[str]:
    """
    Reads a PDF file and returns its text content.
    Handles multi-page PDFs automatically.
    """
    if not os.path.exists(file_path):
        return None

    full_text = ""

    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None

    return full_text.strip()


def read_docx(file_path: str) -> Optional[str]:
    """
    Reads a .docx Word file and returns its text content.
    """
    if not os.path.exists(file_path):
        return None

    try:
        doc = docx.Document(file_path)
        full_text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        )
        return full_text
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return None


def read_resume_file(file_path: str) -> Optional[str]:
    """
    Auto-detects file type and reads accordingly.
    Supports: .pdf, .docx, .txt
    """
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        return read_pdf(file_path)
    elif extension == ".docx":
        return read_docx(file_path)
    elif extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        print(f"Unsupported file type: {extension}")
        return None