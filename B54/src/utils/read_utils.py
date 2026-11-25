import pymupdf

def extract_pdf(path):
    """Đọc file PDF
    Args:
        path: str: Đường dẫn đến file PDF
    Returns:
        rows: list chứa các trang của file
    """
    rows = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text('text', sort=True).strip()
            if not text:
                continue
            rows.append({'text': text, 'source': path, 'page': i})
    return rows