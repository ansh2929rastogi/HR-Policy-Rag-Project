from pathlib import Path

from rag_engine import add_document

DOCUMENT_FOLDER = Path("data/documents")
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


def main():
    DOCUMENT_FOLDER.mkdir(parents=True, exist_ok=True)

    files = [
        path for path in DOCUMENT_FOLDER.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        print("No .txt or .pdf documents found in data/documents.")
        return

    total_chunks = 0

    for file_path in files:
        try:
            count = add_document(str(file_path))
            total_chunks += count
            print(f"Indexed {file_path.name}: {count} chunks")
        except Exception as exc:
            print(f"Failed to index {file_path.name}: {exc}")

    print(f"Finished. Total chunks added: {total_chunks}")


if __name__ == "__main__":
    main()
