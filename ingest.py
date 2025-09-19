import os
import json
import sqlite3
import re
from pypdf import PdfReader

def get_pdf_files(directory):
    """Get all PDF files from a directory."""
    return [f for f in os.listdir(directory) if f.endswith('.pdf')]

def extract_text_from_pdf(file_path):
    """Extract text from a PDF file."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text, min_chunk_size=100):
    """Split text into paragraph-sized chunks."""
    text = text.replace('..', '.').replace('. .', '.')
    text = re.sub(r'\s*\n\s*', ' ', text)
    paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > min_chunk_size]
    return paragraphs

def create_database(db_name='documents.db'):
    """Create and initialize the SQLite database."""
    conn = sqlite3.connect(db_name)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            source TEXT
        )
    ''')
    conn.commit()
    return conn

def main():
    """Main function to ingest data."""
    pdf_directory = 'pdfs'
    db_name = 'documents.db'

    # Load sources
    with open('sources.json', 'r') as f:
        sources = {item['filename']: item['url'] for item in json.load(f)}

    # Get PDF files
    pdf_files = get_pdf_files(pdf_directory)

    # Create database
    conn = create_database(db_name)
    c = conn.cursor()

    # Process each PDF
    for pdf_file in pdf_files:
        file_path = os.path.join(pdf_directory, pdf_file)
        print(f"Processing {pdf_file}...")

        # Extract text
        text = extract_text_from_pdf(file_path)

        # Chunk text
        chunks = chunk_text(text)

        # Get source URL
        source_url = sources.get(pdf_file, "Source not found")

        # Insert chunks into database
        for chunk in chunks:
            c.execute("INSERT INTO chunks (text, source) VALUES (?, ?)", (chunk, source_url))

    conn.commit()
    conn.close()
    print("Data ingestion complete.")

if __name__ == '__main__':
    main()
