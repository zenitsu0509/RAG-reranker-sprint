import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def get_chunks_from_db(db_name='documents.db'):
    """Retrieve all text chunks from the database."""
    conn = sqlite3.connect(db_name)
    c = conn.cursor()
    c.execute("SELECT id, text FROM chunks")
    chunks = c.fetchall()
    conn.close()
    return chunks

def create_embeddings(chunks, model_name='all-MiniLM-L6-v2'):
    """Create embeddings for a list of text chunks."""
    model = SentenceTransformer(model_name)
    texts = [chunk[1] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings

def create_faiss_index(embeddings, index_path='faiss_index.bin'):
    """Create and save a FAISS index."""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    return index

def main():
    """Main function to create and save embeddings and FAISS index."""
    # Get chunks from database
    chunks = get_chunks_from_db()
    
    # Create embeddings
    embeddings = create_embeddings(chunks)
    
    # Create and save FAISS index
    create_faiss_index(embeddings)
    
    # Save chunk IDs for mapping back from FAISS results
    chunk_ids = [chunk[0] for chunk in chunks]
    np.save('chunk_ids.npy', np.array(chunk_ids))
    
    print("Embeddings and FAISS index created successfully.")

if __name__ == '__main__':
    main()
