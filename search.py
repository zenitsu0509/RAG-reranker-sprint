import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import re

class Search:
    def __init__(self, db_name='documents.db', index_path='faiss_index.bin', chunk_ids_path='chunk_ids.npy'):
        self.db_name = db_name
        self.index = faiss.read_index(index_path)
        self.chunk_ids = np.load(chunk_ids_path)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.conn = sqlite3.connect(self.db_name)
        self.chunks = self._load_chunks()
        self.bm25 = self._initialize_bm25()

    def _load_chunks(self):
        c = self.conn.cursor()
        c.execute("SELECT id, text, source FROM chunks")
        chunks_data = c.fetchall()
        return {chunk[0]: {'text': chunk[1], 'source': chunk[2]} for chunk in chunks_data}

    def _initialize_bm25(self):
        tokenized_corpus = [self._tokenize(chunk['text']) for chunk in self.chunks.values()]
        return BM25Okapi(tokenized_corpus)

    def _tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def vector_search(self, query, k=10):
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding, k)
        return [(self.chunk_ids[i], 1 - d) for i, d in zip(indices[0], distances[0])]

    def bm25_search(self, query, k=10):
        tokenized_query = self._tokenize(query)
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_n_indices = np.argsort(doc_scores)[::-1][:k]
        
        # Map BM25 indices back to chunk IDs
        chunk_id_list = list(self.chunks.keys())
        return [(chunk_id_list[i], doc_scores[i]) for i in top_n_indices]

    def hybrid_search(self, query, k=10, alpha=0.5):
        vector_results = self.vector_search(query, k*2) # Retrieve more to have a good pool for reranking
        bm25_results = self.bm25_search(query, k*2)

        # Normalize scores
        max_vec_score = max(s for _, s in vector_results) if vector_results else 1
        vector_scores = {id: score / max_vec_score for id, score in vector_results}

        max_bm25_score = max(s for _, s in bm25_results) if bm25_results else 1
        bm25_scores = {id: score / max_bm25_score for id, score in bm25_results}

        # Combine scores
        combined_scores = {}
        all_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
        
        for id in all_ids:
            vec_score = vector_scores.get(id, 0)
            bm25_score = bm25_scores.get(id, 0)
            combined_scores[id] = alpha * vec_score + (1 - alpha) * bm25_score
            
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)
        
        return sorted_results[:k]

    def get_chunk_details(self, chunk_id):
        return self.chunks.get(chunk_id)

if __name__ == '__main__':
    search_engine = Search()
    
    query = "What are the main hazards of industrial robots?"
    
    print("--- Baseline Vector Search ---")
    baseline_results = search_engine.vector_search(query)
    for id, score in baseline_results:
        chunk = search_engine.get_chunk_details(id)
        print(f"Score: {score:.4f}, Source: {chunk['source']}")
        print(f"Text: {chunk['text'][:200]}...\n")

    print("\n--- Hybrid Search (Reranked) ---")
    hybrid_results = search_engine.hybrid_search(query)
    for id, score in hybrid_results:
        chunk = search_engine.get_chunk_details(id)
        print(f"Score: {score:.4f}, Source: {chunk['source']}")
        print(f"Text: {chunk['text'][:200]}...\n")
