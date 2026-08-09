import os
import csv
import numpy as np
import faiss

INDEX_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\search\faiss.index"
METADATA_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata.csv"

class FaissSearcher:
    def __init__(self):
        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(f"Index file not found at {INDEX_PATH}. Please run build_index.py first.")
        if not os.path.exists(METADATA_PATH):
            raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}.")
        
        # Load the index
        self.index = faiss.read_index(INDEX_PATH)
        
        # Load the metadata
        self.metadata = []
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader) # Skip header
            for row in reader:
                if row:
                    self.metadata.append(row) # [subject_id, camera_id, frame_id]
                    
    def search(self, query_embedding, k=10):
        """
        Runs similarity search for query_embedding and returns top-k matches.
        query_embedding can be a numpy array of shape (d,) or (1, d).
        """
        q = np.array(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = np.expand_dims(q, axis=0)
            
        # L2-normalize query embedding
        faiss.normalize_L2(q)
        
        # Perform search
        scores, indices = self.index.search(q, k)
        
        # Format results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            subject_id, camera_id, frame_id = self.metadata[idx]
            results.append((subject_id, camera_id, frame_id, float(score)))
        return results

# Singleton instance for lazy loading
_searcher = None

def search(query_embedding, k=10):
    global _searcher
    if _searcher is None:
        _searcher = FaissSearcher()
    return _searcher.search(query_embedding, k)
