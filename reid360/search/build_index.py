import os
import csv
import time
import random
import numpy as np
import faiss

EMBEDDINGS_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\embeddings.npy"
METADATA_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata.csv"
OUTPUT_DIR = r"D:\Abdullah Files\Programmming\FYP\reid360\search"
INDEX_PATH = os.path.join(OUTPUT_DIR, "faiss.index")

def main():
    print("--- STEP 1: LOADING DATA ---")
    if not os.path.exists(EMBEDDINGS_PATH):
        raise FileNotFoundError(f"Embeddings file not found at {EMBEDDINGS_PATH}")
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}")
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    embeddings = np.load(EMBEDDINGS_PATH)
    print(f"Loaded embeddings matrix of shape: {embeddings.shape}")
    
    metadata = []
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row:
                metadata.append(row)
    print(f"Loaded metadata rows count: {len(metadata)}")
    
    # Verify row counts match exactly
    if len(embeddings) != len(metadata):
        raise ValueError(f"CRITICAL ERROR: Rows mismatch! Embeddings has {len(embeddings)} rows, but Metadata has {len(metadata)} rows. Stopping.")
    print("Row counts check passed successfully!")
    
    print("\n--- STEP 2: L2-NORMALIZING EMBEDDINGS ---")
    # L2 normalize embeddings so inner product search is equivalent to cosine similarity
    faiss.normalize_L2(embeddings)
    print("L2-normalization completed.")
    
    print("\n--- STEP 3: BUILDING FAISS INDEX ---")
    t_build_start = time.time()
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    t_build_end = time.time()
    build_duration = (t_build_end - t_build_start) * 1000 # ms
    print(f"FAISS IndexFlatIP index built successfully. Dimension: {d}, Total vectors: {index.ntotal}")
    print(f"Index build time: {build_duration:.2f} ms")
    
    print("\n--- STEP 4: SAVING FAISS INDEX ---")
    faiss.write_index(index, INDEX_PATH)
    print(f"Index written to {INDEX_PATH}")
    print(f"Index file size: {os.path.getsize(INDEX_PATH) / (1024 * 1024):.2f} MB")
    
    print("\n--- STEP 5: RUNNING VALIDATION TEST ---")
    # Import search helper to validate
    import sys
    sys.path.append(OUTPUT_DIR)
    import faiss_search
    
    # Reset searcher singleton to reload index
    faiss_search._searcher = None 
    
    # Group metadata indices by subject_id
    subject_to_indices = {}
    for idx, (sub_id, cam_id, frame_id) in enumerate(metadata):
        subject_to_indices.setdefault(sub_id, []).append(idx)
        
    unique_subjects = list(subject_to_indices.keys())
    if len(unique_subjects) < 5:
        raise ValueError(f"Found only {len(unique_subjects)} unique subjects. Need at least 5 for validation test.")
        
    sampled_subjects = random.sample(unique_subjects, 5)
    print(f"Selected 5 validation subjects: {sampled_subjects}")
    
    validation_passed = 0
    t_search_total = 0
    
    for sub_id in sampled_subjects:
        # Pick a random frame index of this subject as query
        query_idx = random.choice(subject_to_indices[sub_id])
        query_metadata = metadata[query_idx]
        query_vector = embeddings[query_idx]
        
        t_s = time.time()
        results = faiss_search.search(query_vector, k=10)
        t_e = time.time()
        t_search_total += (t_e - t_s) * 1000 # ms
        
        # Report results
        print(f"\nQuery Subject: {sub_id} (Camera: {query_metadata[1]}, Frame: {query_metadata[2]})")
        print("Top 10 Matches:")
        top_1_match = False
        correct_scores = []
        incorrect_scores = []
        
        for rank, (m_sub_id, m_cam_id, m_frame_id, score) in enumerate(results):
            match_status = "CORRECT" if m_sub_id == sub_id else "INCORRECT"
            if rank == 0:
                if m_sub_id == sub_id:
                    top_1_match = True
                print(f"  Rank {rank+1}: Sub: {m_sub_id}, Cam: {m_cam_id}, Frame: {m_frame_id}, Score: {score:.4f} ({match_status}) <-- TOP-1 RESULT")
            else:
                print(f"  Rank {rank+1}: Sub: {m_sub_id}, Cam: {m_cam_id}, Frame: {m_frame_id}, Score: {score:.4f} ({match_status})")
                
            if m_sub_id == sub_id:
                correct_scores.append(score)
            else:
                incorrect_scores.append(score)
                
        # Top-1 accuracy report
        if top_1_match:
            validation_passed += 1
            print(f"Result: Success (Top-1 matches query's own subject_id)")
        else:
            print(f"Result: FAILURE (Top-1 matches Subject {results[0][0]} instead of {sub_id})")
            
        avg_correct = np.mean(correct_scores) if correct_scores else 0.0
        avg_incorrect = np.mean(incorrect_scores) if incorrect_scores else 0.0
        print(f"Top-1 Score: {results[0][3]:.4f}")
        print(f"Average Correct-Identity Score in Top-10: {avg_correct:.4f}")
        print(f"Average Incorrect-Identity Score in Top-10: {avg_incorrect:.4f}")
        
    avg_search_time = t_search_total / 5
    print("\n--- SUMMARY OF VALIDATION ---")
    print(f"Validation Accuracy: {validation_passed}/5")
    print(f"Average query search time: {avg_search_time:.2f} ms")
    
    if validation_passed < 5:
        print("⚠️ WARNING: Validation Accuracy is not 5/5! Something in the feature extraction might be incorrect.")
    else:
        print("🎉 SUCCESS: Validation Accuracy is 5/5!")

if __name__ == "__main__":
    main()
