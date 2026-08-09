import os
import csv
import glob
import hashlib
import collections
import numpy as np
import faiss

DATASET_ROOT = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Uncontrolled"
EMBEDDINGS_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\embeddings.npy"
METADATA_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata.csv"
EMBEDDINGS_OUT_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\embeddings_merged.npy"
METADATA_OUT_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata_merged.csv"
INDEX_OUT_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\search\faiss_merged.index"

def get_md5(path):
    hasher = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_image_path(subject_id, camera_id, frame_id):
    folder_sub = f"Subject{subject_id}"
    folder_cam = f"Camera{camera_id}"
    filename = f"SAIVT-SBD-Cam{camera_id}-{frame_id}.jpeg"
    return os.path.join(DATASET_ROOT, folder_sub, folder_cam, filename)

def main():
    print("--- STEP 1: SCANNING FILES AND COMPUTING HASHES ---")
    image_paths = glob.glob(os.path.join(DATASET_ROOT, "Subject*", "Camera*", "*.jpeg"))
    print(f"Found {len(image_paths)} total images on disk.")
    
    file_to_hash = {}
    hash_to_files = collections.defaultdict(list)
    for p in image_paths:
        h = get_md5(p)
        file_to_hash[p] = h
        hash_to_files[h].append(p)
        
    # Group files by subject and camera for overlap checking
    sub_cam_files = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in image_paths:
        parts = p.split(os.sep)
        sub = parts[-3]
        cam = parts[-2]
        sub_cam_files[sub][cam].append(p)
        
    print("\n--- STEP 2: VERIFYING DUPLICATE PAIRS OVERLAP ---")
    # Identify subject pairs that share at least one duplicate hash
    shared_hashes_list = []
    for h, files in hash_to_files.items():
        subs = {p.split(os.sep)[-3] for p in files}
        if len(subs) > 1:
            shared_hashes_list.append(files)
            
    candidate_pairs = set()
    for files in shared_hashes_list:
        subs = sorted(list({p.split(os.sep)[-3] for p in files}))
        for i in range(len(subs)):
            for j in range(i+1, len(subs)):
                candidate_pairs.add((subs[i], subs[j]))
                
    confirmed_merges = []
    unconfirmed_merges = []
    
    for sub_A, sub_B in sorted(list(candidate_pairs)):
        # Find shared cameras
        cams_A = set(sub_cam_files[sub_A].keys())
        cams_B = set(sub_cam_files[sub_B].keys())
        shared_cams = cams_A.intersection(cams_B)
        
        max_overlap = 0.0
        best_cam = None
        
        for cam in shared_cams:
            files_A = sub_cam_files[sub_A][cam]
            files_B = sub_cam_files[sub_B][cam]
            
            # Get hashes
            hashes_A = {file_to_hash[p] for p in files_A}
            hashes_B = {file_to_hash[p] for p in files_B}
            
            shared_hashes_in_cam = hashes_A.intersection(hashes_B)
            n_shared = len(shared_hashes_in_cam)
            n_min = min(len(files_A), len(files_B))
            
            if n_min > 0:
                ratio = n_shared / n_min
                if ratio > max_overlap:
                    max_overlap = ratio
                    best_cam = cam
                    
        # Extract ID digits
        id_A = sub_A.replace("Subject", "")
        id_B = sub_B.replace("Subject", "")
        
        if max_overlap > 0.30:
            confirmed_merges.append((id_A, id_B, max_overlap, best_cam))
        else:
            unconfirmed_merges.append((id_A, id_B, max_overlap, best_cam))
            
    print(f"Confirmed merges count: {len(confirmed_merges)}")
    print(f"Unconfirmed merges flagged for review: {len(unconfirmed_merges)}")
    
    # Avoid unicode symbols that crash Windows CP1252 consoles
    for id_A, id_B, overlap, cam in unconfirmed_merges:
        print(f"  Flagged Pair: {id_A} <-> {id_B} | Max Overlap: {overlap * 100:.1f}% on {cam} (too low for auto-merge)")
        
    print("\n--- STEP 3: CONSTRUCTING MERGE MAPPING VIA UNION-FIND ---")
    # Union-Find to build connected components
    parent = {}
    def find(i):
        if parent.setdefault(i, i) == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            if int(root_i) < int(root_j):
                parent[root_j] = root_i
            else:
                parent[root_i] = root_j

    for id_A, id_B, _, _ in confirmed_merges:
        union(id_A, id_B)
        
    # Group elements by root and print connected components
    groups = collections.defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
        
    print("Resolved connected components (merged groups):")
    for root, members in sorted(groups.items()):
        if len(members) > 1:
            print(f"  Root Subject {root} <- Members: {sorted(list(set(members)))}")
            
    print("\n--- STEP 4: MERGING METADATA & DEDUPLICATING EMBEDDINGS ---")
    embeddings = np.load(EMBEDDINGS_PATH)
    
    metadata = []
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row:
                metadata.append(row)
                
    assert len(embeddings) == len(metadata), "Metadata and embeddings count mismatch!"
    
    seen_hashes = set()
    merged_metadata = []
    merged_indices = []
    
    for idx, (sub_id, cam_id, frame_id) in enumerate(metadata):
        # Resolve to root using Union-Find
        canonical_sub_id = find(sub_id) if sub_id in parent else sub_id
        
        # Reconstruct path and lookup its hash
        p = get_image_path(sub_id, cam_id, frame_id)
        if p in file_to_hash:
            h = file_to_hash[p]
        else:
            h = get_md5(p) if os.path.exists(p) else f"missing_{idx}"
            
        if h in seen_hashes:
            continue
            
        seen_hashes.add(h)
        merged_metadata.append([canonical_sub_id, cam_id, frame_id])
        merged_indices.append(idx)
        
    merged_embeddings = embeddings[merged_indices]
    
    print(f"Original embeddings count: {len(embeddings)}")
    print(f"Merged & Deduplicated embeddings count: {len(merged_embeddings)}")
    print(f"Removed redundant identical frames: {len(embeddings) - len(merged_embeddings)}")
    
    # Calculate unique subject count before and after
    orig_subjects = {row[0] for row in metadata}
    new_subjects = {row[0] for row in merged_metadata}
    print(f"Original unique subjects in metadata: {len(orig_subjects)}")
    print(f"New unique subjects post-merge: {len(new_subjects)}")
    
    print("\n--- STEP 5: SAVING CLEANED METADATA AND EMBEDDINGS ---")
    np.save(EMBEDDINGS_OUT_PATH, merged_embeddings)
    print(f"Saved merged embeddings of shape: {merged_embeddings.shape} to {EMBEDDINGS_OUT_PATH}")
    
    with open(METADATA_OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(merged_metadata)
    print(f"Saved merged metadata to {METADATA_OUT_PATH}")
    
    print("\n--- STEP 6: REBUILDING FAISS INDEX ---")
    faiss.normalize_L2(merged_embeddings)
    d = merged_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(merged_embeddings)
    
    faiss.write_index(index, INDEX_OUT_PATH)
    print(f"Saved rebuilt index to {INDEX_OUT_PATH}")
    print(f"Final FAISS index size: {os.path.getsize(INDEX_OUT_PATH) / (1024 * 1024):.2f} MB")
    
    print("\n🎉 SUCCESS: Metadata merge and deduplication completed!")
    print(f"Final subject count: {len(new_subjects)}")

if __name__ == "__main__":
    main()
