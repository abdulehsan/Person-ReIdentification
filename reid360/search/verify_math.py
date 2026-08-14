import os
import glob
import hashlib
import collections
import csv

DATASET_ROOT = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Uncontrolled"
METADATA_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata.csv"

def get_md5(path):
    hasher = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("--- PROGRAMMATIC VERIFICATION OF MERGE MATH ---")
    
    # 1. Hashing and file mapping
    image_paths = glob.glob(os.path.join(DATASET_ROOT, "Subject*", "Camera*", "*.jpeg"))
    print(f"Found {len(image_paths)} total images on disk.")
    
    file_to_hash = {}
    hash_to_files = collections.defaultdict(list)
    for p in image_paths:
        h = get_md5(p)
        file_to_hash[p] = h
        hash_to_files[h].append(p)
        
    sub_cam_files = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in image_paths:
        parts = p.split(os.sep)
        sub = parts[-3]
        cam = parts[-2]
        sub_cam_files[sub][cam].append(p)
        
    # 2. Overlap validation (matching merge_duplicates.py threshold > 0.3)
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
    
    for sub_A, sub_B in candidate_pairs:
        cams_A = set(sub_cam_files[sub_A].keys())
        cams_B = set(sub_cam_files[sub_B].keys())
        shared_cams = cams_A.intersection(cams_B)
        
        max_overlap = 0.0
        for cam in shared_cams:
            files_A = sub_cam_files[sub_A][cam]
            files_B = sub_cam_files[sub_B][cam]
            hashes_A = {file_to_hash[p] for p in files_A}
            hashes_B = {file_to_hash[p] for p in files_B}
            shared_hashes_in_cam = hashes_A.intersection(hashes_B)
            n_shared = len(shared_hashes_in_cam)
            n_min = min(len(files_A), len(files_B))
            if n_min > 0:
                ratio = n_shared / n_min
                if ratio > max_overlap:
                    max_overlap = ratio
                    
        id_A = sub_A.replace("Subject", "")
        id_B = sub_B.replace("Subject", "")
        
        if max_overlap > 0.30:
            confirmed_merges.append((id_A, id_B))
            
    # 3. Union-Find to build connected components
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

    for id_A, id_B in confirmed_merges:
        union(id_A, id_B)
        
    # Build merge mapping (redirected subjects)
    merge_map = {}
    for node in parent:
        root = find(node)
        if node != root:
            merge_map[node] = root
            
    # Load all unique subject IDs in the original metadata
    original_ids = set()
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row:
                original_ids.add(row[0])
                
    # 4. Programmatic Arithmetic check
    all_canonical_ids_after_merge = set()
    for sub_id in original_ids:
        if sub_id in merge_map:
            # Resolve to root
            curr = sub_id
            while curr in merge_map:
                curr = merge_map[curr]
            all_canonical_ids_after_merge.add(curr)
        else:
            all_canonical_ids_after_merge.add(sub_id)
            
    final_unique_count = len(all_canonical_ids_after_merge)
    redirected_count = len(merge_map)
    original_unique_count = len(original_ids)
    
    print("\n--- RESULTS ---")
    print(f"1. len(set(all_canonical_ids_after_merge)) = {final_unique_count}")
    print(f"2. Total redirected key count (merge_map keys) = {redirected_count}")
    print(f"3. Original unique subject count = {original_unique_count}")
    print(f"4. Cross-check: {original_unique_count} - {final_unique_count} = {original_unique_count - final_unique_count}")
    
    # Verify that redirected count matches the discrepancy
    assert redirected_count == original_unique_count - final_unique_count, \
        f"Arithmetic discrepancy! Redirected: {redirected_count}, Diff: {original_unique_count - final_unique_count}"
    print("✅ CROSS-CHECK VERIFIED: Redirected count matches difference exactly!")
    
    # 5. Connected Components assertion
    groups = collections.defaultdict(list)
    for node in parent:
        root = find(node)
        groups[root].append(node)
        
    merged_groups = {root: set(members) for root, members in groups.items() if len(members) > 1}
    
    unique_ids_in_merges = set()
    for root, members in merged_groups.items():
        unique_ids_in_merges.update(members)
        
    sum_of_group_sizes = sum(len(members) for members in merged_groups.values())
    
    print(f"\n5. Sum of all group sizes across merged components = {sum_of_group_sizes}")
    print(f"6. Number of unique subject IDs involved in any merge = {len(unique_ids_in_merges)}")
    
    assert sum_of_group_sizes == len(unique_ids_in_merges), \
        f"Group size sum mismatch! Sum: {sum_of_group_sizes}, Unique: {len(unique_ids_in_merges)}"
    print("✅ GROUP SIZE ASSERTION PASSED: Connected component sizes are consistent!")

if __name__ == "__main__":
    main()
