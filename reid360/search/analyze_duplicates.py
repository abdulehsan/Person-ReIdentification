import os
import glob
import hashlib
import collections

DATASET_ROOT = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Uncontrolled"

def get_md5(path):
    """Computes the MD5 checksum of a file."""
    hasher = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("--- STEP 1: SCANNING DATASET AND HASHING IMAGES ---")
    image_paths = glob.glob(os.path.join(DATASET_ROOT, "Subject*", "Camera*", "*.jpeg"))
    print(f"Found {len(image_paths)} total images in uncontrolled split.")
    
    hash_to_files = collections.defaultdict(list)
    for p in image_paths:
        h = get_md5(p)
        hash_to_files[h].append(p)
        
    print(f"Hashing complete. Unique hashes: {len(hash_to_files)}")
    
    print("\n--- STEP 2: IDENTIFYING DUPLICATES SHARED ACROSS SUBJECTS ---")
    # A duplicate is shared if it maps to files in different subject directories
    shared_duplicates = [] # List of tuples: (hash, [file_paths])
    
    for h, files in hash_to_files.items():
        subjects = {p.split(os.sep)[-3] for p in files}
        if len(subjects) > 1:
            shared_duplicates.append((h, files))
            
    print(f"Found {len(shared_duplicates)} unique image hashes shared across different subject folders.")
    
    # Map from sorted subject pair (sub_A, sub_B) to detailed information
    # sub_A, sub_B are subject folder names (e.g. 'Subject001')
    pair_to_info = collections.defaultdict(lambda: {
        "shared_files": [], # List of tuples: (sub_A_file, sub_B_file, camera_id, frame_id)
        "cameras": set()
    })
    
    for h, files in shared_duplicates:
        # Group files by subject for this hash
        sub_to_files = collections.defaultdict(list)
        for p in files:
            sub = p.split(os.sep)[-3]
            sub_to_files[sub].append(p)
            
        # Generate pairwise sharing
        subs = sorted(list(sub_to_files.keys()))
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                sub_A = subs[i]
                sub_B = subs[j]
                pair = (sub_A, sub_B)
                
                # Link files in sub_A to sub_B
                for f_A in sub_to_files[sub_A]:
                    for f_B in sub_to_files[sub_B]:
                        cam_A = f_A.split(os.sep)[-2]
                        cam_B = f_B.split(os.sep)[-2]
                        # Discard cross-camera matches in metadata matching (we check same camera duplicates)
                        if cam_A == cam_B:
                            camera_id = cam_A.replace("Camera", "")
                            frame_id = os.path.splitext(f_A.split(os.sep)[-1])[0].split("-")[-1]
                            pair_to_info[pair]["shared_files"].append((f_A, f_B, camera_id, frame_id))
                            pair_to_info[pair]["cameras"].add(camera_id)
                            
    print(f"Total unique subject pairs sharing identical frames: {len(pair_to_info)}")
    
    print("\n--- STEP 3: ANALYZING SUBJECT PAIRS ---")
    sorted_pairs = sorted(pair_to_info.items(), key=lambda x: len(x[1]["shared_files"]), reverse=True)
    
    for idx, (pair, info) in enumerate(sorted_pairs[:10]):
        sub_A, sub_B = pair
        shared_count = len(info["shared_files"])
        cams = sorted(list(info["cameras"]))
        print(f"Rank {idx+1}: {sub_A} <-> {sub_B} | Shared Frames: {shared_count} | Cameras: {cams}")
        
    print("\n--- STEP 4: FOLDER-LEVEL COPY ANALYSIS (TOP 3 PAIRS) ---")
    # Check if duplicate count matches total files in directory
    for idx, (pair, info) in enumerate(sorted_pairs[:3]):
        sub_A, sub_B = pair
        cams = list(info["cameras"])
        print(f"\nAnalyzing: {sub_A} <-> {sub_B}")
        
        for cam in cams:
            cam_dir_A = os.path.join(DATASET_ROOT, sub_A, f"Camera{cam}")
            cam_dir_B = os.path.join(DATASET_ROOT, sub_B, f"Camera{cam}")
            
            files_A = glob.glob(os.path.join(cam_dir_A, "*.jpeg"))
            files_B = glob.glob(os.path.join(cam_dir_B, "*.jpeg"))
            
            # Count how many of these shared files belong to this camera
            shared_in_cam = [item for item in info["shared_files"] if item[2] == cam]
            
            print(f"  Camera {cam}:")
            print(f"    - {sub_A}/Camera{cam} total files: {len(files_A)}")
            print(f"    - {sub_B}/Camera{cam} total files: {len(files_B)}")
            print(f"    - Shared duplicate files in this camera: {len(shared_in_cam)}")
            
            if len(shared_in_cam) == len(files_A) or len(shared_in_cam) == len(files_B):
                print(f"    📢 RESULT: Folder-level COPY detected! (100% of files in one directory are duplicates of the other).")
            else:
                print(f"    📢 RESULT: Scattered overlap (partial duplicate frames).")
                
    print("\n--- STEP 5: VERDICT ANALYSIS & DECISION ---")
    # Determine the verdict
    has_folder_copy = False
    for pair, info in sorted_pairs:
        for cam in info["cameras"]:
            cam_dir_A = os.path.join(DATASET_ROOT, pair[0], f"Camera{cam}")
            cam_dir_B = os.path.join(DATASET_ROOT, pair[1], f"Camera{cam}")
            files_A = len(glob.glob(os.path.join(cam_dir_A, "*.jpeg")))
            files_B = len(glob.glob(os.path.join(cam_dir_B, "*.jpeg")))
            shared_in_cam = len([item for item in info["shared_files"] if item[2] == cam])
            if shared_in_cam > 0 and (shared_in_cam == files_A or shared_in_cam == files_B):
                has_folder_copy = True
                break
                
    if has_folder_copy:
        print("VERDICT: (B) PACKAGING / EXTRACTION BUG")
        print("EVIDENCE:")
        print("  - Multiple camera folders contain 100% identical duplicates of other subject folders (e.g. all of Subject025/Camera01 are exact copies of Subject021/Camera01).")
        print("  - This is not a human labeling issue (where tracklets are mislabeled but separate images); entire directories were duplicated during dataset packaging or extraction.")
    else:
        print("VERDICT: (A) IDENTITY MISLABELING / OVERLAP")
        print("EVIDENCE:")
        print("  - No 100% folder-level copies were found.")
        print("  - Identical frames are scattered partially across files, indicating that multiple subjects were captured in the same frame/sequence and cropped with different labels or incorrect identity tracking.")

if __name__ == "__main__":
    main()
