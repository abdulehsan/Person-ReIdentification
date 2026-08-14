import os
import csv
import random
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sys

# Paths
EMBEDDINGS_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\embeddings.npy"
METADATA_PATH = r"D:\Abdullah Files\Programmming\FYP\reid360\embeddings\metadata.csv"
DATASET_ROOT = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Uncontrolled"
OUTPUT_DIR = r"D:\Abdullah Files\Programmming\FYP\reid360\search\verification"
SEARCH_DIR = r"D:\Abdullah Files\Programmming\FYP\reid360\search"

# Import faiss_search
sys.path.append(SEARCH_DIR)
import faiss_search

def get_image_path(subject_id, camera_id, frame_id):
    """Reconstructs the original image path from metadata."""
    folder_sub = f"Subject{subject_id}"
    folder_cam = f"Camera{camera_id}"
    filename = f"SAIVT-SBD-Cam{camera_id}-{frame_id}.jpeg"
    return os.path.join(DATASET_ROOT, folder_sub, folder_cam, filename)

def draw_text_wrap(draw, text, position, font, fill="black", line_spacing=4):
    """Helper to draw multi-line text with spacing."""
    x, y = position
    lines = text.split("\n")
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        # Get height of the text line
        _, _, _, line_h = draw.textbbox((0, 0), line, font=font)
        y += line_h + line_spacing

def main():
    print("--- STEP 1: INITIALIZING DATA & SEARCHER ---")
    if not os.path.exists(EMBEDDINGS_PATH):
        raise FileNotFoundError(f"Embeddings file not found at {EMBEDDINGS_PATH}")
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}")
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    embeddings = np.load(EMBEDDINGS_PATH)
    
    metadata = []
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row:
                metadata.append(row) # [subject_id, camera_id, frame_id]
                
    print(f"Loaded {len(embeddings)} embeddings and metadata rows.")
    
    # Initialize searcher singleton
    faiss_search._searcher = None
    
    print("\n--- STEP 2: SELECTING N=10 QUERY IMAGES ---")
    # Group indices by (subject_id, camera_id)
    sub_cam_to_indices = {}
    for idx, (sub_id, cam_id, frame_id) in enumerate(metadata):
        sub_cam_to_indices.setdefault((sub_id, cam_id), []).append(idx)
        
    # Find subjects in multiple cameras (cross-camera candidates)
    sub_to_cams = {}
    for (sub_id, cam_id) in sub_cam_to_indices.keys():
        sub_to_cams.setdefault(sub_id, []).append(cam_id)
        
    cross_cam_candidates = []
    for sub_id, cams in sub_to_cams.items():
        if len(cams) >= 2:
            for i in range(len(cams)):
                for j in range(i + 1, len(cams)):
                    cross_cam_candidates.append((sub_id, cams[i], cams[j]))
                    
    # Shuffle and select 5 unique cross-camera subject queries
    random.shuffle(cross_cam_candidates)
    selected_cross_subjects = set()
    cross_queries = [] # list of indices
    for sub_id, cam_query, cam_match in cross_cam_candidates:
        if sub_id not in selected_cross_subjects:
            # Pick a random frame index from the query camera
            q_idx = random.choice(sub_cam_to_indices[(sub_id, cam_query)])
            # Verify the image file actually exists on disk before committing
            path = get_image_path(*metadata[q_idx])
            if os.path.exists(path):
                cross_queries.append(q_idx)
                selected_cross_subjects.add(sub_id)
                if len(cross_queries) == 5:
                    break
                    
    print(f"Selected 5 cross-camera query indices: {cross_queries}")
    for idx in cross_queries:
        sub_id, cam_id, frame_id = metadata[idx]
        print(f"  Subject: {sub_id}, Camera: {cam_id}, Frame: {frame_id}")
        
    # Select 5 random query indices for the remaining slots
    remaining_queries = []
    all_indices = list(range(len(metadata)))
    random.shuffle(all_indices)
    for idx in all_indices:
        if idx not in cross_queries and idx not in remaining_queries:
            path = get_image_path(*metadata[idx])
            if os.path.exists(path):
                remaining_queries.append(idx)
                if len(remaining_queries) == 5:
                    break
                    
    print(f"\nSelected 5 random query indices: {remaining_queries}")
    for idx in remaining_queries:
        sub_id, cam_id, frame_id = metadata[idx]
        print(f"  Subject: {sub_id}, Camera: {cam_id}, Frame: {frame_id}")
        
    all_selected_queries = cross_queries + remaining_queries
    
    # Try to load TTF font for high-quality labels
    try:
        font = ImageFont.truetype("arial.ttf", 12)
        font_bold = ImageFont.truetype("arialbd.ttf", 13)
        print("Loaded Arial TTF font.")
    except IOError:
        font = ImageFont.load_default()
        font_bold = font
        print("Using system default font (Arial not found).")
        
    strip_images = []
    correct_top_1_count = 0
    cross_cam_failures = []
    
    print("\n--- STEP 3: PERFORMING SEARCH & GENERATING STRIPS ---")
    for i, q_idx in enumerate(all_selected_queries):
        q_sub_id, q_cam_id, q_frame_id = metadata[q_idx]
        q_path = get_image_path(q_sub_id, q_cam_id, q_frame_id)
        
        # Load query image
        try:
            q_img = Image.open(q_path).convert("RGB")
        except Exception as e:
            print(f"Error opening image {q_path}: {e}")
            continue
            
        q_thumb = q_img.resize((150, 300))
        
        # Draw border on query image (thin black border)
        draw_q = ImageDraw.Draw(q_thumb)
        draw_q.rectangle([(0,0), (149, 299)], outline="black", width=2)
        
        # Perform FAISS search (fetch k=12 to allow filtering of self-match)
        q_embedding = embeddings[q_idx]
        search_results = faiss_search.search(q_embedding, k=12)
        
        # Filter out self-match
        filtered_results = []
        for m_sub, m_cam, m_frame, score in search_results:
            if m_sub == q_sub_id and m_cam == q_cam_id and m_frame == q_frame_id:
                # Skip self match
                continue
            filtered_results.append((m_sub, m_cam, m_frame, score))
            if len(filtered_results) == 5:
                break
                
        # Check top-1 match correctness (excluding self-match)
        is_top_1_cross_cam = False
        if filtered_results:
            top_match = filtered_results[0]
            m_sub_id, m_cam_id, m_frame_id, score = top_match
            if m_sub_id == q_sub_id:
                correct_top_1_count += 1
            else:
                # Check if this query was a cross-camera query candidate
                if i < 5: # Cross-camera queries are the first 5
                    cross_cam_failures.append({
                        "query": (q_sub_id, q_cam_id, q_frame_id),
                        "top_match": (m_sub_id, m_cam_id, m_frame_id, score)
                    })
                    
        # Create a horizontal strip image
        # Strip contains 6 slots: Query Image (index 0) + 5 Match Images (indices 1 to 5)
        # Width: 6 * 150 = 900, Height: 300 (image) + 80 (text space) = 380
        strip_w, strip_h = 900, 380
        strip = Image.new("RGB", (strip_w, strip_h), color="white")
        draw_strip = ImageDraw.Draw(strip)
        
        # Paste query thumbnail
        strip.paste(q_thumb, (0, 0))
        
        # Label query thumbnail
        q_label = f"QUERY\nSub: {q_sub_id}\nCam: {q_cam_id}\nFr: {q_frame_id}"
        draw_text_wrap(draw_strip, q_label, (10, 310), font=font_bold, fill="black")
        
        # Process and paste matches
        for m_idx, (m_sub_id, m_cam_id, m_frame_id, score) in enumerate(filtered_results):
            m_path = get_image_path(m_sub_id, m_cam_id, m_frame_id)
            x_offset = (m_idx + 1) * 150
            
            try:
                m_img = Image.open(m_path).convert("RGB")
            except Exception as e:
                # If image is missing, create a placeholder
                m_img = Image.new("RGB", (128, 256), color="gray")
                
            m_thumb = m_img.resize((150, 300))
            draw_m = ImageDraw.Draw(m_thumb)
            
            # Put colored border: GREEN if correct subject, RED if incorrect
            is_correct = (m_sub_id == q_sub_id)
            border_color = (0, 180, 0) if is_correct else (220, 0, 0) # Darker green/red for readability
            draw_m.rectangle([(0,0), (149, 299)], outline=border_color, width=5)
            
            # Paste match thumbnail into the strip
            strip.paste(m_thumb, (x_offset, 0))
            
            # Label match thumbnail
            status_text = "CORRECT" if is_correct else "INCORRECT"
            m_label = f"Match {m_idx+1} ({status_text})\nSub: {m_sub_id}\nCam: {m_cam_id}, Fr: {m_frame_id}\nScore: {score:.4f}"
            label_color = (0, 120, 0) if is_correct else (180, 0, 0)
            draw_text_wrap(draw_strip, m_label, (x_offset + 10, 310), font=font, fill=label_color)
            
        # Draw separating grid lines
        for col in range(1, 6):
            draw_strip.line([(col * 150, 0), (col * 150, strip_h)], fill="gray", width=1)
            
        # Save individual query strip
        strip_name = f"query_{i+1}_subject{q_sub_id}_cam{q_cam_id}.png"
        strip_path = os.path.join(OUTPUT_DIR, strip_name)
        strip.save(strip_path)
        print(f"Saved strip {i+1}/10 to {strip_path}")
        
        strip_images.append(strip)
        
    print("\n--- STEP 4: GENERATING SUMMARY CONTACT SHEET ---")
    # Stack all 10 strips vertically: width=900, height=10 * 380 = 3800
    summary_w = 900
    summary_h = len(strip_images) * 380
    summary_grid = Image.new("RGB", (summary_w, summary_h), color="white")
    
    for idx, strip in enumerate(strip_images):
        summary_grid.paste(strip, (0, idx * 380))
        
    summary_path = os.path.join(OUTPUT_DIR, "summary_grid.png")
    summary_grid.save(summary_path)
    print(f"Saved stacked summary grid to {summary_path}")
    
    print("\n--- STEP 5: VALIDATION SUMMARY REPORT ---")
    print(f"Top-1 Accuracy (excluding self-match): {correct_top_1_count}/{len(all_selected_queries)}")
    print(f"Accuracy percentage: {correct_top_1_count / len(all_selected_queries) * 100:.1f}%")
    
    if cross_cam_failures:
        print("\n❌ CROSS-CAMERA MATCHING FAILURES DETECTED:")
        for failure in cross_cam_failures:
            q_sub, q_cam, q_frame = failure["query"]
            m_sub, m_cam, m_frame, score = failure["top_match"]
            print(f"  - Query Sub {q_sub} on Cam {q_cam} (Frame {q_frame}) incorrectly matched Sub {m_sub} on Cam {m_cam} (Frame {m_frame}) with score {score:.4f}")
    else:
        print("\n✅ SUCCESS: No cross-camera matching failures found in the test subset!")

if __name__ == "__main__":
    main()
