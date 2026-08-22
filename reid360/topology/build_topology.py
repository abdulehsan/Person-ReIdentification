import os
import glob
import xml.etree.ElementTree as ET
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from pyvis.network import Network

CALIBRATION_DIR = r"D:\Abdullah Files\Programmming\FYP\Datasets\SAIVT-SoftBio\Calibration"
OUTPUT_DIR = r"D:\Abdullah Files\Programmming\FYP\reid360\topology"
HTML_OUT_PATH = os.path.join(OUTPUT_DIR, "topology_stage1.html")
DIAGRAM_OUT_PATH = os.path.join(OUTPUT_DIR, "topology_fov_diagram.png")

CAMERA_COLORS = {
    1: "#e63946",  # Red
    2: "#f4a261",  # Orange
    3: "#e9c46a",  # Yellow
    4: "#2a9d8f",  # Green
    5: "#00b4d8",  # Cyan
    6: "#4361ee",  # Blue
    7: "#7209b7",  # Purple
    8: "#ff006e"   # Pink
}

def get_rotation_matrix(rx, ry, rz):
    """Computes rotation matrix from Euler angles rx, ry, rz."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    
    Rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]])
                   
    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]])
                   
    Rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]])
                   
    return Rz @ Ry @ Rx

def segments_intersect(p1, q1, p2, q2):
    """Checks if line segment p1q1 intersects segment p2q2."""
    def ccw(A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
    return ccw(p1, p2, q2) != ccw(q1, p2, q2) and ccw(p1, q1, p2) != ccw(p1, q1, q2)

def point_in_polygon(x, y, poly):
    """Checks if point (x, y) is inside the given polygon using ray casting."""
    n = len(poly)
    inside = False
    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def get_wedge_polygon(center, radius, theta1_deg, theta2_deg, num_arc_points=20):
    """Generates boundary polygon for a wedge/cone sector."""
    t1 = np.radians(theta1_deg)
    t2 = np.radians(theta2_deg)
    angles = np.linspace(t1, t2, num_arc_points)
    poly = [center]
    for angle in angles:
        poly.append((center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle)))
    return poly

def wedges_intersect(poly1, poly2):
    """Checks if two wedge polygons intersect."""
    n1 = len(poly1)
    n2 = len(poly2)
    # Check segment intersections
    for i in range(n1):
        p1, q1 = poly1[i], poly1[(i + 1) % n1]
        for j in range(n2):
            p2, q2 = poly2[j], poly2[(j + 1) % n2]
            if segments_intersect(p1, q1, p2, q2):
                return True
    # Check if one contains the center of the other
    if point_in_polygon(poly1[0][0], poly1[0][1], poly2):
        return True
    if point_in_polygon(poly2[0][0], poly2[0][1], poly1):
        return True
    return False

def main():
    print("--- STEP 1: PARSING CAMERA CALIBRATIONS & INTRINSICS ---")
    cal_folders = sorted(glob.glob(os.path.join(CALIBRATION_DIR, "C*")))
    if not cal_folders:
        raise FileNotFoundError(f"No calibration folders found under {CALIBRATION_DIR}")
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Store lists of parameters for each of the 8 cameras to average them
    camera_data = {
        i: {
            "tx": [], "ty": [], "tz": [], 
            "rx": [], "ry": [], "rz": [],
            "focal": [], "cx": [], "cy": [], "dpx": []
        } for i in range(1, 9)
    }
    
    for folder in cal_folders:
        for cam_idx in range(1, 9):
            xml_path = os.path.join(folder, f"saivtsbd-camera{cam_idx}.xml")
            if os.path.exists(xml_path):
                try:
                    root = ET.parse(xml_path).getroot()
                    geom = root.find("geometry")
                    ext = root.find("extrinsic")
                    intr = root.find("intrinsic")
                    
                    if ext is not None and intr is not None and geom is not None:
                        camera_data[cam_idx]["tx"].append(float(ext.attrib["tx"]))
                        camera_data[cam_idx]["ty"].append(float(ext.attrib["ty"]))
                        camera_data[cam_idx]["tz"].append(float(ext.attrib["tz"]))
                        camera_data[cam_idx]["rx"].append(float(ext.attrib["rx"]))
                        camera_data[cam_idx]["ry"].append(float(ext.attrib["ry"]))
                        camera_data[cam_idx]["rz"].append(float(ext.attrib["rz"]))
                        camera_data[cam_idx]["focal"].append(float(intr.attrib["focal"]))
                        camera_data[cam_idx]["cx"].append(float(intr.attrib["cx"]))
                        camera_data[cam_idx]["cy"].append(float(intr.attrib["cy"]))
                        camera_data[cam_idx]["dpx"].append(float(geom.attrib["dpx"]))
                except Exception as e:
                    print(f"Error parsing {xml_path}: {e}")
                    
    # Average the extrinsics and intrinsics per camera
    averaged_cameras = {}
    for cam_idx, data in camera_data.items():
        if not data["tx"]:
            raise ValueError(f"No calibration data found for camera {cam_idx}!")
            
        averaged_cameras[cam_idx] = {
            "tx": np.mean(data["tx"]),
            "ty": np.mean(data["ty"]),
            "tz": np.mean(data["tz"]),
            "rx": np.mean(data["rx"]),
            "ry": np.mean(data["ry"]),
            "rz": np.mean(data["rz"]),
            "focal": np.mean(data["focal"]),
            "cx": np.mean(data["cx"]),
            "cy": np.mean(data["cy"]),
            "dpx": np.mean(data["dpx"])
        }
        
    print(f"Extracted calibration parameters for {len(averaged_cameras)} cameras.")
    
    print("\n--- STEP 2: BUILDING NETWORKX GRAPH WITH CORRECT WORLD CENTERS ---")
    G = nx.Graph()
    
    for cam_idx, ext in averaged_cameras.items():
        # 1. Compute camera center in world coordinates: Cw = -R^T * T
        R = get_rotation_matrix(ext["rx"], ext["ry"], ext["rz"])
        T = np.array([ext["tx"], ext["ty"], ext["tz"]])
        Cw = -R.T @ T
        
        # 2. Camera viewing direction in world space (third row of R)
        v_world = R[2, :]
        v_world_norm = v_world / np.linalg.norm(v_world)
        
        # 3. 2D ground plane (xy) direction and yaw angle
        v2d = v_world_norm[:2]
        v2d_norm = v2d / np.linalg.norm(v2d)
        yaw = np.arctan2(v2d_norm[1], v2d_norm[0]) * 180.0 / np.pi
        
        # 4. Approximate horizontal FOV angle: fov = 2 * atan(cx * dpx / focal)
        cx_mm = ext["cx"] * ext["dpx"]
        fov = 2 * np.arctan(cx_mm / ext["focal"]) * 180.0 / np.pi
        
        # Clamp horizontal FOV to [40, 100] degrees
        if fov < 40.0 or fov > 100.0:
            print(f"  [WARNING] Camera {cam_idx} computed FOV is {fov:.2f} deg (out of [40, 100]). Defaulting to 60 deg.")
            fov = 60.0
            
        G.add_node(
            cam_idx,
            x=Cw[0],
            y=Cw[1],
            z=Cw[2],
            vx=v_world_norm[0],
            vy=v_world_norm[1],
            vz=v_world_norm[2],
            yaw=yaw,
            fov=fov
        )
        
    print(f"Added {G.number_of_nodes()} nodes with world centers and FOV cones.")
    
    print("\n--- STEP 3: COMPUTING GEOMETRIC CANDIDATE EDGES & OVERLAPS ---")
    # Adjacency rules: Distance <= 20.0 meters, Dir dot product > -0.5
    distance_threshold = 20.0
    dot_threshold = -0.5
    cone_radius = 15.0  # Fixed visual radius for overlap checking (meters)
    
    candidate_edges = []
    for i in range(1, 9):
        for j in range(i + 1, 9):
            n1 = G.nodes[i]
            n2 = G.nodes[j]
            p1 = np.array([n1["x"], n1["y"], n1["z"]])
            p2 = np.array([n2["x"], n2["y"], n2["z"]])
            dist = np.linalg.norm(p1 - p2)
            
            v1_3d = np.array([n1["vx"], n1["vy"], n1["vz"]])
            v2_3d = np.array([n2["vx"], n2["vy"], n2["vz"]])
            dot = np.dot(v1_3d, v2_3d)
            
            if dist <= distance_threshold and dot > dot_threshold:
                # Check for visual cone overlap using 2D wedge intersection
                w1 = get_wedge_polygon((n1["x"], n1["y"]), cone_radius, n1["yaw"] - n1["fov"]/2, n1["yaw"] + n1["fov"]/2)
                w2 = get_wedge_polygon((n2["x"], n2["y"]), cone_radius, n2["yaw"] - n2["fov"]/2, n2["yaw"] + n2["fov"]/2)
                
                if wedges_intersect(w1, w2):
                    edge_type = "fov_overlap"
                else:
                    edge_type = "proximity_only"
                    
                G.add_edge(i, j, distance=float(dist), dot_product=float(dot), edge_type=edge_type)
                candidate_edges.append((i, j, dist, dot, edge_type))
                
    print(f"Found {len(candidate_edges)} candidate edges:")
    for edge in candidate_edges:
        print(f"  Cam {edge[0]} <-> Cam {edge[1]} | Distance: {edge[2]:.2f}m, Dot: {edge[3]:.2f} | Type: {edge[4]}")
        
    # Check for isolated nodes
    isolated_nodes = list(nx.isolates(G))
    if isolated_nodes:
        print(f"\n[WARNING] Isolated nodes found: {isolated_nodes}")
    else:
        print("\n[SUCCESS] All camera nodes are connected in the candidate graph!")
        
    print("\n--- STEP 4: PLOTTING TOP-DOWN FOV CONE TOPOLOGY DIAGRAM ---")
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 1. Draw wedges/cones first so they sit in the background
    for i in G.nodes():
        node = G.nodes[i]
        color = CAMERA_COLORS[i]
        
        # Wedge details
        center = (node["x"], node["y"])
        yaw = node["yaw"]
        fov = node["fov"]
        theta1 = yaw - fov / 2.0
        theta2 = yaw + fov / 2.0
        
        wedge = Wedge(center, cone_radius, theta1, theta2, facecolor=color, alpha=0.25, edgecolor=color, linewidth=1.5)
        ax.add_patch(wedge)
        
    # 2. Draw connections (edges)
    for i, j in G.edges():
        edge_data = G.edges[i, j]
        n1 = G.nodes[i]
        n2 = G.nodes[j]
        
        if edge_data["edge_type"] == "fov_overlap":
            # Solid line for visual overlap
            ax.plot([n1["x"], n2["x"]], [n1["y"], n2["y"]], color="#333333", linestyle="-", linewidth=2.0, zorder=3)
        else:
            # Thin dashed line for walk-only proximity
            ax.plot([n1["x"], n2["x"]], [n1["y"], n2["y"]], color="#999999", linestyle="--", linewidth=1.0, zorder=3)
            
    # 3. Draw camera dots and labels
    for i in G.nodes():
        node = G.nodes[i]
        color = CAMERA_COLORS[i]
        ax.scatter(node["x"], node["y"], color=color, edgecolor="black", s=120, zorder=4)
        ax.text(node["x"] + 0.6, node["y"] + 0.6, f"C{i}", fontsize=11, fontweight="bold", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
                
    ax.set_title("SAIVT-SoftBio Camera Network Topology Diagram (FOV Cones)", fontsize=14, fontweight="bold")
    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Y (meters)", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_aspect("equal", adjustable="box")
    
    # Set plot bounds with padding
    xs = [G.nodes[i]["x"] for i in G.nodes()]
    ys = [G.nodes[i]["y"] for i in G.nodes()]
    ax.set_xlim(min(xs) - 8, max(xs) + 8)
    ax.set_ylim(min(ys) - 8, max(ys) + 8)
    
    plt.savefig(DIAGRAM_OUT_PATH, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Topology FOV Diagram saved to {DIAGRAM_OUT_PATH}")
    
    print("\n--- STEP 5: RENDERING ENHANCED GRAPH WITH PYVIS ---")
    net = Network(height="750px", width="100%", bgcolor="#f8f9fa", font_color="black", directed=False)
    net.toggle_physics(False)
    
    # Scale coordinates to fit nicely on HTML Canvas (multiplying by 15)
    # We invert Y so that positive Y is rendered upwards on screen
    for cam_idx in G.nodes():
        node = G.nodes[cam_idx]
        color = CAMERA_COLORS[cam_idx]
        tooltip = (
            f"Camera {cam_idx}<br>"
            f"Position: ({node['x']:.2f}, {node['y']:.2f}, {node['z']:.2f})<br>"
            f"Direction: ({node['vx']:.2f}, {node['vy']:.2f}, {node['vz']:.2f})<br>"
            f"Pan angle: {node['yaw']:.1f}&deg;<br>"
            f"FOV: {node['fov']:.1f}&deg;"
        )
        
        net.add_node(
            cam_idx,
            label=f"Cam {cam_idx}",
            title=tooltip,
            x=node["x"] * 15,
            y=-node["y"] * 15,
            physics=False,
            color=color,
            size=25
        )
        
    # Add edges to pyvis network
    for i, j in G.edges():
        edge_data = G.edges[i, j]
        is_overlap = edge_data["edge_type"] == "fov_overlap"
        
        edge_title = (
            f"Distance: {edge_data['distance']:.2f}m<br>"
            f"Dir Dot: {edge_data['dot_product']:.2f}<br>"
            f"Type: {edge_data['edge_type'].upper()}"
        )
        
        edge_color = "#333333" if is_overlap else "#b5c2c7"
        edge_width = 3 if is_overlap else 1
        is_dashed = not is_overlap
        
        net.add_edge(
            i, j, 
            title=edge_title, 
            color=edge_color, 
            width=edge_width, 
            dashed=is_dashed
        )
        
    net.save_graph(HTML_OUT_PATH)
    print(f"Enhanced PyVis visualization saved to {HTML_OUT_PATH}")

if __name__ == "__main__":
    main()
