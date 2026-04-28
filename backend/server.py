import json
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from models import pointnet_cls
import os
import shutil
import torch
import laspy
from models.pointnet2_sem_seg import get_model as get_sem_model
from models.mep_sem_seg import get_model as get_mep_model
from worker import meta_path, start_worker, RAW_DIR, POINTCLOUD_DIR, write_meta, Job, job_queue

app = Flask(__name__)
CORS(app, supports_credentials=True)

# === Load PointNet classification model (TensorFlow) ===
MODEL_PATH = 'log/model.ckpt'
NUM_POINTS = 2048
NUM_CLASSES = 40

pointclouds_pl = tf.placeholder(tf.float32, shape=(1, NUM_POINTS, 3))
is_training_pl = tf.placeholder(tf.bool, shape=())
pred, _ = pointnet_cls.get_model(pointclouds_pl, is_training_pl)
pred_softmax = tf.nn.softmax(pred)

saver = tf.train.Saver()
sess = tf.Session()
saver.restore(sess, MODEL_PATH)

classes = [
    'airplane','bathtub','bed','bench','bookshelf','bottle','bowl','car','chair','cone',
    'cup','curtain','desk','door','dresser','flower_pot','glass_box','guitar','keyboard',
    'lamp','laptop','mantel','monitor','night_stand','person','piano','plant','radio',
    'range_hood','sink','sofa','stairs','stool','table','tent','toilet','tv_stand',
    'vase','wardrobe','xbox'
]

# === Load PointNet2 semantic segmentation model (PyTorch) ===
SEM_CLASSES = ['ceiling','floor','wall','beam','column','window','door',
               'table','chair','sofa','bookcase','board','clutter']
NUM_SEM_CLASSES = 13
NUM_SEM_POINTS = 4096
BLOCK_SIZE = 1.0  # 1m x 1m spatial blocks, same as training

sem_model = get_sem_model(NUM_SEM_CLASSES)
checkpoint = torch.load('log/sem_seg/best_model_s3dis.pth', map_location='cpu', weights_only=False)
sem_model.load_state_dict(checkpoint['model_state_dict'])
sem_model.eval()

# === Load MEP PointNet++ models (PyTorch) ===
# MEP Dataset — 8-class model
MEP_8_CLASSES = ['ceiling', 'floor', 'wall', 'beam', 'duct', 'pipe', 'equipment', 'cable_tray']
NUM_MEP_8_CLASSES = 8

mep_8_model = get_mep_model(num_classes=NUM_MEP_8_CLASSES, in_channels=6)
try:
    mep_8_ckpt = torch.load('log/sem_seg/best_model_8class.pth', map_location='cpu', weights_only=False)
    mep_8_model.load_state_dict(mep_8_ckpt['model_state_dict'])
    mep_8_model.eval()
    MEP_8_AVAILABLE = True
except Exception as e:
    print(f"[WARN] MEP 8-class model not loaded: {e}")
    MEP_8_AVAILABLE = False

# MEP Dataset — binary model (MEP vs non-MEP)
MEP_BINARY_CLASSES = ['non_mep', 'mep']
NUM_MEP_BINARY_CLASSES = 2

mep_binary_model = get_mep_model(num_classes=NUM_MEP_BINARY_CLASSES, in_channels=6)
try:
    mep_binary_ckpt = torch.load('log/sem_seg/best_model_binary.pth', map_location='cpu', weights_only=False)
    mep_binary_model.load_state_dict(mep_binary_ckpt['model_state_dict'])
    mep_binary_model.eval()
    MEP_BINARY_AVAILABLE = True
except Exception as e:
    print(f"[WARN] MEP binary model not loaded: {e}")
    MEP_BINARY_AVAILABLE = False

# MEP Dataset — MEP-only model (segments only MEP classes)
MEP_ONLY_CLASSES = ['duct', 'pipe', 'equipment', 'cable_tray']
NUM_MEP_ONLY_CLASSES = 4

mep_only_model = get_mep_model(num_classes=NUM_MEP_ONLY_CLASSES, in_channels=6)
try:
    mep_only_ckpt = torch.load('log/sem_seg/best_model_mep_only.pth', map_location='cpu', weights_only=False)
    mep_only_model.load_state_dict(mep_only_ckpt['model_state_dict'])
    mep_only_model.eval()
    MEP_ONLY_AVAILABLE = True
except Exception as e:
    print(f"[WARN] MEP-only model not loaded: {e}")
    MEP_ONLY_AVAILABLE = False

MEP_8_LABEL_COLORS = {
    0: [152, 223, 138],  # ceiling
    1: [174, 199, 232],  # floor
    2: [255, 187, 120],  # wall
    3: [188, 189, 34],   # beam
    4: [31, 119, 180],   # duct
    5: [255, 127, 14],   # pipe
    6: [44, 160, 44],    # equipment
    7: [214, 39, 40],    # cable_tray
}

MEP_BINARY_LABEL_COLORS = {
    0: [200, 200, 200],  # non_mep (gray)
    1: [31, 119, 180],   # mep (blue)
}

MEP_ONLY_LABEL_COLORS = {
    0: [31, 119, 180],   # duct
    1: [255, 127, 14],   # pipe
    2: [44, 160, 44],    # equipment
    3: [214, 39, 40],    # cable_tray
}

# Map model names to their config
MEP_MODEL_REGISTRY = {
    'mep_8class': {
        'model': mep_8_model,
        'available': MEP_8_AVAILABLE,
        'classes': MEP_8_CLASSES,
        'num_classes': NUM_MEP_8_CLASSES,
        'colors': MEP_8_LABEL_COLORS,
        'label': 'MEP 8-Class',
    },
    'mep_binary': {
        'model': mep_binary_model,
        'available': MEP_BINARY_AVAILABLE,
        'classes': MEP_BINARY_CLASSES,
        'num_classes': NUM_MEP_BINARY_CLASSES,
        'colors': MEP_BINARY_LABEL_COLORS,
        'label': 'MEP Binary (MEP vs non-MEP)',
    },
    'mep_only': {
        'model': mep_only_model,
        'available': MEP_ONLY_AVAILABLE,
        'classes': MEP_ONLY_CLASSES,
        'num_classes': NUM_MEP_ONLY_CLASSES,
        'colors': MEP_ONLY_LABEL_COLORS,
        'label': 'MEP Only (4-Class)',
    },
}

LABEL_COLORS = {
    0:  [152, 223, 138],  # ceiling
    1:  [174, 199, 232],  # floor
    2:  [255, 187, 120],  # wall
    3:  [188, 189, 34],   # beam
    4:  [140, 86,  75],   # column
    5:  [255, 152, 150],  # window
    6:  [214, 39,  40],   # door
    7:  [197, 176, 213],  # table
    8:  [148, 103, 189],  # chair
    9:  [196, 156, 148],  # sofa
    10: [23,  190, 207],  # bookcase
    11: [247, 182, 210],  # board
    12: [219, 219, 141],  # clutter
}


def segment_room(points):
    """
    Splits a full room point cloud into 1m x 1m blocks, runs the model on
    each block, and stitches per-point predictions back together.

    points: np.ndarray of shape (N, 6) — XYZ + RGB
    returns: np.ndarray of shape (N,) — predicted label per point
    """
    xyz = points[:, :3]
    rgb = points[:, 3:6]
    rgb_norm = rgb / 255.0

    xy_min = xyz[:, :2].min(axis=0)
    xy_max = xyz[:, :2].max(axis=0)

    N = xyz.shape[0]
    vote_label_pool = np.zeros((N, NUM_SEM_CLASSES), dtype=np.float32)

    num_passes = 3
    for _ in range(num_passes):
        x_blocks = np.arange(xy_min[0], xy_max[0], BLOCK_SIZE)
        y_blocks = np.arange(xy_min[1], xy_max[1], BLOCK_SIZE)

        for x in x_blocks:
            for y in y_blocks:
                mask = (
                    (xyz[:, 0] >= x) & (xyz[:, 0] < x + BLOCK_SIZE) &
                    (xyz[:, 1] >= y) & (xyz[:, 1] < y + BLOCK_SIZE)
                )
                block_idx = np.where(mask)[0]

                if len(block_idx) == 0:
                    continue

                block_xyz = xyz[block_idx]
                block_rgb = rgb_norm[block_idx]

                if len(block_idx) >= NUM_SEM_POINTS:
                    sample_idx = np.random.choice(len(block_idx), NUM_SEM_POINTS, replace=False)
                else:
                    sample_idx = np.concatenate([
                        np.arange(len(block_idx)),
                        np.random.choice(len(block_idx), NUM_SEM_POINTS - len(block_idx), replace=True)
                    ])

                sampled_xyz = block_xyz[sample_idx]
                sampled_rgb = block_rgb[sample_idx]

                xyz_min_b = sampled_xyz.min(axis=0)
                xyz_max_b = sampled_xyz.max(axis=0)
                sampled_xyz_local = (sampled_xyz - xyz_min_b) / (xyz_max_b - xyz_min_b + 1e-8)

                features = np.hstack([sampled_xyz, sampled_rgb, sampled_xyz_local])  # (N, 9)

                tensor = torch.from_numpy(features.T).unsqueeze(0).float()
                with torch.no_grad():
                    pred_out, _ = sem_model(tensor)
                    pred_scores = torch.softmax(pred_out, dim=2).squeeze(0).numpy()

                original_idx = block_idx[sample_idx]
                for i, orig_i in enumerate(original_idx):
                    vote_label_pool[orig_i] += pred_scores[i]

    pred_labels = np.argmax(vote_label_pool, axis=1)
    no_vote_mask = vote_label_pool.sum(axis=1) == 0
    pred_labels[no_vote_mask] = 12

    return pred_labels


def write_colored_las(name, points, pred_labels, label_colors=None):
    """
    Writes a .las file with per-point RGB colors based on predicted labels.
    Saves to RAW_DIR so the worker can convert it with PotreeConverter.
    label_colors: dict mapping int label -> [R, G, B]. Defaults to LABEL_COLORS (s3dis).
    """
    if label_colors is None:
        label_colors = LABEL_COLORS
    xyz = points[:, :3]
    colors = np.array([label_colors[int(l)] for l in pred_labels], dtype=np.uint16)
    # LAS stores colors as 16-bit (0-65535), scale from 8-bit (0-255)
    colors_16bit = (colors * 256).astype(np.uint16)

    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])

    las = laspy.LasData(header=header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.red = colors_16bit[:, 0]
    las.green = colors_16bit[:, 1]
    las.blue = colors_16bit[:, 2]

    las.classification = pred_labels.astype(np.uint8)

    out_path = os.path.join(RAW_DIR, f"{name}.las")
    las.write(out_path)
    return out_path


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    points = np.loadtxt(file).astype(np.float32)

    points_xyz = points[:, :3] if points.shape[1] >= 3 else points

    if points_xyz.shape[0] > NUM_POINTS:
        idx = np.random.choice(points_xyz.shape[0], NUM_POINTS, replace=False)
        points_xyz = points_xyz[idx, :]
    elif points_xyz.shape[0] < NUM_POINTS:
        pad = np.zeros((NUM_POINTS - points_xyz.shape[0], 3), dtype=np.float32)
        points_xyz = np.vstack((points_xyz, pad))

    points_xyz = np.expand_dims(points_xyz, axis=0)
    pred_val = sess.run(pred_softmax, feed_dict={pointclouds_pl: points_xyz, is_training_pl: False})
    pred_class = np.argmax(pred_val, axis=1)[0]
    confidence = float(np.max(pred_val))

    return jsonify({
        "predicted_index": int(pred_class),
        "predicted_label": classes[pred_class],
        "confidence": round(confidence * 100, 2)
    })


def segment_room_mep(points, model_key):
    """
    Runs the selected MEP model on a point cloud.
    points: np.ndarray of shape (N, 6) — XYZ + RGB
    model_key: one of 'mep_8class', 'mep_binary', 'mep_only'
    returns: (pred_labels np.ndarray (N,), colors dict, class_names list)
    """
    cfg = MEP_MODEL_REGISTRY[model_key]
    if not cfg['available']:
        raise RuntimeError(f"Model '{model_key}' weights are not loaded.")

    model = cfg['model']
    num_classes = cfg['num_classes']
    colors = cfg['colors']
    classes = cfg['classes']

    xyz = points[:, :3]
    rgb = points[:, 3:6] if points.shape[1] >= 6 else np.zeros((len(points), 3), dtype=np.float32)
    rgb_norm = rgb / 255.0

    xy_min = xyz[:, :2].min(axis=0)
    xy_max = xyz[:, :2].max(axis=0)

    N = xyz.shape[0]
    vote_label_pool = np.zeros((N, num_classes), dtype=np.float32)

    num_passes = 3
    for _ in range(num_passes):
        x_blocks = np.arange(xy_min[0], xy_max[0], BLOCK_SIZE)
        y_blocks = np.arange(xy_min[1], xy_max[1], BLOCK_SIZE)

        for bx in x_blocks:
            for by in y_blocks:
                mask = (
                    (xyz[:, 0] >= bx) & (xyz[:, 0] < bx + BLOCK_SIZE) &
                    (xyz[:, 1] >= by) & (xyz[:, 1] < by + BLOCK_SIZE)
                )
                block_idx = np.where(mask)[0]
                if len(block_idx) == 0:
                    continue

                block_xyz = xyz[block_idx]
                block_rgb = rgb_norm[block_idx]

                if len(block_idx) >= NUM_SEM_POINTS:
                    sample_idx = np.random.choice(len(block_idx), NUM_SEM_POINTS, replace=False)
                else:
                    sample_idx = np.concatenate([
                        np.arange(len(block_idx)),
                        np.random.choice(len(block_idx), NUM_SEM_POINTS - len(block_idx), replace=True)
                    ])

                sampled_xyz = block_xyz[sample_idx]
                sampled_rgb = block_rgb[sample_idx]

                xyz_min_b = sampled_xyz.min(axis=0)
                xyz_max_b = sampled_xyz.max(axis=0)
                sampled_xyz_local = (sampled_xyz - xyz_min_b) / (xyz_max_b - xyz_min_b + 1e-8)

                # MEP model: raw_xyz + rgb_norm + local_xyz → (B, 9, N)
                features = np.hstack([sampled_xyz, sampled_rgb, sampled_xyz_local])  # (N, 9)
                tensor = torch.from_numpy(features.T).unsqueeze(0).float()           # (1, 9, N)

                with torch.no_grad():
                    pred_out, _ = model(tensor)                         # (1, N, num_classes)
                    pred_scores = torch.softmax(pred_out, dim=2).squeeze(0).numpy()

                original_idx = block_idx[sample_idx]
                for i, orig_i in enumerate(original_idx):
                    vote_label_pool[orig_i] += pred_scores[i]

    pred_labels = np.argmax(vote_label_pool, axis=1)
    no_vote_mask = vote_label_pool.sum(axis=1) == 0
    pred_labels[no_vote_mask] = num_classes - 1

    return pred_labels, colors, classes


@app.route('/api/models', methods=['GET'])
def list_models():
    """Returns available segmentation models and their metadata."""
    models = [
        {
            'key': 's3dis',
            'label': 'PointNet++ S3DIS (13-Class)',
            'available': True,
            'classes': SEM_CLASSES,
            'colors': {str(k): v for k, v in LABEL_COLORS.items()},
        }
    ]
    for key, cfg in MEP_MODEL_REGISTRY.items():
        models.append({
            'key': key,
            'label': cfg['label'],
            'available': cfg['available'],
            'classes': cfg['classes'],
            'colors': {str(k): v for k, v in cfg['colors'].items()},
        })
    return jsonify(models)


@app.route('/predict_sem_seg', methods=['POST'])
def predict_sem_seg():
    """Runs segmentation and returns 50k points for Plotly visualization."""
    file = request.files['file']
    model_key = request.form.get('model', 's3dis')
    points = np.loadtxt(file).astype(np.float32)

    if model_key == 's3dis':
        pred_labels = segment_room(points)
        label_colors = LABEL_COLORS
        label_classes = SEM_CLASSES
    elif model_key in MEP_MODEL_REGISTRY:
        pred_labels, label_colors, label_classes = segment_room_mep(points, model_key)
    else:
        return jsonify({'error': f'Unknown model: {model_key}'}), 400

    xyz = points[:, :3]

    MAX_VIS_POINTS = 50000
    if len(pred_labels) > MAX_VIS_POINTS:
        vis_idx = np.random.choice(len(pred_labels), MAX_VIS_POINTS, replace=False)
    else:
        vis_idx = np.arange(len(pred_labels))

    xyz_vis = xyz[vis_idx]
    colors_vis = [label_colors[int(pred_labels[i])] for i in vis_idx]
    label_names_vis = [label_classes[int(pred_labels[i])] for i in vis_idx]

    legend = [
        {"label": label_classes[k], "color": label_colors[k]}
        for k in sorted(label_colors.keys())
    ]

    return jsonify({
        "x": xyz_vis[:, 0].tolist(),
        "y": xyz_vis[:, 1].tolist(),
        "z": xyz_vis[:, 2].tolist(),
        "colors": colors_vis,
        "label_names": label_names_vis,
        "legend": legend,
    })


@app.route('/predict_sem_seg_potree', methods=['POST'])
def predict_sem_seg_potree():
    """
    Runs full semantic segmentation on all points, writes a colored .las file,
    and queues it through the existing PotreeConverter worker pipeline.
    Returns the name so the frontend can poll /api/pointclouds and redirect
    to the Potree viewer when conversion is complete.
    """
    file = request.files['file']
    name = request.form.get('name', '').strip()
    description = request.form.get('description', '').strip()
    model_key = request.form.get('model', 's3dis')

    if not name:
        return jsonify({"error": "Missing name"}), 400

    pc_dir = os.path.join(POINTCLOUD_DIR, name)
    if os.path.exists(pc_dir):
        return jsonify({"error": "A point cloud with this name already exists"}), 400

    points = np.loadtxt(file).astype(np.float32)

    # Run full segmentation on all points using the selected model
    if model_key == 's3dis':
        pred_labels = segment_room(points)
        label_colors = LABEL_COLORS
    elif model_key in MEP_MODEL_REGISTRY:
        pred_labels, label_colors, _ = segment_room_mep(points, model_key)
    else:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    # Write colored .las file to RAW_DIR for PotreeConverter
    write_colored_las(name, points, pred_labels, label_colors=label_colors)

    # Set up Potree output directory and meta
    os.makedirs(pc_dir)
    meta = {
        "name": name,
        "description": description if description else "Semantic segmentation result",
        "status": "pending",
        "model_key": model_key
    }
    write_meta(name, meta)

    # Queue for PotreeConverter
    job_queue.put(Job(name))

    return jsonify({"name": name, "status": "queued"})


@app.route('/potree/libs/<path:filename>')
def potree_libs(filename):
    potree_libs_dir = os.path.join(os.path.dirname(__file__), 'potree', 'libs')
    return send_from_directory(potree_libs_dir, filename)

@app.route('/pointclouds/<cloud_name>/<path:filename>')
def pointcloud_file(cloud_name, filename):
    base_dir = os.path.join(os.path.dirname(__file__), 'data', 'pointclouds', cloud_name)
    return send_from_directory(base_dir, filename)

@app.route('/viewer/<cloud_name>')
def viewer(cloud_name):
    pointcloud_url = f'/pointclouds/{cloud_name}/metadata.json'
    mp = meta_path(cloud_name)
    model_key = 's3dis'
    if os.path.exists(mp):
        with open(mp) as f:
            meta = json.load(f)
            model_key = meta.get('model_key', 's3dis')
    return render_template('viewer.html', pointcloud_url=pointcloud_url,
                           cloud_name=cloud_name, model_key=model_key)

@app.route("/api/pointclouds", methods=["GET"])
def list_pointclouds():
    status_map = {}
    for name in os.listdir(POINTCLOUD_DIR):
        mp = meta_path(name)
        if os.path.exists(mp):
            with open(mp) as f:
                meta = json.load(f)
                status = meta.get("status", "unknown")
                error = meta.get("error", None)
                desc = meta.get("description", "")
                status_map.setdefault(status, []).append((name, error, desc))
    return jsonify(status_map)


@app.route("/api/pointclouds/upload", methods=["POST"])
def upload_pointcloud():
    file = request.files.get("file")
    name = request.form.get("name")
    description = request.form.get("description")

    if not file or not name:
        return jsonify({"error": "Missing file or name"}), 400

    pc_dir = os.path.join(POINTCLOUD_DIR, name)
    if os.path.exists(pc_dir):
        return jsonify({"error": "A pointcloud with this name already exists"}), 400

    extension = file.filename.split('.')[-1].lower()

    if extension != 'laz' and extension != 'las':
        return jsonify({"error": "Only .laz and .las files are supported"}), 400

    # Save raw file
    raw_path = os.path.join(RAW_DIR, f"{name}.{extension}")
    file.save(raw_path)

    # Create folder
    os.makedirs(pc_dir)

    # Create meta.json
    meta = {
        "name": name,
        "description": description,
        "status": "pending"
    }
    write_meta(name, meta)

    # Queue job
    job_queue.put(Job(name))

    return jsonify({"message": "Upload successful", "name": name})

@app.route('/api/pointclouds/delete', methods=['POST'])
def delete_pointcloud():
    data = request.get_json()
    name = data.get('name')

    if not name:
        return jsonify({"error": "Missing pointcloud name"}), 400

    pc_dir = os.path.join(POINTCLOUD_DIR, name)
    raw_path = os.path.join(RAW_DIR, f"{name}.laz")
    raw_path_2 = os.path.join(RAW_DIR, f"{name}.las")

    # Remove the pointcloud directory if it exists
    if os.path.exists(pc_dir) and os.path.isdir(pc_dir):
        shutil.rmtree(pc_dir)

    # Remove the raw file if it exists
    if os.path.exists(raw_path) and os.path.isfile(raw_path):
        os.remove(raw_path)

    if os.path.exists(raw_path_2) and os.path.isfile(raw_path_2):
        os.remove(raw_path_2)

    return jsonify({"message": "Pointcloud deleted", "name": name})

@app.route('/api/pointclouds/download/<name>', methods=['GET'])
def download_pointcloud(name):
    """Download the raw .las file for a point cloud."""
    for ext in ('las', 'laz'):
        raw_path = os.path.join(RAW_DIR, f"{name}.{ext}")
        if os.path.exists(raw_path):
            return send_from_directory(RAW_DIR, f"{name}.{ext}",
                                       as_attachment=True,
                                       download_name=f"{name}.{ext}")
    return jsonify({"error": "File not found"}), 404

@app.route("/debug/jobqueue")
def debug_jobqueue():
    q = list(job_queue.queue)
    return jsonify([job.name for job in q])

start_worker()
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(POINTCLOUD_DIR, exist_ok=True)

if __name__ == '__main__':
    # Enable debug mode based on environment
    debug_mode = os.getenv('FLASK_DEBUG', '0') == '1'
    app.run(debug=debug_mode, host='0.0.0.0', port=8080)