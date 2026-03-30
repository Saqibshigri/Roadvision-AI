 

import os, io, sys, base64
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent   # same folder as app.py
sys.path.insert(0, str(BASE_DIR))

# Guard: verify required files are present
_missing = [f for f in ["index.html", "app.js", "segmentation_utils.py"]
            if not (BASE_DIR / f).exists()]
if _missing:
    print("\n" + "!"*50)
    print(f"  ERROR: missing in {BASE_DIR}:")
    for m in _missing: print(f"    ✗  {m}")
    print("!"*50 + "\n")
    sys.exit(1)

from flask import Flask, request, jsonify, send_from_directory, make_response
from PIL import Image

app = Flask(__name__)

CLASS_NAMES  = ["sky", "road", "sidewalk", "vegetation", "vehicle", "lane_marking"]
CLASS_COLORS = {0:(70,130,180),1:(128,64,128),2:(244,35,232),
                3:(107,142,35),4:(0,0,142),5:(220,220,0)}
inference_count = 0

@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"]  = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp

@app.before_request
def handle_options():
    if request.method == "OPTIONS":
        r = make_response(); r.status_code = 204
        r.headers["Access-Control-Allow-Origin"]  = "*"
        r.headers["Access-Control-Allow-Headers"] = "Content-Type"
        r.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return r

# Static — served directly from BASE_DIR (flat layout)
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")

@app.route("/app.js")
def serve_js():
    return send_from_directory(BASE_DIR, "app.js")

@app.route("/favicon.ico")
def favicon():
    return "", 204

@app.route("/api/status")
def status():
    torch_ok = model_ok = False
    try:
        import torch; torch_ok = True
        model_ok = (BASE_DIR / "models" / "road_segmentation_unet.pth").exists()
    except ImportError:
        pass
    return jsonify({"status":"running","torch_available":torch_ok,
                    "model_loaded":model_ok,
                    "mode":"unet" if model_ok else ("heuristic_cv" if not torch_ok else "untrained"),
                    "num_classes":len(CLASS_NAMES),"inference_count":inference_count,
                    "classes":CLASS_NAMES})

@app.route("/api/classes")
def api_classes():
    return jsonify([{"id":i,"name":n,"color":list(CLASS_COLORS[i])}
                    for i,n in enumerate(CLASS_NAMES)])

@app.route("/api/segment", methods=["POST","OPTIONS"])
def segment():
    global inference_count
    if "image" not in request.files:
        return jsonify({"error":"Send image as multipart field 'image'"}), 400
    try:
        from segmentation_utils import segment_image
        result = segment_image(request.files["image"].read())
        inference_count += 1
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({"error":str(e),"trace":traceback.format_exc()}), 500

@app.route("/api/segment/base64", methods=["POST","OPTIONS"])
def segment_b64():
    global inference_count
    body = request.get_json()
    if not body or "image" not in body:
        return jsonify({"error":"POST JSON {'image':'<base64>'}"}), 400
    try:
        from segmentation_utils import segment_image
        result = segment_image(base64.b64decode(body["image"].split(",")[-1]))
        inference_count += 1
        return jsonify(result)
    except Exception as e:
        return jsonify({"error":str(e)}), 500

@app.route("/api/demo")
def demo():
    global inference_count
    try:
        from segmentation_utils import segment_image, SyntheticSceneGenerator
        gen = SyntheticSceneGenerator(W=512, H=256)
        img_arr, _ = gen.generate()
        buf = io.BytesIO()
        Image.fromarray(img_arr).save(buf, format="JPEG", quality=90)
        result = segment_image(buf.getvalue())
        inference_count += 1
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({"error":str(e),"trace":traceback.format_exc()}), 500

@app.route("/api/generate-dataset", methods=["POST","OPTIONS"])
def gen_dataset():
    body = request.get_json() or {}
    n = min(int(body.get("n",100)), 500)
    try:
        from segmentation_utils import generate_dataset
        path = generate_dataset(str(BASE_DIR/"data"/"road_dataset"), n=n)
        return jsonify({"success":True,"path":path,"count":n})
    except Exception as e:
        return jsonify({"error":str(e)}), 500

if __name__ == "__main__":
    print("\n"+"="*50)
    print("  RoadVision AI")
    print("="*50)
    print(f"  Folder : {BASE_DIR}")
    print(f"  index.html            : OK")
    print(f"  app.js                : OK")
    print(f"  segmentation_utils.py : OK")
    try:
        import torch
        mp = BASE_DIR/"models"/"road_segmentation_unet.pth"
        print(f"  PyTorch  : {torch.__version__}")
        print(f"  Model    : {'ready' if mp.exists() else 'not trained — run: python train.py'}")
    except ImportError:
        print("  PyTorch  : not installed → heuristic CV mode")
    print(f"\n  http://localhost:5000")
    print("="*50+"\n")
    app.run(host="0.0.0.0", port=5000, debug=False)