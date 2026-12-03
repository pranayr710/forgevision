import os
import cv2
import numpy as np
import base64
from flask import Flask, request, jsonify
import json
import time
import uuid

# Absolute paths for stability
# Paths relative to the repository; override with environment variables.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIPER_BIN = os.environ.get("FORGEVISION_CALIPER",
                             os.path.join(PROJECT_ROOT, "build", "metrology", "caliper"))
SCREW_ENGINE_DIR = os.environ.get("FORGEVISION_SCREW_ENGINE",
                                  os.path.join(PROJECT_ROOT, "anomaly", "screw"))

import sys
sys.path.append(SCREW_ENGINE_DIR)
from screw_inference import ScrewDetector

app = Flask(__name__)

# Global state
print("[INFO] Initializing Unified Surface Defect Engine (PatchCore CPU)...")
try:
    unified_engine = ScrewDetector(device='cpu')
except Exception as e:
    print(f"[ERROR] Failed to load AI Engine: {e}")
    unified_engine = None

BASELINE_SCORES = []
CALIBRATION_LIMIT = 5
BASELINE_MEAN = 0.0
BASELINE_STD = 0.0

# STRICT GLOBAL METROLOGY TARGETS
TARGET_LENGTH_MM = 47.00
TARGET_DIAM_MM = 15.92
METROLOGY_TOLERANCE = 0.20

def part_presence_gate(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    std_dev = np.std(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = max([cv2.contourArea(c) for c in contours]) if contours else 0
    return (max_area > 5000) and (std_dev > 5.0), {"std_dev": std_dev, "max_area": max_area}

def classify_surface_defect(img_bgr):
    if unified_engine is None:
        return {"status": "ERROR", "anomalyScore": 0, "images": {}, "defectName": "AI Engine Down"}
    img_resized = cv2.resize(img_bgr, (256, 256))
    result = unified_engine.infer(img_resized)
    anomaly_score = result['anomaly_score']
    
    CALIBRATION_FIXED_THRESHOLD = 7.5
    if len(BASELINE_SCORES) < CALIBRATION_LIMIT:
        if anomaly_score < CALIBRATION_FIXED_THRESHOLD:
            BASELINE_SCORES.append(anomaly_score)
        active_threshold = CALIBRATION_FIXED_THRESHOLD
    else:
        active_threshold = max(BASELINE_MEAN + (2.5 * BASELINE_STD), 6.5)

    is_defective = anomaly_score > active_threshold
    orig_res = (img_bgr.shape[1], img_bgr.shape[0])
    heatmap_colored = cv2.resize(result['heatmap'], orig_res)
    heatmap_overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_colored, 0.4, 0)
    
    _, buf_orig = cv2.imencode('.jpg', img_bgr)
    _, buf_heat = cv2.imencode('.jpg', heatmap_overlay)
    
    return {
        "status": "DEFECTIVE" if is_defective else "NOMINAL",
        "anomalyScore": round(float(anomaly_score), 4),
        "defectName": f"Surface Anomaly ({anomaly_score:.2f})" if is_defective else "Surface Nominal",
        "images": {
            "original": base64.b64encode(buf_orig).decode('utf-8'),
            "heatmap": base64.b64encode(buf_heat).decode('utf-8')
        }
    }

@app.route('/inspect', methods=['POST'])
def inspect():
    data = request.json
    # profile is ignored in the final decision; all parts must match the bolt standard
    image_b64 = data.get('image')
    
    if not image_b64:
        return jsonify({"error": "No image data"}), 400

    img_bgr = cv2.imdecode(np.frombuffer(base64.b64decode(image_b64), np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        return jsonify({"error": "Invalid image"}), 400

    # 1. Presence Gate
    is_part, _ = part_presence_gate(img_bgr)
    if not is_part:
        return jsonify({"status": "NO_PART", "logged": False})

    # 2. MANDATORY METROLOGY (EVERY PART MUST MATCH TARGET BOLT)
    # Use unique filename to prevent race conditions during parallel requests
    request_id = str(uuid.uuid4())
    tmp_path = f"/tmp/inspection_{request_id}.png"
    cv2.imwrite(tmp_path, img_bgr)
    
    metrology_valid = False
    metrology_desc = "METROLOGY NG: Object is NOT a 47mm Bolt"
    bolt_metrics = None

    try:
        cmd = [CALIPER_BIN, tmp_path, "--json"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        lines = proc.stdout.strip().split('\n')
        res_json = None
        for l in reversed(lines):
            if l.startswith('{') and l.endswith('}'):
                res_json = json.loads(l)
                break
        
        if res_json and res_json.get('valid', False):
            len_val = res_json.get('length_mm', 0)
            diam_val = res_json.get('diameter_mm', 0)
            bolt_metrics = {"length_mm": len_val, "diameter_mm": diam_val}
            
            len_err = abs(len_val - TARGET_LENGTH_MM)
            diam_err = abs(diam_val - TARGET_DIAM_MM)
            
            if len_err <= METROLOGY_TOLERANCE and diam_err <= METROLOGY_TOLERANCE:
                metrology_valid = True
                metrology_desc = f"Dimensions OK ({len_val:.2f}mm, {diam_val:.2f}mm)"
            else:
                metrology_desc = f"NG: Dimension Mismatch (L={len_val:.2f}, D={diam_val:.2f})"
        else:
            metrology_desc = "NG: Object does not match Bolt profile"
    except Exception as e:
        metrology_desc = f"NG: Metrology Error: {str(e)}"
    finally:
        # Cleanup unique temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # 3. SURFACE INSPECTION
    surface_result = classify_surface_defect(img_bgr)
    
    # 4. FINAL VERDICT (UNIFIED)
    # MUST be Surface NOMINAL AND Metrology VALID
    final_verdict = "GOOD" if (surface_result["status"] == "NOMINAL" and metrology_valid) else "NG"
    
    if final_verdict == "NG":
        if not metrology_valid:
            final_defect_name = metrology_desc
        else:
            final_defect_name = surface_result["defectName"]
    else:
        final_defect_name = f"PASSED: Surface OK + {metrology_desc}"

    print(f"[RESULT] {final_verdict} | {final_defect_name}")

    return jsonify({
        "status": final_verdict,
        "anomalyScore": surface_result["anomalyScore"],
        "defectName": final_defect_name,
        "images": surface_result["images"],
        "metrology": bolt_metrics
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005)
