import requests
import base64
import json
import os

# 1. Load a real working image and encode to Base64
image_path = os.environ.get("FORGEVISION_TEST_IMAGE", "metrology/testcase_1.jpeg")
with open(image_path, "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode('utf-8')

# 2. Set Parameters via REST API
# These parameters are used by the Metrology Engine to calibrate measurements
params = {
    "refShaftLengthMm": 47.0,
    "refShaftDiamMm": 15.92,
    "nRays": 100
}
print(f"Setting parameters for 'bolt' profile...")
resp = requests.post("http://localhost:3000/api/config/parameters/bolt", json=params, timeout=5)
print(f"Server Response: {resp.status_code} - {resp.json()}")

# 3. Trigger Actual Inspection via REST API
payload = {
    "operatorId": "live-integration-test",
    "lineId": "L-MAIN",
    "image": img_b64
}

print("\nTriggering Live REST Pipeline (App -> AI Service -> C++ Caliper)...")
try:
    # Full round trip: App -> gRPC logic -> Native Bridge -> C++ Binary
    resp = requests.post("http://localhost:3000/api/inspect", json=payload, timeout=20)
    print("\n[ACTUAL WORKING PIPELINE RESULT]")
    print(json.dumps(resp.json(), indent=2))
except Exception as e:
    print(f"Error during inspection: {e}")
