import os
import re

# Configuration
API_URL = "http://127.0.0.1:3000/api/inspect"
TRIGGER_URL = "http://127.0.0.1:3000/api/pipeline/simulate_trigger"

# Source management
# Frames to replay: FORGEVISION_FRAMES, else data/bolt_frames (bench/get_bolt_frames.py)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTCASES_DIR = os.environ.get("FORGEVISION_FRAMES", os.path.join(REPO, "data", "bolt_frames"))
IMAGE_PATHS = []

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

if os.path.exists(TESTCASES_DIR):
    bmps = [os.path.join(TESTCASES_DIR, f) for f in os.listdir(TESTCASES_DIR) if f.lower().endswith(('.bmp', '.jpeg', '.jpg', '.png'))]
    IMAGE_PATHS = sorted(bmps, key=natural_sort_key)

FPS = 1 # SYNC-SPEED (Matched to AI processing)

def get_base64_image(img, format='.jpg', quality=80):
    """
    Encodes image to base64. 
    Use .jpg for fast streaming, .png for lossless inspection.
    """
    h, w = img.shape[:2]
    # Resize only for preview stream
    if format == '.jpg' and w > 1280:
        scale = 1280.0 / w
        img = cv2.resize(img, (0,0), fx=scale, fy=scale)
    
    if format == '.jpg':
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    else:
        encode_param = [] # Default PNG compression
        
    _, buffer = cv2.imencode(format, img, encode_param)
    return base64.b64encode(buffer).decode('utf-8')

def add_camera_noise(img):
    noise = np.random.randint(0, 3, img.shape, dtype='uint8')
    return cv2.add(img, noise)

def run_smart_conveyor():
    print("="*60)
    print("VISIONOS: DUAL-STREAM SMART CONVEYOR (v6.0)")
    print("="*60)
    
    parts = []
    for p in IMAGE_PATHS:
        img = cv2.imread(p)
        if img is not None:
            parts.append(img)
    
    if not parts:
        print("[ERROR] No images found in testcases/")
        return

    h, w = parts[0].shape[:2]
    empty_base = np.zeros((h, w, 3), dtype=np.uint8)
    
    last_state = False 
    part_idx = 0
    frame_count = 0
    
    print(f"[INIT] Pipeline started with {len(parts)} images.")
    
    try:
        while True:
            # SYNC-FIX: 60 frames at 1 FPS = 60 seconds cycle.
            # This ensures the 50s AI process time never creates a backlog overflow.
            cycle_pos = frame_count % 60
            is_part_present = (cycle_pos >= 10 and cycle_pos <= 50)
            
            base_frame = parts[part_idx % len(parts)] if is_part_present else empty_base
            current_frame = add_camera_noise(base_frame)
            
            # Simple gate
            gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            std_dev = np.std(gray)
            is_detected = std_dev > 10.0
            
            if is_detected:
                # Dashboard Stream (JPG 80 - Fast)
                preview_b64 = get_base64_image(current_frame, format='.jpg', quality=80)
                
                # Falling edge/Rising edge logic
                if not last_state:
                    p_path = IMAGE_PATHS[part_idx % len(parts)]
                    profile = "screw" if ("Pic" not in os.path.basename(p_path)) else "bolt"
                    
                    print(f"\n[CONVEYOR] Triggering Part ID: {part_idx} | File: {os.path.basename(p_path)}")
                    
                    inference_b64 = get_base64_image(base_frame, format='.png')
                    
                    try:
                        # Trigger Inspection with Lossless data AND profile context (Atomic)
                        requests.post(TRIGGER_URL, 
                                     json={
                                         "detected": True, 
                                         "image": inference_b64, 
                                         "profile": profile, 
                                         "force_trigger": True
                                     }, 
                                     timeout=20.0)
                    except Exception as e:
                        print(f"Trigger failed: {e}")
                    
                    part_idx += 1
                
                # 3. Update Dashboard Feed with preview data
                try:
                    requests.post(TRIGGER_URL, json={"detected": True, "image": preview_b64}, timeout=0.2)
                except:
                    pass
                last_state = True
            else:
                if last_state:
                    try:
                        requests.post(TRIGGER_URL, json={"detected": False}, timeout=0.2)
                    except:
                        pass
                last_state = False
            
            frame_count += 1
            time.sleep(1.0 / FPS)
            
    except KeyboardInterrupt:
        print("\n[STOP]")

if __name__ == "__main__":
    run_smart_conveyor()
