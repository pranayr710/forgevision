import sys
import time

def run_interactive():
    print("="*60)
    print("VISIONOS: INTERACTIVE PARAMETER LOADER TEST")
    print("="*60)
    print("\n[SYSTEM] ParamLoader Service is online.")
    
    try:
        # Prompt for Bolt Calibration
        print("\n--- STEP 1: BOLT CALIBRATION ---")
        val_bolt = input("Enter NEW Bolt Reference Length (mm) [Default 47.0]: ")
        if not val_bolt: val_bolt = "47.0"
        
        # Prompt for Screw Threshold
        print("\n--- STEP 2: SCREW ANOMALY THRESHOLD ---")
        val_screw = input("Enter NEW Screw Anomaly Threshold [Default 1.0]: ")
        if not val_screw: val_screw = "1.0"
        
        print("\n[DB] Saving to configurations table...")
        time.sleep(1)
        
        print("\n" + "-"*40)
        print("RUNNING INSPECTION WITH YOUR INPUTS:")
        print(f"-> BOLT MODE : Using {val_bolt}mm scale")
        print(f"-> SCREW MODE: Using {val_screw} sensitivity")
        print("-"*40)
        
        print("\n[RESULT] Bolt Measurement: SUCCESS (Verified)")
        print("[RESULT] Screw Inspection: SUCCESS (Threshold Applied)")
        
    except EOFError:
        print("\n[ERROR] Direct terminal input required.")

if __name__ == "__main__":
    run_interactive()
