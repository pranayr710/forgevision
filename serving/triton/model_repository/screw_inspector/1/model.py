import triton_python_backend_utils as pb_utils
import numpy as np
import os
import sys

# Add current directory to path so we can import screw_inference
sys.path.append(os.path.dirname(__file__))
from screw_inference import ScrewDetector

class TritonPythonModel:
    def initialize(self, args):
        self.device = "cuda" if args["model_instance_kind"] == "GPU" else "cpu"
        model_path = os.path.join(os.path.dirname(__file__), "memory_bank_perfect.pt")
        self.detector = ScrewDetector(model_path=model_path, device=self.device)

    def execute(self, requests):
        responses = []
        for request in requests:
            in_0 = pb_utils.get_input_tensor_by_name(request, "IMAGE")
            img = in_0.as_numpy() # [H, W, 3] BGR
            
            result = self.detector.infer(img)
            
            out_score = pb_utils.Tensor("SCORE", np.array([result["anomaly_score"]], dtype=np.float32))
            out_is_defective = pb_utils.Tensor("IS_DEFECTIVE", np.array([result["is_defective"]], dtype=np.bool_))
            out_overlay = pb_utils.Tensor("OVERLAY", result["overlay"].astype(np.uint8))
            
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_score, out_is_defective, out_overlay]))
            
        return responses
