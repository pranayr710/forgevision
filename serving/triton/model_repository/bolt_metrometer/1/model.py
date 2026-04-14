import triton_python_backend_utils as pb_utils
import numpy as np
import ctypes
import os
import cv2

class MeasurementResultC(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_bool),
        ("diameterMm", ctypes.c_double),
        ("lengthMm", ctypes.c_double),
        ("overlayData", ctypes.POINTER(ctypes.c_ubyte)),
        ("overlayWidth", ctypes.c_int),
        ("overlayHeight", ctypes.c_int),
    ]

class TritonPythonModel:
    def initialize(self, args):
        # Path to the compiled C++ library
        # We expect the library to be in the same folder as model.py
        model_dir = os.path.dirname(__file__)
        lib_path = os.path.join(model_dir, 'libbolt_metrology.so')
        
        if not os.path.exists(lib_path):
            print(f"[ERROR] bolt_metrometer: Library not found at {lib_path}")
            # Fallback to current directory for development
            lib_path = './libbolt_metrology.so'

        self.lib = ctypes.CDLL(lib_path)
        
        # Define functions
        self.lib.create_engine.restype = ctypes.c_void_p
        self.lib.create_engine.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double]
        
        self.lib.destroy_engine.argtypes = [ctypes.c_void_p]
        
        self.lib.inspect_image.restype = MeasurementResultC
        self.lib.inspect_image.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_int, ctypes.c_int]
        
        self.lib.free_overlay.argtypes = [ctypes.POINTER(ctypes.c_ubyte)]
        
        # Initialize engine
        self.engine = self.lib.create_engine(100, 47.0, 15.92)

    def execute(self, requests):
        responses = []
        for request in requests:
            in_0 = pb_utils.get_input_tensor_by_name(request, "IMAGE")
            img = in_0.as_numpy() # [H, W, 3] BGR
            
            h, w, c = img.shape
            img_data = img.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
            
            result = self.lib.inspect_image(self.engine, img_data, w, h, c)
            
            # Prepare outputs
            diameter = np.array([result.diameterMm], dtype=np.float32)
            length = np.array([result.lengthMm], dtype=np.float32)
            
            if result.valid and result.overlayData:
                overlay_shape = (result.overlayHeight, result.overlayWidth, 3)
                overlay_ptr = ctypes.cast(result.overlayData, ctypes.POINTER(ctypes.c_ubyte * (result.overlayHeight * result.overlayWidth * 3)))
                overlay = np.frombuffer(overlay_ptr.contents, dtype=np.uint8).reshape(overlay_shape).copy()
                self.lib.free_overlay(result.overlayData)
            else:
                overlay = np.zeros_like(img)
            
            out_diameter = pb_utils.Tensor("DIAMETER", diameter)
            out_length = pb_utils.Tensor("LENGTH", length)
            out_overlay = pb_utils.Tensor("OVERLAY", overlay)
            
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_diameter, out_length, out_overlay]))
            
        return responses

    def finalize(self):
        if hasattr(self, 'engine') and self.engine:
            self.lib.destroy_engine(self.engine)
