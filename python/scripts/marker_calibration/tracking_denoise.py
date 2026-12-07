"""Navigation's fixed-sigma FFDNet preprocessing for native-resolution ROIs."""

import os

import cv2
import numpy as np

from ..session_storage import PROJECT_ROOT


class TrackingDenoiser:
    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        model = PROJECT_ROOT / "thirdparty/ffdnet/ffdnet_gray_clip_sigma35.onnx"
        self.session = None
        if "CUDAExecutionProvider" in ort.get_available_providers():
            if os.name == "nt" and hasattr(ort, "preload_dlls"):
                ort.preload_dlls(msvc=False)
            options.intra_op_num_threads = 1
            providers.insert(0, ("CUDAExecutionProvider", {
                "device_id": "0", "cudnn_conv_algo_search": "EXHAUSTIVE",
                "cudnn_conv_use_max_workspace": "1", "prefer_nhwc": "1",
            }))
            self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        self.device = ("CUDA" if self.session and "CUDAExecutionProvider" in self.session.get_providers()
                       else "CPU")
        if self.device == "CPU":
            options.intra_op_num_threads = min(8, os.cpu_count() or 1)
            self.session = ort.InferenceSession(str(model), sess_options=options,
                                                providers=["CPUExecutionProvider"])
        if self.session.get_modelmeta().custom_metadata_map.get("noise_sigma_8bit") != "35":
            raise ValueError("Tracking requires the fixed sigma-35 FFDNet model.")
        if self.device == "CUDA":
            self._tile(np.full((192, 192), 128, np.uint8))

    def _tile(self, gray):
        height, width = gray.shape
        tiny = min(height, width) < 64
        padded = cv2.copyMakeBorder(gray, 0, height % 2 if tiny else 640 - height,
                                    0, width % 2 if tiny else 640 - width, cv2.BORDER_REPLICATE)
        source = padded.astype(np.float32)[None, None] * np.float32(1 / 255)
        output = self.session.run(["denoised"], {"image": source})[0]
        if output.shape != source.shape or not np.isfinite(output).all():
            raise ValueError("Invalid FFDNet tracking output.")
        return np.clip(np.rint(output[0, 0, :height, :width] * 255), 0, 255).astype(np.uint8)

    def __call__(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        height, width = gray.shape
        if max(height, width) <= 640:
            return self._tile(gray)
        output = np.empty_like(gray)
        for y in range(0, height, 512):
            bottom = min(height, y + 512)
            top = max(0, y - 64)
            for x in range(0, width, 512):
                right = min(width, x + 512)
                left = max(0, x - 64)
                filtered = self._tile(gray[top:bottom + 64, left:right + 64])
                output[y:bottom, x:right] = filtered[y - top:bottom - top, x - left:right - left]
        return output
