"""Test optional device selection on CPU-only CI."""
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch
from codes.npu import IntelNPU


class DeviceTest(unittest.TestCase):
    def test_package_missing(self):
        with patch.dict(sys.modules, {"openvino": None}):
            with self.assertRaisesRegex(RuntimeError, "Install openvino"):
                IntelNPU(torch.nn.Identity(), 64)

    def test_no_silent_fallback(self):
        ov = MagicMock()
        ov.Core.return_value.available_devices = ["CPU"]
        with patch.dict(sys.modules, {"openvino": ov}):
            with self.assertRaisesRegex(RuntimeError, "No OpenVINO NPU"):
                IntelNPU(torch.nn.Identity(), 64)
        ov.Core.return_value.compile_model.assert_not_called()
