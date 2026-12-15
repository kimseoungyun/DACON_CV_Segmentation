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

    def test_wrong_execution_device(self):
        ov = MagicMock()
        core = ov.Core.return_value
        core.available_devices = ["NPU.0"]
        core.compile_model.return_value.get_property.return_value = ["CPU"]
        with patch.dict(sys.modules, {"openvino": ov}):
            with self.assertRaisesRegex(RuntimeError, "execution devices"):
                IntelNPU(torch.nn.Identity(), 64)

    def test_invalid_logits_and_shapes(self):
        ov = MagicMock()
        core = ov.Core.return_value
        core.available_devices = ["NPU"]
        compiled = core.compile_model.return_value
        compiled.get_property.return_value = ["NPU.0"]
        with patch.dict(sys.modules, {"openvino": ov}):
            net = IntelNPU(torch.nn.Identity(), 64)
        x = torch.zeros(net.shape)
        with self.assertRaises(ValueError):
            net(x[:, :, :-1])
        compiled.return_value = [torch.full((1, 1, 64, 64), float("nan")).numpy()]
        with self.assertRaises(FloatingPointError):
            net(x)
        net.train()
        with self.assertRaises(ValueError):
            net(x)
