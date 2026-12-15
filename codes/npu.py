"""Optional fixed-size OpenVINO inference adapter. Training stays in PyTorch."""
import torch


class IntelNPU(torch.nn.Module):
    def __init__(self, model, size):
        super().__init__()
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeError("Install openvino or use --device cpu") from exc
        core = ov.Core()
        if not any(d.split(".")[0] == "NPU" for d in core.available_devices):
            raise RuntimeError("No OpenVINO NPU detected. Use --device cpu.")
        self.shape = (1, 3, size, size)
        with torch.no_grad():
            graph = ov.convert_model(model.eval(), example_input=torch.zeros(self.shape),
                                     input=list(self.shape))
            graph.reshape({0: list(self.shape)})
        self.compiled = core.compile_model(graph, "NPU")
        self.devices = list(self.compiled.get_property("EXECUTION_DEVICES"))
        if not self.devices or any(d.split(".")[0] != "NPU" for d in self.devices):
            raise RuntimeError(f"Unexpected execution devices: {self.devices}")
        self.eval()

    def forward(self, x):
        if self.training or tuple(x.shape) != self.shape:
            raise ValueError(f"Expected inference with shape {self.shape}")
        logits = self.compiled([x.detach().cpu().contiguous().numpy()])[0]
        result = torch.from_numpy(logits.copy()).float()
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite segmentation logits on NPU")
        return result
