import torch
import torch.nn as nn
import onnx
from train_unet import ResAttUNet25D


class ResAttUNet25DWithSigmoid(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        return torch.sigmoid(self.base_model(x))


def export():
    weights_path = "models/res_att_unet_25d.pth"
    onnx_path = "models/unet_mri_25d.onnx"

    base_model = ResAttUNet25D(in_channels=12, out_channels=3, base_ch=32)
    base_model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    base_model.eval()

    model = ResAttUNet25DWithSigmoid(base_model)
    model.eval()

    dummy_input = torch.randn(1, 12, 240, 240, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"Sukces! Wyeksportowano multimodalny model 2.5D: {onnx_path}")
    print("Wejście: [Batch, 12, 240, 240] -> Wyjście: [Batch, 3, 240, 240] (ET, TC, WT)")


if __name__ == "__main__":
    export()