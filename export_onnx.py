import torch
from train_unet import LightUNet

model = LightUNet(base_c=32)
model.load_state_dict(torch.load("models/best_unet.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, 240, 240, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy_input,
    "models/unet_mri.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
)

print("Sukces! Gotowy model zapisany jako: models/unet_mri.onnx")