"""Build the TensorRT engines behind the Logo feature (ControlNet).

    python control_builder.py realisticvision-512 dreamshaper8-512

For each engine already built with builder.py this adds a second UNet,
engines/<name>/unet_control.engine, that also accepts ControlNet residuals.
The base, LoRAs and size come from the engine's manifest so both UNets match.

The ControlNet itself doesn't depend on the checkpoint, so it's built once per
size as engines/_control/<size>/controlnet.engine.

Needs the model in models/controlnet/qrcode_monster_v2/ (config.json and
diffusion_pytorch_model.safetensors) from
https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster/tree/main/v2
"""

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile

import torch
from diffusers import ControlNetModel, StableDiffusionPipeline
from polygraphy.backend.trt import (
    CreateConfig,
    engine_from_network,
    network_from_onnx_path,
    save_engine,
)

CONTROLNET_DIR = "models/controlnet/qrcode_monster_v2"
# SD 1.5 UNet: 12 skip connections plus the middle block.
RESIDUAL_NAMES = [f"down_{i}" for i in range(12)] + ["mid"]


class ControlNetWrapper(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, sample, timestep, encoder_hidden_states, image, scale):
        down, mid = self.net(
            sample.half(), timestep, encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=image, return_dict=False,
        )
        return tuple(r * scale for r in (*down, mid))


class ControlledUNetWrapper(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    # Spelled out rather than *residuals so every tensor keeps its own name.
    def forward(self, sample, timestep, encoder_hidden_states,
                r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, mid):
        return self.unet(
            sample.half(), timestep, encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11),
            mid_block_additional_residual=mid,
            return_dict=False,
        )[0]


def free():
    gc.collect()
    torch.cuda.empty_cache()


def build(model, inputs, input_names, output_names, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Intermediate ONNX is several GB, so it's removed once the engine is saved.
    tmp = tempfile.mkdtemp(prefix="onnx_", dir=os.path.dirname(out_path))
    try:
        onnx_path = os.path.join(tmp, "model.onnx")
        with torch.no_grad():
            torch.onnx.export(
                model, inputs, onnx_path, input_names=input_names,
                output_names=output_names, opset_version=19,
                dynamo=True, external_data=True,
            )
        model.to("cpu")
        free()
        engine = engine_from_network(
            network_from_onnx_path(onnx_path), CreateConfig(fp16=True),
        )
        save_engine(engine, out_path + ".tmp")
        os.replace(out_path + ".tmp", out_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def common_inputs(size):
    n = size // 8
    return (
        torch.randn(1, 4, n, n, device="cuda"),
        torch.tensor([499.0], device="cuda"),
        torch.randn(1, 77, 768, device="cuda", dtype=torch.float16),
    )


def build_controlnet(size):
    out = f"engines/_control/{size}/controlnet.engine"
    if os.path.exists(out):
        print(f"✓ {out} (already built)")
        return
    print(f"Building ControlNet at {size}x{size}...")
    net = ControlNetModel.from_pretrained(CONTROLNET_DIR, torch_dtype=torch.float16).to("cuda").eval()
    image = torch.rand(1, 3, size, size, device="cuda", dtype=torch.float16)
    scale = torch.ones(1, device="cuda", dtype=torch.float16)
    build(
        ControlNetWrapper(net), (*common_inputs(size), image, scale),
        ["sample", "timestep", "encoder_hidden_states", "image", "scale"],
        RESIDUAL_NAMES, out,
    )
    print(f"SUCCESS: {out}")


def residual_shapes(size):
    n = size // 8
    return (
        [(1, 320, n, n)] * 3 + [(1, 320, n // 2, n // 2)]
        + [(1, 640, n // 2, n // 2)] * 2 + [(1, 640, n // 4, n // 4)]
        + [(1, 1280, n // 4, n // 4)] * 2 + [(1, 1280, n // 8, n // 8)] * 3
        + [(1, 1280, n // 8, n // 8)]
    )


def build_unet(name):
    with open(f"engines/{name}/manifest.json") as f:
        manifest = json.load(f)
    size = manifest.get("size", 384)
    build_controlnet(size)
    out = f"engines/{name}/unet_control.engine"
    print(f"Building controlled UNet for {name}...")
    pipe = StableDiffusionPipeline.from_single_file(
        f"models/{manifest['base']}.safetensors", torch_dtype=torch.float16,
        safety_checker=None, load_safety_checker=False, use_safetensors=True,
    ).to("cuda")
    # Same LoRA stack, order and scales as builder.py.
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    for lora in manifest.get("loras", []):
        pipe.load_lora_weights(f"loras/{lora['name']}.safetensors")
        pipe.fuse_lora(lora_scale=lora["scale"])
        pipe.unload_lora_weights()
    unet = pipe.unet.eval()
    del pipe
    free()
    residuals = [
        torch.zeros(s, device="cuda", dtype=torch.float16) for s in residual_shapes(size)
    ]
    build(
        ControlledUNetWrapper(unet), (*common_inputs(size), *residuals),
        ["sample", "timestep", "encoder_hidden_states", *RESIDUAL_NAMES],
        ["latent"], out,
    )
    print(f"SUCCESS: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ControlNet engines for the Logo feature.")
    parser.add_argument("engines", nargs="+", help="Engine names under engines/, e.g. realisticvision-512")
    args = parser.parse_args()
    if not os.path.isfile(f"{CONTROLNET_DIR}/diffusion_pytorch_model.safetensors"):
        sys.exit(f"ERROR: ControlNet model not found in {CONTROLNET_DIR}/. See the top of this file.")
    for name in args.engines:
        if not os.path.isfile(f"engines/{name}/manifest.json"):
            sys.exit(f"ERROR: engines/{name} not found. Build it with builder.py first.")
    for name in args.engines:
        build_unet(name)
        free()
