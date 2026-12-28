import argparse
import json
import os
import shutil
import sys
import types
import torch
import streamdiffusion.acceleration.tensorrt as trt_acc
from diffusers import StableDiffusionPipeline
from streamdiffusion import StreamDiffusion

# Overridden by --size. main.py only lists engines matching its render size.

# python builder.py <model_name> [--lora name[:scale]]...
#   models/<model_name>.{safetensors,ckpt} → engines/<engine_name>/unet.engine
#   engine_name = <model_name> when no LoRAs, else <model_name>+lora1+lora2
# Each engine dir gets a manifest.json so the runtime knows which checkpoint
# + LoRAs to fuse into the text encoder (must match the UNet engine).
parser = argparse.ArgumentParser(
    description="Build a TensorRT UNet engine for an SD 1.5 checkpoint, "
    "optionally fusing one or more style LoRAs in addition to LCM.",
)
parser.add_argument(
    "model", nargs="?", default="realisticVisionV60B1_v51HyperVAE",
    help="Base model name in models/. Default: realisticVisionV60B1_v51HyperVAE",
)
parser.add_argument(
    "--lora", action="append", default=[], metavar="NAME[:SCALE]",
    help="LoRA from loras/<name>.safetensors to bake in (default scale 0.8). "
    "Repeatable: --lora anime --lora horror:0.6",
)
parser.add_argument(
    "--style", default="", metavar="HINT",
    help="Free-text aesthetic hint stored in manifest.json. The dreamer "
    "injects it into its system prompt so dream prompts pivot to suit this "
    "engine. Example: --style \"painterly surreal, soft brushwork\".",
)
parser.add_argument(
    "--name", default=None, metavar="ENGINE_NAME",
    help="Override the output engine directory name. Default: "
    "<base>+<lora1>+<lora2>... Use this when a recipe wants a custom name.",
)
parser.add_argument("--size", type=int, default=384, choices=(384, 512),
                    help="Square resolution to compile for. Default 384.")
args = parser.parse_args()
WIDTH = HEIGHT = args.size

MODEL_NAME = args.model

# Parse "name" or "name:scale" specs into (name, scale) pairs.
LORAS: list[tuple[str, float]] = []
for spec in args.lora:
    if ":" in spec:
        name, scale_str = spec.rsplit(":", 1)
        try:
            scale = float(scale_str)
        except ValueError:
            print(f"ERROR: bad LoRA scale in '{spec}' (expected a number)")
            sys.exit(1)
    else:
        name, scale = spec, 0.8
    lora_path = f"loras/{name}.safetensors"
    if not os.path.exists(lora_path):
        print(f"ERROR: {lora_path} not found.")
        sys.exit(1)
    LORAS.append((name, scale))

# Accept either .safetensors (preferred) or .ckpt (older format some SD 1.5
# mixes only publish as). diffusers' from_single_file auto-detects.
CHECKPOINT = None
for ext in (".safetensors", ".ckpt"):
    candidate = f"models/{MODEL_NAME}{ext}"
    if os.path.exists(candidate):
        CHECKPOINT = candidate
        break
if CHECKPOINT is None:
    print(f"ERROR: models/{MODEL_NAME}.safetensors or .ckpt not found.")
    sys.exit(1)

# Engine name encodes the LoRA stack so multiple variants of the same base
# coexist in engines/ and the model bank dropdown lists them all. --name
# overrides this when a recipe wants a shorter or grouped label.
if args.name:
    ENGINE_NAME = args.name
else:
    ENGINE_NAME = MODEL_NAME if not LORAS else MODEL_NAME + "+" + "+".join(n for n, _ in LORAS)
if args.size != 384 and not ENGINE_NAME.endswith(f"-{args.size}"):
    ENGINE_NAME += f"-{args.size}"
ENGINE_DIR = f"engines/{ENGINE_NAME}"

# Wipe any stale artifacts for this specific model. ONNX export is cached
# by file existence, so leftover files from a different resolution would
# silently get reused.
os.makedirs(ENGINE_DIR, exist_ok=True)
for stale in (
    f"{ENGINE_DIR}/unet.engine",
    f"{ENGINE_DIR}/onnx",
):
    if os.path.isdir(stale):
        shutil.rmtree(stale)
    elif os.path.isfile(stale):
        os.remove(stale)

print(f"Loading {CHECKPOINT} at {WIDTH}x{HEIGHT}...")
pipe = StableDiffusionPipeline.from_single_file(
    CHECKPOINT,
    torch_dtype=torch.float16,
    safety_checker=None,
    load_safety_checker=False,  # otherwise the 1.2 GB checker downloads anyway
    use_safetensors=CHECKPOINT.endswith(".safetensors"),
).to(device="cuda", dtype=torch.float16)

print("Loading LCM LoRA...")
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
pipe.fuse_lora()
pipe.unload_lora_weights()  # clear adapter; fused delta stays in weights

for lora_name, lora_scale in LORAS:
    lora_path = f"loras/{lora_name}.safetensors"
    print(f"Loading style LoRA {lora_path} at scale {lora_scale}...")
    pipe.load_lora_weights(lora_path)
    pipe.fuse_lora(lora_scale=lora_scale)
    pipe.unload_lora_weights()

stream = StreamDiffusion(
    pipe,
    t_index_list=[32, 45],
    torch_dtype=torch.float16,
    cfg_type="none",
    width=WIDTH,
    height=HEIGHT,
)

# Skip VAE engine compilation — pipeline.py uses the diffusers AutoencoderKL
# directly (sd-vae-ft-mse), not a TRT VAE. Under torch>=2.5, streamdiffusion's
# VAE ONNX export also crashes with a dynamic_shapes mismatch, so even if we
# wanted the VAE engine it wouldn't build. Replacing compile_vae_* with no-ops
# lets accelerate_with_tensorrt finish after the UNet engine is on disk.
for _name in ("compile_vae_decoder", "compile_vae_encoder"):
    if hasattr(trt_acc, _name):
        setattr(trt_acc, _name, lambda *a, **kw: None)
# accelerate_with_tensorrt still tries to load the VAE engines afterwards, which
# fails with FileNotFoundError since they were never built. Hand it a dummy.
trt_acc.AutoencoderKLEngine = lambda *a, **kw: types.SimpleNamespace()

print(f"Building TensorRT UNet for {ENGINE_NAME} at {WIDTH}x{HEIGHT}...")
print("This will take 10-20 minutes. Wait for the SUCCESS message.")

# Nesting under "engine_build_options" inside engine_build_options is required —
# accelerate_with_tensorrt spreads the outer dict as kwargs to compile_unet,
# which only forwards a nested engine_build_options to builder.build.
trt_acc.accelerate_with_tensorrt(
    stream,
    ENGINE_DIR,
    max_batch_size=1,
    engine_build_options={
        "engine_build_options": {
            "opt_image_height": HEIGHT,
            "opt_image_width": WIDTH,
            "onnx_opset": 19,  # torch 2.12 exports Resize at opset >17
        },
    },
)

# Manifest pins the exact checkpoint + LoRA recipe baked into this engine,
# so the runtime can fuse a matching text encoder. Without this, the engine
# name alone is ambiguous (the same name string could mean different recipes).
manifest = {
    "base": MODEL_NAME,
    "size": args.size,
    "loras": [{"name": n, "scale": s} for n, s in LORAS],
    "style": args.style.strip(),
}
with open(f"{ENGINE_DIR}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print(f"\n--- SUCCESS: {ENGINE_DIR}/unet.engine built for {ENGINE_NAME} at {WIDTH}x{HEIGHT} ---")
print(f"Now run main.py and pick '{ENGINE_NAME}' from the SD Model dropdown.")
