"""Build a TensorRT engine for the full-quality decoder (sd-vae-ft-mse).

    python vae_builder.py            # 512
    python vae_builder.py 384 512

It's the same for every model, so this is needed once per render size. Writes
engines/_vae/<size>/decoder.engine. Without it the app still works, it just runs
the full decoder more slowly in PyTorch.
"""

import argparse
import os

import torch
from diffusers import AutoencoderKL

from control_builder import build, free

VAE = "stabilityai/sd-vae-ft-mse"
SCALE = 0.18215  # SD 1.5 latent scale, baked in so callers use UNet latents


class Decoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        return self.vae.decoder(self.vae.post_quant_conv(latent / SCALE))


def build_vae(size):
    out = f"engines/_vae/{size}/decoder.engine"
    if os.path.exists(out):
        print(f"✓ {out} (already built)")
        return
    print(f"Building VAE decoder at {size}x{size}...")
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16).to("cuda").eval()
    x = torch.randn((1, 4, size // 8, size // 8), device="cuda", dtype=torch.float16)
    build(Decoder(vae), (x,), ["latent"], ["image"], out)
    print(f"SUCCESS: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the full-quality decoder engine.")
    parser.add_argument("sizes", nargs="*", type=int, default=[512])
    for size in parser.parse_args().sizes:
        build_vae(size)
