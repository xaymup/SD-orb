import gc
import os
import threading

import torch
import tensorrt as trt
from diffusers import (
    AutoencoderKL,
    AutoencoderTiny,
    LCMScheduler,
    StableDiffusionPipeline,
)


# Otherwise diffusers downloads this file every time it opens a checkpoint.
SD15_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "configs", "v1-inference.yaml",
)


def _local_first(load, *args, **kwargs):
    """Use the files on disk, going online only if some are missing, so that
    starting up or switching models can't hang on a bad connection."""
    try:
        return load(*args, local_files_only=True, **kwargs)
    except Exception as e:
        print(f"Not all files are on disk, trying online ({type(e).__name__})")
        return load(*args, local_files_only=False, **kwargs)


class StableTRT10Engine:
    def __init__(self, path, latent_h=64, latent_w=64, embed_dim=768):
        self.embed_dim = embed_dim
        self.latent_h = latent_h
        self.latent_w = latent_w
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self.s_buf   = torch.empty((1, 4, latent_h, latent_w), dtype=torch.float32, device="cuda")
        self.t_buf   = torch.empty((1,),                       dtype=torch.float32, device="cuda")
        self.e_buf   = torch.empty((1, 77, embed_dim),         dtype=torch.float16, device="cuda")
        self.out_buf = torch.empty((1, 4, latent_h, latent_w), dtype=torch.float16, device="cuda")
        self.engine = None
        self.context = None
        self._current_path: str | None = None
        self.load(path)

    def _deserialize(self, path: str):
        with open(path, "rb") as f:
            engine = self._runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            free_gb = torch.cuda.mem_get_info()[0] / 1024 ** 3
            raise RuntimeError(
                f"TRT failed to deserialize {path} (free VRAM {free_gb:.1f} GB). "
                f"Probable cause: out of GPU memory."
            )
        ctx = engine.create_execution_context()
        if ctx is None:
            raise RuntimeError(f"TRT create_execution_context returned None for {path}")
        return engine, ctx

    def load(self, path):
        """Replace the active engine atomically. Releases the old engine first
        (necessary on tight VRAM), then loads the new one. If loading fails,
        attempts to restore the previously-active engine so the runtime keeps
        going instead of crashing on a NoneType context next frame."""
        previous_path = self._current_path

        self.context = None
        self.engine = None
        gc.collect()
        torch.cuda.empty_cache()

        try:
            self.engine, self.context = self._deserialize(path)
            self._current_path = path
        except Exception as load_err:
            self.engine = None
            self.context = None
            if previous_path and previous_path != path:
                try:
                    self.engine, self.context = self._deserialize(previous_path)
                    self._current_path = previous_path
                except Exception:
                    self.engine = None
                    self.context = None
                    self._current_path = None
            else:
                self._current_path = None
            raise load_err

    def __call__(self, latent_model_input, timestep, encoder_hidden_states):
        self.context.set_input_shape("sample",                 (1, 4, self.latent_h, self.latent_w))
        self.context.set_input_shape("timestep",               (1,))
        self.context.set_input_shape("encoder_hidden_states",  (1, 77, self.embed_dim))
        self.s_buf.copy_(latent_model_input.float())
        self.t_buf.copy_(timestep.float())
        self.e_buf.copy_(encoder_hidden_states.half())
        self.context.set_tensor_address("sample",                self.s_buf.data_ptr())
        self.context.set_tensor_address("timestep",              self.t_buf.data_ptr())
        self.context.set_tensor_address("encoder_hidden_states", self.e_buf.data_ptr())
        self.context.set_tensor_address("latent",                self.out_buf.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.out_buf


RESIDUAL_NAMES = [f"down_{i}" for i in range(12)] + ["mid"]


CONTROL_MIN_TIMESTEP = 600  # of 999/759/499/259


class StaticEngine:
    """A TensorRT engine with one fixed-size half-precision input and output."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self._engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        self._ctx = self._engine.create_execution_context() if self._engine else None
        if self._ctx is None:
            raise RuntimeError(f"couldn't load {path} (out of GPU memory?)")
        # Kept on self: the engine only holds raw addresses.
        self._buffers = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            t = torch.zeros(
                tuple(self._engine.get_tensor_shape(name)), dtype=torch.float16, device="cuda",
            )
            self._ctx.set_tensor_address(name, t.data_ptr())
            self._buffers[self._engine.get_tensor_mode(name)] = t

    def __call__(self, x):
        self._buffers[trt.TensorIOMode.INPUT].copy_(x)
        if not self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("VAE inference failed")
        return self._buffers[trt.TensorIOMode.OUTPUT]


CONTROLNET_FILES = {"shape": "controlnet.engine", "depth": "depth.engine", "pose": "pose.engine"}


def _finish(parts):
    """Run a generator to its end and return its result."""
    while True:
        try:
            next(parts)
        except StopIteration as done:
            return done.value


class ControlEngines:
    """One or more ControlNets plus a UNet that accepts their summed output
    (see control_builder.py)."""

    def __init__(self, latent_h, latent_w):
        self._runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.latent_h, self.latent_w = latent_h, latent_w
        self.unet_path = None
        self.unet = self.unet_ctx = None
        self.nets = {}  # kind: (engine, context, image, scale, residuals)
        f16, f32 = torch.float16, torch.float32
        self.shared = {
            "sample": self._buf((1, 4, latent_h, latent_w), f32),
            "timestep": self._buf((1,), f32),
            "encoder_hidden_states": self._buf((1, 77, 768), f16),
        }
        self.latent = self._buf((1, 4, latent_h, latent_w), f16)
        # The engines only hold raw addresses, so every bound tensor has to be
        # kept on self. Otherwise torch hands its memory to something else.
        self.residuals = None

    @staticmethod
    def _buf(shape, dtype):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    def _load(self, path):
        with open(path, "rb") as f:
            engine = self._runtime.deserialize_cuda_engine(f.read())
        ctx = engine.create_execution_context() if engine is not None else None
        if ctx is None:
            raise RuntimeError(f"couldn't load {path} (out of GPU memory?)")
        return engine, ctx

    @staticmethod
    def _bind(ctx, tensors):
        # Shapes are static, so addresses only need setting once.
        for name, t in tensors.items():
            if not ctx.set_tensor_address(name, t.data_ptr()):
                raise RuntimeError(f"engine has no tensor named {name}")

    def drop_nets(self, keep=()):
        for kind in [k for k in self.nets if k not in keep]:
            del self.nets[kind]

    def drop_unet(self):
        self.unet_ctx = self.unet = self.unet_path = None

    def load_unet(self, path):
        self.unet, self.unet_ctx = self._load(path)
        self.unet_path = path
        if self.residuals is None:
            self.residuals = {
                n: self._buf(tuple(self.unet.get_tensor_shape(n)), torch.float16)
                for n in RESIDUAL_NAMES
            }
        self._bind(self.unet_ctx, {**self.shared, **self.residuals, "latent": self.latent})

    def load_net(self, kind, path):
        engine, ctx = self._load(path)
        image = self._buf((1, 3, self.latent_h * 8, self.latent_w * 8), torch.float16)
        scale = self._buf((1,), torch.float16)
        residuals = {
            n: self._buf(tuple(engine.get_tensor_shape(n)), torch.float16) for n in RESIDUAL_NAMES
        }
        self._bind(ctx, {**self.shared, "image": image, "scale": scale, **residuals})
        self.nets[kind] = (engine, ctx, image, scale, residuals)

    def run(self, sample, timestep, embeds, controls):
        """controls: list of (kind, image, scale), all of them loaded.
        A generator like AIPipeline.step_parts; returns the UNet's output."""
        self.shared["sample"].copy_(sample)
        self.shared["timestep"].copy_(timestep)
        self.shared["encoder_hidden_states"].copy_(embeds)
        stream = torch.cuda.current_stream().cuda_stream
        for i, (kind, image, scale) in enumerate(controls):
            _, ctx, image_buf, scale_buf, residuals = self.nets[kind]
            image_buf.copy_(image)
            scale_buf.fill_(scale)
            if not ctx.execute_async_v3(stream):
                raise RuntimeError(f"{kind} ControlNet inference failed")
            for name, total in self.residuals.items():
                if i == 0:
                    total.copy_(residuals[name])
                else:
                    total.add_(residuals[name])
            yield
        if not self.unet_ctx.execute_async_v3(stream):
            raise RuntimeError("controlled UNet inference failed")
        return self.latent


class AIPipeline:
    def __init__(
        self,
        model_path,
        engine_path,
        width=512,
        height=512,
        latent_scale=0.18215,
        loras: list[tuple[str, float]] | None = None,
    ):
        self.latent_scale = latent_scale
        self.latent_h = height // 8
        self.latent_w = width // 8

        print("Loading Stable Diffusion Pipeline...")
        self.pipe = _local_first(
            StableDiffusionPipeline.from_single_file, model_path,
            original_config_file=SD15_CONFIG,
            torch_dtype=torch.float16,
            safety_checker=None,
            load_safety_checker=False,  # else the 1.2 GB checker is fetched
            use_safetensors=True,
        ).to("cuda")

        # Critical: fuse LCM LoRA (and any style LoRAs baked into the engine)
        # into the text encoder. At build time, every engine was compiled
        # against a text encoder with this exact LoRA stack fused. If we feed
        # them embeddings from an unfused (or differently-fused) text encoder,
        # the model's internal attention sees out-of-distribution conditioning
        # and the output devolves into noise. The UNet fuse is wasted (we
        # replace it with the TRT engine) but harmless.
        print("Fusing LCM + style LoRAs into text encoder...")
        self._fuse_loras_into_pipe(self.pipe, loras or [])
        self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.scheduler.set_timesteps(4, device="cuda")
        self._timesteps = self._timestep_constants(self.pipe.scheduler)

        # Canonical SD 1.5 VAE for ALL models. The HyperVAE shipped with
        # RealisticVision uses a slightly different latent distribution than
        # vanilla SD 1.5; using it as the encoder for a DreamShaper or
        # MeinaMix UNet produces out-of-distribution latents and the UNet
        # outputs noise. sd-vae-ft-mse is the latent distribution every SD 1.5
        # finetune was trained against, so it works for every engine in the
        # model bank.
        print("Loading canonical SD 1.5 VAE (sd-vae-ft-mse)...")
        self.vae = _local_first(
            AutoencoderKL.from_pretrained, "stabilityai/sd-vae-ft-mse",
            torch_dtype=torch.float16,
        ).to("cuda")

        # The same decoder as a TensorRT engine (vae_builder.py), 2.5x faster.
        self.vae_decoder = None
        decoder_path = f"engines/_vae/{height}/decoder.engine"
        if width == height and os.path.isfile(decoder_path):
            try:
                self.vae_decoder = StaticEngine(decoder_path)
            except Exception as e:
                print(f"VAE engine unavailable, using PyTorch: {e}")

        # Tiny distilled VAE (TAESD): ~4 ms round trip vs ~38 ms for the full one
        # at 384x384, for some loss of fidelity. Both stay loaded so the UI can
        # flip fast_vae between frames.
        self.fast_vae = False
        self.tiny_vae = None
        try:
            self.tiny_vae = _local_first(
                AutoencoderTiny.from_pretrained, "madebyollin/taesd", torch_dtype=torch.float16,
            ).to("cuda")
        except Exception as e:
            print(f"Fast VAE unavailable, using full VAE only: {e}")

        print("Loading TensorRT Engine...")
        self.unet_engine = StableTRT10Engine(
            engine_path, latent_h=self.latent_h, latent_w=self.latent_w, embed_dim=768,
        )

        self.shared_noise = torch.randn(
            (1, 4, self.latent_h, self.latent_w), device="cuda", dtype=torch.float16,
        )
        self.prev_output = None

        # Per-engine text encoder cache. Each engine was compiled against its
        # own model's text encoder with a specific LoRA stack fused (LCM +
        # optional style LoRAs). Two engines that share a base checkpoint but
        # have different LoRAs still need DIFFERENT text encoders, so the key
        # includes the LoRA tuple — not just the checkpoint path.
        self._te_cache: dict[tuple, object] = {}
        # Half-finished scene refresh: (embeds it was started for, latents,
        # next timestep index). See refresh_step().
        self._refresh: tuple | None = None
        # ControlNet guidance, loaded on demand by load_control(). controls is
        # a list of (kind, image, scale) to apply; empty means none.
        self._control: ControlEngines | None = None
        self.controls: list = []
        # Held during swap_engine; step() try-acquires and bypasses if held.
        # Prevents step() from running with a half-swapped engine state.
        self._swap_lock = threading.Lock()

    @staticmethod
    def _fuse_loras_into_pipe(pipe, loras: list[tuple[str, float]]) -> None:
        """Fuse LCM LoRA followed by style LoRAs into pipe in place. Each fuse
        bakes the delta into the weights and is then unloaded so the next LoRA
        loads cleanly. Order and scales must match what builder.py used or the
        text encoder won't match the compiled engine."""
        _local_first(
            pipe.load_lora_weights, "latent-consistency/lcm-lora-sdv1-5",
            weight_name="pytorch_lora_weights.safetensors",
        )
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        for lora_path, scale in loras:
            pipe.load_lora_weights(lora_path)
            pipe.fuse_lora(lora_scale=scale)
            pipe.unload_lora_weights()

    def swap_engine(
        self,
        engine_path: str,
        checkpoint_path: str | None = None,
        loras: list[tuple[str, float]] | None = None,
    ) -> None:
        """Hot-swap the UNet engine. If checkpoint_path is provided, also swap
        the text encoder to one built from that checkpoint with the given
        LoRA stack fused, matching what the engine was compiled against.
        Order: load text encoder first (additive, safe to fail), then swap
        engine (releases old, may fail), then install text encoder. The whole
        operation is locked so step() can't run mid-swap."""
        loras = loras or []
        with self._swap_lock:
            # 1. Load new text encoder up-front. If this OOMs or otherwise
            # fails, we haven't touched the engine yet.
            new_te = None
            if checkpoint_path is not None:
                cache_key = (checkpoint_path, tuple(loras))
                if cache_key not in self._te_cache:
                    label = checkpoint_path + (
                        " + " + ", ".join(f"{p}@{s}" for p, s in loras) if loras else ""
                    )
                    print(f"Loading text encoder for {label}…")
                    tmp_pipe = _local_first(
                        StableDiffusionPipeline.from_single_file, checkpoint_path,
                        original_config_file=SD15_CONFIG,
                        torch_dtype=torch.float16,
                        safety_checker=None,
                        load_safety_checker=False,
                        use_safetensors=checkpoint_path.endswith(".safetensors"),
                    ).to("cuda")
                    self._fuse_loras_into_pipe(tmp_pipe, loras)
                    self._te_cache[cache_key] = tmp_pipe.text_encoder
                    del tmp_pipe
                    gc.collect()
                    torch.cuda.empty_cache()
                new_te = self._te_cache[cache_key]

            # 2. Swap engine (atomic with restore-on-failure inside load()).
            self.unet_engine.load(engine_path)

            # 3. Install matching text encoder.
            if new_te is not None:
                self.pipe.text_encoder = new_te

            self.prev_output = None
            self._refresh = None

    # TAESD works directly in the UNet's scaled latent space, so unlike the full
    # VAE it takes no latent_scale factor.
    def _encode(self, x, fast):
        if fast:
            return self.tiny_vae.encode(x).latents
        return self.vae.encode(x).latent_dist.mode() * self.latent_scale

    def _decode(self, latents, fast):
        if fast:
            return self.tiny_vae.decode(latents).sample
        if self.vae_decoder is not None:
            return self.vae_decoder(latents)
        return self.vae.decode(latents / self.latent_scale).sample

    def get_embeds(self, prompt):
        tokens = self.pipe.tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True,
        ).to("cuda")
        return self.pipe.text_encoder(tokens.input_ids)[0].half()

    def load_control(self, engine_dir: str, kinds=("shape",)) -> None:
        """Load exactly these ControlNets and the matching controlled UNet.
        Whatever is already loaded is kept. Raises FileNotFoundError, with
        nothing changed, if something hasn't been built."""
        size = self.latent_h * 8
        paths = {k: f"engines/_control/{size}/{CONTROLNET_FILES[k]}" for k in kinds}
        unet = os.path.join(engine_dir, "unet_control.engine")
        for path in (unet, *paths.values()):
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
        with self._swap_lock:
            if self._control is None:
                self._control = ControlEngines(self.latent_h, self.latent_w)
            control = self._control
            # Release first, VRAM is tight.
            control.drop_nets(keep=paths)
            if control.unet_path != unet:
                control.drop_unet()
            gc.collect()
            torch.cuda.empty_cache()
            if control.unet_path is None:
                control.load_unet(unet)
            for kind, path in paths.items():
                if kind not in control.nets:
                    control.load_net(kind, path)

    def unload_control(self) -> None:
        with self._swap_lock:
            self._control = None
            gc.collect()
            torch.cuda.empty_cache()

    @property
    def control_ready(self) -> bool:
        return self._control is not None and self._control.unet_ctx is not None

    def _active_controls(self):
        """The requested controls that are loaded and turned up."""
        if not self.control_ready:
            return []
        return [c for c in self.controls if c[2] > 0 and c[0] in self._control.nets]

    @staticmethod
    def _timestep_constants(scheduler):
        """The scheduler's maths as plain numbers, one entry per timestep:
        (tensor for the engine, timestep, sqrt(alpha), sqrt(1 - alpha), c_skip,
        c_out). The scheduler itself reads values back from the GPU, and each
        read makes the app wait until the GPU has finished everything queued."""
        out = []
        for t in scheduler.timesteps.tolist():
            alpha = float(scheduler.alphas_cumprod[t])
            c_skip, c_out = scheduler.get_scalings_for_boundary_condition_discrete(t)
            out.append((
                torch.tensor([float(t)], device="cuda"), t,
                alpha ** 0.5, (1.0 - alpha) ** 0.5, float(c_skip), float(c_out),
            ))
        return out

    def _add_noise(self, latents, noise, i):
        _, _, signal, sigma, _, _ = self._timesteps[i]
        return latents * signal + noise * sigma

    def _denoise(self, noised_latents, i, embeds):
        """One UNet pass: latents noised to timestep i → predicted clean latents.
        A generator like step_parts."""
        timestep, t, signal, sigma, c_skip, c_out = self._timesteps[i]
        # The shape only steers the noisy early passes, which decide the layout.
        # Later passes use the plain model: controlled all the way through, it
        # flattens subjects into white cut-outs.
        controls = self._active_controls() if t >= CONTROL_MIN_TIMESTEP else []
        if controls:
            noise = yield from self._control.run(noised_latents, timestep, embeds, controls)
        else:
            noise = self.unet_engine(noised_latents, timestep, embeds)
        clean = (noised_latents - sigma * noise) / signal
        clean = c_out * clean + c_skip * noised_latents
        yield
        return clean

    @staticmethod
    def _apply_negative(embeds, neg_embeds, neg_strength):
        if neg_embeds is not None and neg_strength > 0.0:
            return embeds + neg_strength * (embeds - neg_embeds)
        return embeds

    def refresh_step(self, *args, **kwargs):
        return _finish(self.refresh_parts(*args, **kwargs))

    @torch.no_grad()
    def refresh_parts(self, embeds, neg_embeds=None, neg_strength=0.0):
        """Advance a from-scratch image of the prompt by one UNet pass.

        Call once per frame; every 4th call returns the finished
        (1, 3, H, W) image in [0, 1], the others return None. Spreading the
        passes out avoids a visible hitch. Restarts if the prompt changes
        partway through. A generator like step_parts.
        """
        if not self._swap_lock.acquire(blocking=False):
            return None
        try:
            if self.unet_engine.context is None:
                return None
            if self._refresh is None or self._refresh[0] is not embeds:
                latents, i = torch.randn_like(self.shared_noise), 0
            else:
                _, latents, i = self._refresh
                latents = self._add_noise(latents, torch.randn_like(latents), i)
            effective = self._apply_negative(embeds, neg_embeds, neg_strength)
            latents = yield from self._denoise(latents, i, effective)
            if i + 1 < len(self._timesteps):
                self._refresh = (embeds, latents, i + 1)
                return None
            self._refresh = None
            # Always the tiny VAE when available: this is only blended in
            # faintly, and a full decode would drop frames.
            image = self._decode(latents, self.tiny_vae is not None)
            return (image / 2 + 0.5).clamp(0, 1)
        finally:
            self._swap_lock.release()

    def step(self, *args, **kwargs):
        return _finish(self.step_parts(*args, **kwargs))

    @torch.no_grad()
    def step_parts(self, input_image, embeds, strength, delta,
                   neg_embeds=None, neg_strength=0.0, detail=False, hint=None):
        """Paint one frame. A generator that yields after queueing each part
        of the work on the GPU and returns the image, so the caller can keep
        drawing in the meantime. The GPU may still be busy with the last parts
        when it returns. step() is the same without the pauses.

        input_image: (1, 3, H, W) float16 CUDA tensor in [0, 1].
        Returns:     (1, 3, H, W) float16 CUDA tensor in [0, 1].

        neg_embeds + neg_strength implement embedding-space negative prompts:
        eff = pos + α·(pos − neg), pushing the conditioning AWAY from the
        negative direction in CLIP space. This is cheaper than true CFG
        (which would need a second UNet pass and halve FPS) and the only
        option that fits the batch=1 TRT engine without recompiling. Effect
        is weaker than CFG but it's free.

        detail adds a second UNet pass at a lower noise level: sharper, slower.

        hint is an optional image for the AI to start from instead of
        input_image. It never reaches the output directly. It also starts one
        noise level higher, with an extra pass, so the AI rebuilds the picture
        around the ControlNet shape rather than tinting what is already there.
        """
        # If a swap is in flight, bypass UNet for this frame — the engine
        # and text encoder are momentarily inconsistent.
        if not self._swap_lock.acquire(blocking=False):
            return input_image
        try:
            if self.unet_engine.context is None:
                return input_image
            x = (input_image if hint is None else hint) * 2.0 - 1.0
            fast = self.fast_vae and self.tiny_vae is not None
            # Always the tiny encoder when there is one: the picture gets
            # noised right after, so only the decoder's quality shows.
            init_latents = self._encode(x, self.tiny_vae is not None)

            # Fixed mid-range noise level — strength is handled in image space below.
            effective_embeds = self._apply_negative(embeds, neg_embeds, neg_strength)
            x0_pred = init_latents
            first = 2 if hint is None else 1
            for i in range(first, 4 if detail else 3):
                noised_latents = self._add_noise(x0_pred, self.shared_noise, i)
                x0_pred = yield from self._denoise(noised_latents, i, effective_embeds)

            decoded = self._decode(x0_pred, fast)
            ai_image = (decoded / 2 + 0.5).clamp(0, 1)

            # Blend in IMAGE space — linear in pixels, so the spatial warp from
            # the visualizer is preserved at (1-strength) weight directly.
            output = torch.lerp(input_image, ai_image, strength)

            # Temporal smooth also in image space.
            if self.prev_output is not None:
                output = torch.lerp(output, self.prev_output, delta)
            self.prev_output = output.detach()

            return output
        finally:
            self._swap_lock.release()
