# SD-orb

**SD-orb** is a high-performance, real-time AI VJ orchestrator. It combines the power of Stable Diffusion (via NVIDIA TensorRT) with audio-reactive feedback loops to create immersive, recursive visuals that respond to live music.

![SD-orb running RealisticVision at 512×512](docs/screenshot.png)

## 🚀 Key Features

- **Real-time AI Generation**: Stable Diffusion 1.5 + LCM (Latent Consistency Model) compiled to NVIDIA TensorRT 10.x for one-step inference per frame.
- **Accurate Audio Reactivity**: `AudioAnalyzer` with a Hann-windowed FFT, musical EQ bands (Bass 20–250 Hz / Mids 250–2000 Hz / Highs 2–8 kHz), per-band auto-gain, and an asymmetric envelope follower (fast attack, slow release) so transients punch through.
- **GPU Feedback Engine**: `Visualizer` does its polar warp on the GPU with `F.grid_sample` — zoom, rotation and decay all happen on resident CUDA tensors, no CPU round-trip.
- **Image-Space Recursion**: The AI step blends in image space (`output = lerp(warped_input, ai_image, strength)`), so geometric warps survive the denoiser instead of getting redrawn back to centre.
- **🎚️ Hot-Swappable Model Bank**: Multiple SD 1.5 engines (RealisticVision, DreamShaper, Deliberate, MeinaMix, …) can be compiled and selected at runtime via a UI dropdown. Engine swap takes ~1–2 s with atomic restore-on-failure, so a bad load can't crash the loop.
- **🌀 Deep Dream**: Local Ollama LLM generates an evolving surreal narrative — each new prompt continues the previous one as a single dream. Picker for any installed model, temperature slider, keyword steering (Influences), history reset.
- **🎥 Recording**: One-click capture of the canvas to MP4. Video uses NVENC (zero CUDA contention with SD); audio is captured in parallel from PulseAudio's system-output monitor (or mic, configurable) at full rate and muxed at stop. Files land in `recordings/`.
- **🎛️ MIDI Learn**: Bind any hardware knob, fader or pad to any UI control. Mappings persist in `midi_mappings.json` across restarts. CC for sliders, Note for buttons/toggles.
- **Interactive UI**: `DearPyGui`, with a scalable display so the rendered canvas can be shown at 2× or more without re-rendering at higher resolution.

## 💻 Hardware Requirements

- **GPU**: NVIDIA RTX 30-series or 40-series (8 GB+ VRAM). NVENC required for the in-app recorder.
- **Driver**: NVIDIA Driver 535+
- **CUDA**: 12.x  •  **TensorRT**: 10.x
- **Audio**: PulseAudio or PipeWire (for the recording feature). PyAudio for the visualizer's analyzer works on ALSA.
- **(Optional) Ollama**: Required only for Deep Dream mode. Any installed instruction-tuned model works; `llama3.1:8b` is a fast default.
- **(Optional) MIDI Controller**: Any class-compliant USB MIDI device — picked up via mido/rtmidi.

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/xaymup/SD-orb.git
cd SD-orb
```

### 2. Setup Virtual Environment
```bash
python3.11 -m venv venv   # tested on 3.11
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-build.txt   # needed for builder.py
```

### 4. Download Models
Place SD 1.5 checkpoints in `models/`. Recommended starter:
[Realistic Vision V6.0 B1](https://civitai.com/models/4201/realistic-vision-v60-b1)

For more variety, see the [Model Bank](#-model-bank) section below.

### 5. Build TensorRT Engine
Engines are compiled for one resolution, 384×384 by default. Takes about 3 min on an RTX 4080, longer on slower cards.
```bash
python builder.py <model_name>              # 384×384
python builder.py <model_name> --size 512   # 512×512, saved as <model_name>-512
```
- `<model_name>` looks up `models/<model_name>.safetensors` and writes `engines/<model_name>/unet.engine`.
- Run with no argument to build the legacy default (`realisticVisionV60B1_v51HyperVAE`).

### 6. (Optional) Shape and scene engines
The **Shapes** and **Scene** tabs use ControlNets. Put `config.json` and the weights, named `diffusion_pytorch_model.safetensors`, in these folders. You only need the ones you want:

| Folder | Used for | Download |
|---|---|---|
| `models/controlnet/qrcode_monster_v2/` | Shapes, logo/text | [QR Code Monster v2](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster/tree/main/v2) |
| `models/controlnet/depth/` | 3D scenes | [ControlNet 1.1 depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth/tree/main) (the `fp16` file) |
| `models/controlnet/openpose/` | Pose dancer | [ControlNet 1.1 openpose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/tree/main) (the `fp16` file) |

Then add them to engines you've already built. Run it again after adding another ControlNet; it only builds what's missing:
```bash
python control_builder.py <engine_name>     # e.g. realisticvision-512
```

### 7. (Optional) Quality decoder engine
Makes the full-quality picture (**Fast decoder** off) about 2.5x faster to decode. Needed once per render size, for all models:
```bash
python vae_builder.py 512
```

### 8. (Optional) Start Ollama for Deep Dream
```bash
ollama serve &
ollama pull llama3.1:8b
```

## 🎮 Usage

```bash
python main.py
```

The viewport title shows live FPS, audio bands, the actual zoom/rot being applied, and warp/AI diff diagnostics:
```
25.9 fps | bass 0.74 mid 0.62 hi 0.47 | zoom 0.877 rot +0.224 | warp_diff 0.16 ai_diff 0.08
```

### Controls

| Section | Control | Notes |
|---|---|---|
| **SD Model** | Dropdown | Hot-swap between any compiled engine in `engines/`. Status line confirms active model. |
| Prompt Playlist | Add / edit / shuffle, Auto Switch on interval | Manual or auto cycling |
| AI | **Strength** | 0 = pure warp passthrough · 0.3 default · 1 = AI fully redraws each frame |
| AI | **Temporal Smooth** | Image-space blend with previous output frame |
| AI | **Scene Refresh** | Every ~2 s a fresh image of the prompt is painted and faintly mixed in, so the subject doesn't dissolve into streaks. 0 = off, try 0.12. |
| AI | **Detail** | Second UNet pass per frame: sharper, but ~27 instead of ~39 fps at 512. |
| AI | **Smooth motion** | Draws the camera movement at up to 60 fps while the AI is still painting the next frame. The window title shows both rates. |
| AI | **Fast decoder** | Swaps the full VAE for a tiny one. 2–4× the framerate, slightly different look. Switches live. |
| AI | **Render size** | 384 or 512. Applies after a restart and needs engines built at that size. |
| AI | **Bypass AI** | Skip the diffusion step entirely — useful for tuning the warp in isolation |
| Shapes | **Paint onto a shape** | The AI paints the prompt onto a music-driven shape: blobs, spectrum ring, bars, a dancer, a realistic pose dancer, or your logo/text. Uses an extra AI pass: ~24 fps at 512, ~19 with Detail. |
| Shapes | **Strength / Glow / Size / React** | Glow hints to the AI how bright the shape should be: 0 blends it into the scenery, higher makes it stand out. Lower Strength (~1.2) lets the prompt win over the shape. React is how hard it moves with the music. |
| Scene | **Fly through a 3D scene** | Tunnel, corridor, city street or landscape. The camera follows the Zoom and Rotate sliders, so the bass drives it. ~23 fps at 512, ~19 with a pose dancer in it. Kaleidoscope is off while a scene is on. |
| Feedback Engine | **Zoom Base / React** | Constant zoom + bass-driven zoom-in pulse |
| Feedback Engine | **Rotate Base / React** | Constant rotation + mids-driven rotation |
| Feedback Engine | **Audio Smooth** | Release time of the envelope follower |
| Recording | **Start / Stop, Audio source** | NVENC video + PulseAudio capture → MP4 in `recordings/`. Pick `system` (loopback) or `mic`. |
| MIDI Learn | **Port, Control, Listen** | Pick port + target control, hit Listen, touch your MIDI device |
| Deep Dream | **Enable** | Switches the auto-prompt cycle to Ollama-generated dreams |
| Deep Dream | **Model / Temp / Reset** | Pick model, push temperature up for weirder dreams, reset history |
| Deep Dream | **Influences** | Comma-separated keywords steer the dream softly toward themes |

### Recommended Starting Settings

For a clearly perceptible "dive into the image" effect with audio reactivity:
- **AI Strength**: 0.3
- **Temporal Smooth**: 0.4
- **Zoom React**: 1.5–2.0
- **Rotate React**: 1.0–1.5

## 🎚️ Model Bank

The runtime hot-swaps between any engines in `engines/`. All engines share the canonical SD 1.5 VAE (`stabilityai/sd-vae-ft-mse`), the same text encoder, and the same LCM scheduler — only the UNet weights differ.

To add a model:

1. Drop the `.safetensors` in `models/` with a clean name (e.g. `models/dreamshaper8.safetensors`).
2. Build the engine:
   ```bash
   python builder.py dreamshaper8
   ```
3. Restart `main.py` — it appears in the **SD Model** dropdown.

Engines live at `engines/<name>/unet.engine`. The flat layout (`engines/<name>.engine`) also works for one-off engines.

### Aesthetic guide

| Model | Vibe | Best for |
|---|---|---|
| **RealisticVision V6** | Cinematic photoreal portraits | "cinematic portrait" / realistic scenes |
| **DreamShaper 8** | Versatile painterly-photoreal | Fantasy, sci-fi, abstract — all-rounder |
| **Deliberate v11** | Strongly painted / illustrated | Best for recursive feedback (brushstrokes trail beautifully on bass kicks) |
| **MeinaMix V8** | Anime, saturated, high-contrast | Anime / "trippy" sets, holds up under aggressive warp |

Many other SD 1.5 finetunes work the same way (AbsoluteReality, EpicRealism, CyberRealistic, Counterfeit, etc.).

## 📊 Performance Notes

End-to-end on an RTX 4080:

| Render size | Full VAE | Fast decoder |
|---|---|---|
| 384×384 | ~20 fps | ~40–60 fps |
| 512×512 | ~11 fps | ~41 fps |

- Zoom and rotation follow real time, so motion speed doesn't change with framerate
- Recording active: ~0 fps drop (NVENC uses the dedicated video engine)
- Deep Dream prompt generation: ~1–3 s per dream, runs in a background thread; never blocks the render loop
- Engine swap: ~1–2 s (releases old engine atomically, falls back if the new one fails to load)

### Display scaling

The UI follows the desktop's scale (`Xft.dpi`). Override it with `SDORB_UI_SCALE=1.5 python main.py`.

## 📂 Project Structure

```
main.py            Entry point, UI, main render loop
pipeline.py        SD1.5 + LCM TRT pipeline (image-space strength/temporal blend,
                   atomic engine swap, canonical SD 1.5 VAE)
visualizer.py      Polar warp + decay, all on GPU via F.grid_sample
audio_analyzer.py  Threaded capture: FFT bands, spectrum and beat detection
shapes.py          Music-driven shapes that guide the ControlNet
scenes.py          3D scenes, drawn as depth for the ControlNet
control_builder.py Builds the ControlNet engines for the Shapes and Scene tabs
vae_builder.py     Builds the full-quality decoder engine
dreamer.py         Background Ollama client for evolving dream prompts + keyword steering
recorder.py        NVENC video + PulseAudio capture, async mux on stop
midi.py            mido-based MIDI input with learn mode and JSON-persisted mappings
builder.py         TensorRT engine compiler — <model_name>, --lora, --size
ui_scale.py        Matches the UI to the desktop's display scale
models/            (gitignored) .safetensors checkpoints
engines/           (gitignored) Compiled TensorRT engines (per-model subdirs)
recordings/        (gitignored) Output MP4 files
midi_mappings.json (gitignored) Persisted MIDI bindings
```

## 📄 License

MIT — see [LICENSE](LICENSE).

## 🙏 Acknowledgments

- [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) for acceleration patterns and the TRT compile path.
- [HuggingFace Diffusers](https://github.com/huggingface/diffusers).
- [Ollama](https://ollama.com/) for the local LLM runtime that powers Deep Dream.
- [DearPyGui](https://github.com/hoffstadt/DearPyGui).
- [mido + python-rtmidi](https://mido.readthedocs.io/) for MIDI input.
