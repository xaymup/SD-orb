import ctypes
import faulthandler
import json
import math
import os
import sys
import threading
import time
import traceback
import torch
import numpy as np
import dearpygui.dearpygui as dpg

faulthandler.enable()  # DEBUG: native (CUDA/TRT) crash tracebacks

import settings as settings_io
import ui_scale
from audio_analyzer import AudioAnalyzer
from visualizer import Visualizer
from pipeline import AIPipeline
from dreamer import Dreamer
from recorder import Recorder
from midi import MidiController
from fullscreen import FullscreenOutput
from upscaler import Upscaler
from scenes import MODES as SCENE_MODES, NEAR as SCENE_NEAR, HORIZON as SCENE_HORIZON, ROLLS as SCENE_ROLLS, ZOOM_DISTANCE, Scenes
from shapes import MODES as SHAPE_MODES, POSE_MODE, Shapes

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
RENDER_SIZES = (384, 512)
_SAVED = settings_io.load()
# Engines are compiled for one resolution, so this picks which ones are usable.
RENDER_SIZE = _SAVED.get("render_size", 384)
if RENDER_SIZE not in RENDER_SIZES:
    RENDER_SIZE = 384

# Frame rate the motion sliders were tuned at. Motion is scaled by real frame
# time against this, so it looks the same speed at any fps.
MOTION_REF_FPS = 20.0

# Scene refresh: how often a fresh image of the prompt is painted, and the
# frame rate its slider value is defined at.
REFRESH_INTERVAL_S = 2.0
REFRESH_REF_FPS = 40.0


def engine_size(engine_dir: str) -> int:
    """Resolution an engine was compiled for. Older manifests predate the
    field and were all built at 384."""
    try:
        with open(os.path.join(engine_dir, "manifest.json")) as f:
            return int(json.load(f).get("size", 384))
    except (OSError, ValueError):
        return 384


def discover_engines(size: int) -> list[tuple[str, str]]:
    """Find UNet engines compiled for this resolution. Supports two layouts:
    - flat:   engines/<name>.engine
    - subdir: engines/<name>/unet.engine
    Returns [(display_name, path)] sorted alphabetically.
    """
    out = []
    if os.path.isdir("engines"):
        for entry in os.listdir("engines"):
            full = os.path.join("engines", entry)
            if entry.endswith(".engine") and os.path.isfile(full) and size == 384:
                out.append((entry[:-len(".engine")], full))
            elif os.path.isdir(full) and entry != "onnx":
                sub = os.path.join(full, "unet.engine")
                if os.path.isfile(sub) and engine_size(full) == size:
                    out.append((entry, sub))
    return sorted(out)


def _checkpoint_for(model_name: str) -> str | None:
    for ext in (".safetensors", ".ckpt"):
        p = f"models/{model_name}{ext}"
        if os.path.exists(p):
            return p
    return None


def resolve_engine(engine_name: str) -> tuple[str | None, list[tuple[str, float]], str]:
    """Return (checkpoint_path, loras, style_hint) for an engine. New-style
    engines have a manifest.json pinning the exact base + LoRA recipe plus a
    style hint for the dreamer; legacy engines fall back to engine-name-
    equals-checkpoint-name with no LoRAs and no style."""
    manifest_path = f"engines/{engine_name}/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            m = json.load(f)
        ckpt = _checkpoint_for(m["base"])
        loras = [
            (f"loras/{l['name']}.safetensors", float(l["scale"]))
            for l in m.get("loras", [])
        ]
        return ckpt, loras, m.get("style", "")
    return _checkpoint_for(engine_name), [], ""


# Pick whatever engine is available at startup. Hardcoding a single path
# breaks the moment that engine gets renamed or removed.
_available_engines = discover_engines(RENDER_SIZE)
if not _available_engines and RENDER_SIZE != 384:
    print(f"No {RENDER_SIZE}px engines built yet, falling back to 384.")
    RENDER_SIZE = 384
    _available_engines = discover_engines(RENDER_SIZE)
WIDTH = HEIGHT = RENDER_SIZE
if not _available_engines:
    raise SystemExit("No engines found under engines/. Run `python builder.py <name>` first.")
# Reopen on the last-used model (or its twin at the other resolution).
_last = str(_SAVED.get("sd_model_combo", "")).removesuffix("-512")
STARTUP_ENGINE_NAME, ENGINE_PATH = next(
    (e for e in _available_engines if e[0].removesuffix("-512") == _last),
    _available_engines[0],
)
MODEL_PATH, STARTUP_LORAS, STARTUP_STYLE = resolve_engine(STARTUP_ENGINE_NAME)
if MODEL_PATH is None:
    raise SystemExit(
        f"Startup engine '{STARTUP_ENGINE_NAME}' has no resolvable checkpoint in models/."
    )
print(f"Startup engine: {STARTUP_ENGINE_NAME} ({ENGINE_PATH})")
if STARTUP_LORAS:
    print(f"  with LoRAs: {', '.join(f'{p}@{s}' for p, s in STARTUP_LORAS)}")
if STARTUP_STYLE:
    print(f"  dreamer style hint: {STARTUP_STYLE}")

# ---------------------------------------------------------------------------
# STATE
# ---------------------------------------------------------------------------
state = {
    "prompts": [
        "cinematic portrait, realistic lighting, 8k, ultra detailed, bokeh",
        "neon cyberpunk city, rain, reflections, futuristic atmosphere",
        "dreamy ethereal forest, mystical lights, soft focus, fantasy",
        "abstract liquid metal, iridescent colors, 3d render, sleek"
    ],
    "current_p_idx": 0,
    "current_p": "",
    "auto_switch": True,
    "switch_interval": 30.0,
    "last_switch": time.time(),
    "shuffle": True,
    "embeds": None,
    "deep_dream": False,
    "neg_p": "nudity, nsfw, naked, nude, sexual, breasts, genitals, suggestive, erotic, lingerie, underwear, porn, explicit",
    "neg_embeds": None,
}
state["current_p"] = state["prompts"][0]

# Pre-UI restore: prompt list + current selection have to be applied before
# refresh_prompt_list() runs, so widgets render with the saved playlist.
# Other knobs are restored post-UI via dpg.set_value (see further below).
if isinstance(_SAVED.get("prompts"), list) and _SAVED["prompts"]:
    state["prompts"] = [str(p) for p in _SAVED["prompts"]]
    idx = _SAVED.get("current_p_idx", 0)
    state["current_p_idx"] = max(0, min(int(idx), len(state["prompts"]) - 1))
    state["current_p"] = _SAVED.get("current_p") or state["prompts"][state["current_p_idx"]]

# ---------------------------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------------------------
print("Initializing 113.Milkdrop AI Orchestrator...")
audio = AudioAnalyzer()
viz = Visualizer(WIDTH, HEIGHT)
shapes = Shapes(WIDTH)
scenes = Scenes(WIDTH)
ai = AIPipeline(MODEL_PATH, ENGINE_PATH, width=WIDTH, height=HEIGHT, loras=STARTUP_LORAS)
dreamer = Dreamer()
dreamer.set_style(STARTUP_STYLE)
recorder = Recorder(WIDTH, HEIGHT, fps=30)
midi = MidiController()
fullscreen = FullscreenOutput()
upscaler = Upscaler()


def _output_size() -> tuple[int, int]:
    """Frame size for downstream consumers (fullscreen viewer, recorder).
    Returns the upscaled size only if the upscaler is both enabled AND
    loaded — a disabled or unloaded upscaler must not change the size."""
    if upscaler.enabled and upscaler.is_loaded():
        return WIDTH * upscaler.scale, HEIGHT * upscaler.scale
    return WIDTH, HEIGHT


# Rec.709 luminance weights, broadcast-shaped for (1, 3, H, W).
_LUMA_W = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda", dtype=torch.float16).view(1, 3, 1, 1)


@torch.no_grad()
def adjust_color(t: torch.Tensor, brightness: float, contrast: float,
                 saturation: float, gamma: float) -> torch.Tensor:
    """Image-space color decoration applied to the DISPLAY tensor only,
    never to the recursive ai_tensor. Keeping it out of the feedback loop
    means a brightness boost lifts the perceived output without compounding
    each frame (which would saturate to white in seconds). Defaults are
    identity — return the input when all sliders are at neutral."""
    out = t
    if brightness != 0.0:
        out = out + brightness
    if contrast != 1.0:
        out = (out - 0.5) * contrast + 0.5
    if saturation != 1.0:
        # Per-pixel luminance, broadcast back across RGB.
        lum = (out * _LUMA_W).sum(dim=1, keepdim=True)
        out = lum + (out - lum) * saturation
    out = out.clamp(0.0, 1.0)
    if gamma != 1.0:
        out = out.pow(1.0 / gamma)
    return out

# (tag, label, type, min, max). Buttons use ("trigger" routing in apply_midi).
MIDI_CONTROLS = [
    ("strength_sl",     "AI Strength",      "slider",   0.0,  1.0),
    ("delta_sl",        "Temporal Smooth",  "slider",   0.0,  0.98),
    ("audio_smooth_sl", "Audio Smooth",     "slider",   0.0,  0.99),
    ("zoom_base_sl",    "Zoom Base",        "slider",   0.8,  1.1),
    ("zoom_sens_sl",    "Zoom React",       "slider",   0.0,  2.0),
    ("rot_base_sl",     "Rotate Base",      "slider",  -0.1,  0.1),
    ("rot_sens_sl",     "Rotate React",     "slider",   0.0,  2.0),
    ("kaleido_base_sl", "Kaleido Base",     "slider",   0.0,  1.0),
    ("kaleido_sens_sl", "Kaleido React",    "slider",   0.0,  2.0),
    ("interval_sl",     "Switch Interval",  "slider",   5.0,  300.0),
    ("dream_temp_sl",   "Dream Temp",       "slider",   0.3,  1.6),
    ("auto_sw_cb",      "Auto Switch",      "checkbox", 0,    1),
    ("shuffle_cb",      "Shuffle",          "checkbox", 0,    1),
    ("bypass_ai_cb",    "Bypass AI",        "checkbox", 0,    1),
    ("fast_vae_cb",     "Fast Decoder",     "checkbox", 0,    1),
    ("detail_cb",       "Detail Mode",      "checkbox", 0,    1),
    ("smooth_cb",       "Smooth Motion",    "checkbox", 0,    1),
    ("refresh_sl",      "Scene Refresh",    "slider",   0.0,  0.5),
    ("shape_cb",        "Shape On/Off",     "checkbox", 0,    1),
    ("next_shape",      "Next Shape",       "button",   0,    1),
    ("next_scene",      "Next Scene",       "button",   0,    1),
    ("shape_strength_sl", "Shape Strength", "slider",   0.0,  2.0),
    ("shape_glow_sl",   "Shape Glow",       "slider",   0.0,  0.6),
    ("shape_size_sl",   "Shape Size",       "slider",   0.3,  1.6),
    ("shape_react_sl",  "Shape React",      "slider",   0.0,  2.0),
    ("scene_cb",        "Scene On/Off",     "checkbox", 0,    1),
    ("scene_strength_sl", "Scene Strength", "slider",   0.0,  2.0),
    ("scene_speed_sl",  "Scene Speed",      "slider",   0.0,  3.0),
    ("scene_react_sl",  "Scene React",      "slider",   0.0,  2.0),
    ("deep_dream_cb",   "Deep Dream",       "checkbox", 0,    1),
    ("record_audio_cb", "Record Audio",     "checkbox", 0,    1),
    ("next_prompt",     "→ Next Prompt",    "button",   0,    1),
    ("record_btn",      "→ Toggle Recording","button",  0,    1),
    ("dream_reset",     "→ Reset Dream",    "button",   0,    1),
    ("random_engine",   "→ Random Engine",  "button",   0,    1),
    ("brightness_sl",   "Brightness",       "slider",  -0.3,  0.3),
    ("contrast_sl",     "Contrast",         "slider",   0.5,  2.0),
    ("saturation_sl",   "Saturation",       "slider",   0.0,  2.0),
    ("gamma_sl",        "Gamma",            "slider",   0.5,  2.0),
]

# Registry populated by UI setup: maps a MIDI button tag to a zero-arg
# callable. Lets apply_midi_updates trigger actions that are defined inside
# the dpg.window setup block (closures over UI-local state) without forcing
# them to module level.
midi_actions: dict[str, "callable"] = {}

DREAM_MODELS = [
    "llama3.1:8b",
    "qwen3.5:9b",
    "qwen3:14b",
    "deepseek-r1:14b",
]

def update_embeds(prompt):
    state["embeds"] = ai.get_embeds(prompt)
    state["current_p"] = prompt

def update_neg_embeds(neg_prompt):
    """Re-encode the negative prompt against the active text encoder. Called
    on edit and after an SD engine swap (the new text encoder produces
    different embeddings, so a cached neg_embeds from before the swap would
    pull the conditioning in the wrong direction)."""
    state["neg_p"] = neg_prompt
    state["neg_embeds"] = ai.get_embeds(neg_prompt) if neg_prompt.strip() else None

def next_prompt():
    # Deep Dream takes over the prompt cycle when enabled and we have a dream ready.
    if state["deep_dream"]:
        dream = dreamer.latest_dream
        if dream:
            update_embeds(dream)
            dpg.set_value("prompt_in", dream)
            if dpg.does_item_exist("dream_text"):
                dpg.set_value("dream_text", dream)
            dreamer.request_dream()  # queue the next one for the following switch
            state["last_switch"] = time.time()
            return
        # No dream ready yet — kick one off and fall through to manual this round.
        dreamer.request_dream()

    if not state["prompts"]:
        return
    if state["shuffle"]:
        state["current_p_idx"] = np.random.randint(0, len(state["prompts"]))
    else:
        state["current_p_idx"] = (state["current_p_idx"] + 1) % len(state["prompts"])

    p = state["prompts"][state["current_p_idx"]]
    update_embeds(p)
    dpg.set_value("prompt_in", p)
    state["last_switch"] = time.time()

def edit_prompt(idx, new_val):
    state["prompts"][idx] = new_val
    if state["current_p_idx"] == idx:
        update_embeds(new_val)
        dpg.set_value("prompt_in", new_val)

def select_prompt(idx):
    state["current_p_idx"] = idx
    p = state["prompts"][idx]
    update_embeds(p)
    dpg.set_value("prompt_in", p)
    state["last_switch"] = time.time()

def refresh_prompt_list():
    if not dpg.does_item_exist("prompt_list_group"): return
    dpg.delete_item("prompt_list_group", children_only=True)
    for i, p in enumerate(state["prompts"]):
        with dpg.group(horizontal=True, parent="prompt_list_group"):
            dpg.add_button(label=">", callback=lambda s, a, u: select_prompt(u), user_data=i)
            dpg.add_input_text(default_value=p, width=px(230), callback=lambda s, a, u: edit_prompt(u, a), user_data=i)
            dpg.add_button(label="X", callback=lambda s, a, u: remove_prompt(u), user_data=i)

def add_prompt(s, a):
    new_p = dpg.get_value("new_prompt_in")
    if new_p:
        state["prompts"].append(new_p)
        dpg.set_value("new_prompt_in", "")
        refresh_prompt_list()

def remove_prompt(idx):
    if len(state["prompts"]) > 1:
        state["prompts"].pop(idx)
        refresh_prompt_list()

update_embeds(state["current_p"])


def apply_midi_updates():
    pending = midi.consume_pending()
    for tag, value in pending.items():
        # Buttons / triggers
        if value == "trigger":
            handler = midi_actions.get(tag)
            if handler:
                handler()
                continue
            if tag == "next_prompt":
                next_prompt()
            elif tag == "record_btn":
                if recorder.is_recording:
                    recorder.stop()
                    if dpg.does_item_exist("record_btn"):
                        dpg.set_item_label("record_btn", "● Start Recording")
                else:
                    w, h = _output_size()
                    recorder.start(
                        include_audio=dpg.get_value("record_audio_cb"),
                        audio_source=dpg.get_value("audio_source_combo"),
                        width=w, height=h,
                    )
                    if dpg.does_item_exist("record_btn"):
                        dpg.set_item_label("record_btn", "■ Stop Recording")
            elif tag == "dream_reset":
                # _reset_dream is defined inside the Dream tab and lives at
                # module scope (with-blocks don't introduce scopes), so it's
                # resolvable by the time MIDI events flow.
                _reset_dream()
            continue

        # Toggle (note-on on a checkbox)
        if value == "toggle":
            if dpg.does_item_exist(tag):
                cur = dpg.get_value(tag)
                value = not cur
            else:
                continue

        # Apply to widget if it exists
        if dpg.does_item_exist(tag):
            dpg.set_value(tag, value)

        # Mirror into state / dreamer for fields driven by callbacks rather
        # than read-each-frame.
        if tag == "auto_sw_cb":
            state["auto_switch"] = bool(value)
        elif tag == "shuffle_cb":
            state["shuffle"] = bool(value)
        elif tag == "deep_dream_cb":
            state["deep_dream"] = bool(value)
            if value and dreamer.latest_dream is None:
                dreamer.request_dream()
        elif tag == "interval_sl":
            state["switch_interval"] = float(value)
        elif tag == "dream_temp_sl":
            dreamer.set_temperature(float(value))
        elif tag in ("shape_cb", "scene_cb"):
            _load_shape_engines(dpg.get_value("sd_model_combo"))

# ---------------------------------------------------------------------------
# UI SETUP
# ---------------------------------------------------------------------------
dpg.create_context()
UI_SCALE = ui_scale.detect_scale()
ui_scale.apply(UI_SCALE)


def px(n: float) -> int:
    """Design pixels → actual pixels at the desktop's display scale."""
    return round(n * UI_SCALE)


with dpg.texture_registry():
    dpg.add_dynamic_texture(width=WIDTH, height=HEIGHT, default_value=[0]*WIDTH*HEIGHT*4, tag="ai_tex")

DISPLAY_SCALE = 768 / WIDTH  # preview is 768² whatever the render size
DISPLAY_W = px(WIDTH  * DISPLAY_SCALE)
DISPLAY_H = px(HEIGHT * DISPLAY_SCALE)
# Shrink the preview if it plus the prompt strip wouldn't fit on screen.
_screen_h = ui_scale.screen_height()
if _screen_h:
    _fit = min(1.0, max(px(384), _screen_h * 0.88 - px(230)) / DISPLAY_H)
    DISPLAY_W, DISPLAY_H = round(DISPLAY_W * _fit), round(DISPLAY_H * _fit)


def add_copyable_text(default_value, **kwargs):
    """add_text + right-click 'Copy' popup. Value is read at click time
    so dynamic widgets (dream prompt, status lines) copy their *current*
    text, not whatever was set at construction."""
    text_id = dpg.add_text(default_value, **kwargs)
    with dpg.popup(text_id, mousebutton=dpg.mvMouseButton_Right):
        dpg.add_button(
            label="Copy",
            user_data=text_id,
            callback=lambda s, a, u: dpg.set_clipboard_text(dpg.get_value(u) or ""),
        )
    return text_id


with dpg.window(label="113.RECURSIVE AI — Modular RV6", tag="main_window", width=px(390) + DISPLAY_W, height=DISPLAY_H + px(60)):
    # Top prompt strip — spans the full viewport so the prompt has the room
    # it deserves. Negative prompt + strength sit beside each other below.
    dpg.add_input_text(
        tag="prompt_in", default_value=state["current_p"],
        callback=lambda s, a: update_embeds(a),
        multiline=True, width=-1, height=px(70),
    )
    with dpg.group(horizontal=True):
        dpg.add_input_text(
            label="", tag="neg_prompt_in",
            default_value=state["neg_p"],
            callback=lambda s, a: update_neg_embeds(a),
            multiline=True, width=px(-220), height=px(50),
        )
        with dpg.group():
            dpg.add_text("Negative prompt + strength", color=(150, 150, 150))
            dpg.add_slider_float(
                label="", tag="neg_strength_sl",
                min_value=0.0, max_value=1.5, default_value=0.5,
                width=px(180),
            )
    dpg.add_separator()

    with dpg.table(header_row=False):
        dpg.add_table_column(width_fixed=True, init_width_or_weight=px(330))
        dpg.add_table_column()
        with dpg.table_row():
            with dpg.group():
                # =========================================================
                # ALWAYS-VISIBLE: engine, master mix knobs. Everything else
                # lives in a tab bar below to keep the panel short.
                # =========================================================

                # SD Model picker — hot-swaps the TRT engine in place.
                _engines = discover_engines(RENDER_SIZE)
                _engine_names = [n for n, _ in _engines] or ["(none)"]
                _engine_paths = {n: p for n, p in _engines}
                _current_engine_name = STARTUP_ENGINE_NAME if STARTUP_ENGINE_NAME in _engine_paths else _engine_names[0]

                def _format_engine_details(name: str) -> str:
                    """Multi-line summary of an engine's LoRA stack + style for the
                    detail widget under the dropdown. Pulled live from manifest.json
                    so edits to a manifest show up after a swap, no restart needed."""
                    _, loras, style = resolve_engine(name)
                    lines = []
                    if loras:
                        lines.append("Style LoRAs: " + ", ".join(f"{os.path.basename(p).replace('.safetensors','')}@{s}" for p, s in loras))
                    else:
                        lines.append("Style LoRAs: (none)")
                    lines.append("LCM: built in")  # builder.py fuses it into every engine
                    if style:
                        lines.append("Style: " + style)
                    return "\n".join(lines)

                def _load_shape_engines(engine_name):
                    """Load the ControlNets the Shapes and Scene tabs need for the
                    active model, or drop them when both are off. Never raises:
                    these are optional."""
                    if not dpg.does_item_exist("scene_cb"):
                        return
                    # tag of the status line: ControlNet that tab needs
                    wanted = {}
                    if dpg.get_value("shape_cb"):
                        pose = dpg.get_value("shape_mode_combo") == POSE_MODE
                        wanted["shape_status"] = "pose" if pose else "shape"
                    if dpg.get_value("scene_cb"):
                        wanted["scene_status"] = "depth"
                    for tag in ("shape_status", "scene_status"):
                        dpg.set_value(tag, "loading…" if tag in wanted else "")
                    if not wanted:
                        ai.unload_control()
                        return
                    try:
                        ai.load_control(os.path.dirname(_engine_paths[engine_name]), tuple(wanted.values()))
                        message = ""
                    except FileNotFoundError:
                        ai.unload_control()
                        message = f"not built for this model. Run: python control_builder.py {engine_name}"
                    except Exception as e:
                        ai.unload_control()
                        message = f"load failed: {e}"
                    for tag in wanted:
                        dpg.set_value(tag, message)

                def _reload_controls():
                    _load_shape_engines(dpg.get_value("sd_model_combo"))

                def _next_shape():
                    cur = dpg.get_value("shape_mode_combo")
                    i = SHAPE_MODES.index(cur) if cur in SHAPE_MODES else -1
                    dpg.set_value("shape_mode_combo", SHAPE_MODES[(i + 1) % len(SHAPE_MODES)])
                    _reload_controls()  # the pose dancer uses its own ControlNet

                midi_actions["next_shape"] = _next_shape

                def _next_scene():
                    cur = dpg.get_value("scene_mode_combo")
                    i = SCENE_MODES.index(cur) if cur in SCENE_MODES else -1
                    dpg.set_value("scene_mode_combo", SCENE_MODES[(i + 1) % len(SCENE_MODES)])

                midi_actions["next_scene"] = _next_scene

                def _swap_sd_model(s, a):
                    path = _engine_paths.get(a)
                    if not path:
                        return
                    checkpoint, loras, style_hint = resolve_engine(a)
                    if checkpoint is None:
                        dpg.set_value("sd_model_status", f"no checkpoint for {a}")
                        return
                    dpg.set_value("sd_model_status", f"loading {a}…")
                    try:
                        ai.swap_engine(path, checkpoint, loras)
                        # Re-encode prompt with the model's own text encoder.
                        if state["current_p"]:
                            update_embeds(state["current_p"])
                        # Same text-encoder swap invalidates the cached
                        # negative embedding.
                        update_neg_embeds(state["neg_p"])
                        # Pivot the dreamer aesthetic to match the new engine.
                        dreamer.set_style(style_hint)
                        dpg.set_value("sd_model_status", f"active: {a}")
                        dpg.set_value("sd_model_details", _format_engine_details(a))
                        _load_shape_engines(a)
                    except Exception as e:
                        dpg.set_value("sd_model_status", f"swap failed: {e}")

                def _random_engine_swap():
                    """Pick a different engine at random. Excludes the current one
                    so the action always changes something — otherwise on a one-
                    engine setup the MIDI button would silently no-op."""
                    cur = dpg.get_value("sd_model_combo")
                    candidates = [n for n in _engine_names if n != cur and n != "(none)"]
                    if not candidates:
                        return
                    pick = candidates[np.random.randint(0, len(candidates))]
                    dpg.set_value("sd_model_combo", pick)
                    _swap_sd_model(None, pick)

                # Expose to MIDI: maps "random_engine" trigger → this callable.
                midi_actions["random_engine"] = _random_engine_swap

                dpg.add_combo(
                    items=_engine_names, default_value=_current_engine_name,
                    label="SD Model", tag="sd_model_combo",
                    callback=_swap_sd_model, width=px(-80),
                )
                dpg.add_button(label="Random Engine", tag="random_engine",
                               callback=lambda: _random_engine_swap(), width=-1)
                add_copyable_text(f"active: {_current_engine_name}", tag="sd_model_status", color=(160, 200, 160))
                add_copyable_text(
                    _format_engine_details(_current_engine_name),
                    tag="sd_model_details", color=(160, 160, 200), wrap=px(320),
                )
                dpg.add_separator()

                dpg.add_slider_float(label="AI Strength",     tag="strength_sl", min_value=0.0, max_value=1.0,  default_value=0.3)
                dpg.add_slider_float(label="Temporal Smooth", tag="delta_sl",    min_value=0.0, max_value=0.98, default_value=0.4)
                dpg.add_slider_float(label="Scene Refresh",   tag="refresh_sl",  min_value=0.0, max_value=0.5,  default_value=0.0)
                dpg.add_checkbox(label="Smooth motion (draw frames in between)", tag="smooth_cb", default_value=True)
                dpg.add_checkbox(label="Detail (2 passes, slower)", tag="detail_cb", default_value=False)
                dpg.add_checkbox(label="Bypass AI (raw warp feedback)", tag="bypass_ai_cb", default_value=False)
                dpg.add_checkbox(label="Fast decoder (softer faces and textures)", tag="fast_vae_cb", default_value=False)
                dpg.add_combo(
                    items=[str(s) for s in RENDER_SIZES], default_value=str(RENDER_SIZE),
                    label="Render size", tag="render_size_combo", width=px(-120),
                    callback=lambda s, a: dpg.set_value(
                        "render_size_status",
                        "" if int(a) == RENDER_SIZE else
                        "applies after restart" if discover_engines(int(a)) else
                        f"no {a}px engines built yet",
                    ),
                )
                dpg.add_text("", tag="render_size_status", color=(200, 160, 80))
                dpg.add_separator()

                with dpg.tab_bar():
                    # ---------------------------------------------- Playlist
                    with dpg.tab(label="Playlist"):
                        dpg.add_checkbox(label="Auto Switch", tag="auto_sw_cb", default_value=state["auto_switch"], callback=lambda s, a: state.update({"auto_switch": a}))
                        dpg.add_slider_float(label="Interval (s)", tag="interval_sl", min_value=5.0, max_value=300.0, default_value=state["switch_interval"], callback=lambda s, a: state.update({"switch_interval": a}))
                        dpg.add_checkbox(label="Shuffle", tag="shuffle_cb", default_value=state["shuffle"], callback=lambda s, a: state.update({"shuffle": a}))
                        dpg.add_button(label="Next Prompt", callback=next_prompt, width=-1)
                        dpg.add_separator()
                        with dpg.group(horizontal=True):
                            dpg.add_input_text(tag="new_prompt_in", hint="Add new prompt...", width=px(230))
                            dpg.add_button(label="+", callback=add_prompt)
                        with dpg.child_window(tag="prompt_list_group", height=px(130), border=False):
                            pass
                        refresh_prompt_list()

                    # ---------------------------------------------- Look
                    # ------------------------------------------------ Shapes
                    with dpg.tab(label="Shapes"):
                        dpg.add_checkbox(
                            label="Paint onto a shape", tag="shape_cb", default_value=False,
                            callback=lambda: _load_shape_engines(dpg.get_value("sd_model_combo")),
                        )
                        dpg.add_text("", tag="shape_status", color=(200, 160, 80), wrap=px(320))
                        dpg.add_combo(items=list(SHAPE_MODES), default_value=SHAPE_MODES[0],
                                      label="Shape", tag="shape_mode_combo", width=px(-80),
                                      callback=lambda: _reload_controls())
                        dpg.add_slider_float(label="Strength", tag="shape_strength_sl", min_value=0.0, max_value=2.0, default_value=2.0)
                        dpg.add_slider_float(label="Glow",     tag="shape_glow_sl",     min_value=0.0, max_value=0.6, default_value=0.35)
                        dpg.add_slider_float(label="Size",     tag="shape_size_sl",     min_value=0.3, max_value=1.6, default_value=1.0)
                        dpg.add_slider_float(label="React",    tag="shape_react_sl",    min_value=0.0, max_value=2.0, default_value=1.0)
                        dpg.add_checkbox(label="Dark shape on light", tag="shape_invert_cb", default_value=False)
                        dpg.add_checkbox(label="Show shape only", tag="shape_preview_cb", default_value=False)
                        dpg.add_separator()
                        dpg.add_text("Logo / text", color=(200, 200, 200))
                        dpg.add_input_text(label="Text", tag="shape_text_in", default_value="SD-ORB", width=px(-80))
                        with dpg.file_dialog(
                            tag="shape_file_dialog", show=False, modal=True,
                            width=px(620), height=px(400),
                            callback=lambda s, a: dpg.set_value("shape_image_in", a["file_path_name"]),
                        ):
                            dpg.add_file_extension("Images{.png,.jpg,.jpeg,.webp}")
                        dpg.add_input_text(label="Image", tag="shape_image_in", hint="optional, replaces text", width=px(-80))
                        dpg.add_button(label="Choose image...", width=-1,
                                       callback=lambda: dpg.show_item("shape_file_dialog"))

                    # ------------------------------------------------- Scene
                    with dpg.tab(label="Scene"):
                        dpg.add_checkbox(
                            label="Fly through a 3D scene", tag="scene_cb", default_value=False,
                            callback=lambda: _reload_controls(),
                        )
                        dpg.add_text("", tag="scene_status", color=(200, 160, 80), wrap=px(320))
                        dpg.add_combo(items=list(SCENE_MODES), default_value=SCENE_MODES[0],
                                      label="Scene", tag="scene_mode_combo", width=px(-80))
                        dpg.add_slider_float(label="Strength", tag="scene_strength_sl", min_value=0.0, max_value=2.0, default_value=0.7)
                        dpg.add_slider_float(label="Speed",    tag="scene_speed_sl",    min_value=0.0, max_value=3.0, default_value=1.0)
                        dpg.add_slider_float(label="React",    tag="scene_react_sl",    min_value=0.0, max_value=2.0, default_value=1.0)
                        dpg.add_checkbox(label="Show depth only", tag="scene_preview_cb", default_value=False)
                        dpg.add_text(
                            "The camera follows the Zoom and Rotate sliders. "
                            "Combine it with the Shapes tab to put a shape in the scene.",
                            color=(150, 150, 150), wrap=px(320),
                        )

                    # -------------------------------------------------- Look
                    with dpg.tab(label="Look"):
                        dpg.add_text("Output Color", color=(200, 200, 200))
                        dpg.add_slider_float(label="Brightness", tag="brightness_sl", min_value=-0.3, max_value=0.3, default_value=0.0)
                        dpg.add_slider_float(label="Contrast",   tag="contrast_sl",   min_value=0.5,  max_value=2.0, default_value=1.0)
                        dpg.add_slider_float(label="Saturation", tag="saturation_sl", min_value=0.0,  max_value=2.0, default_value=1.0)
                        dpg.add_slider_float(label="Gamma",      tag="gamma_sl",      min_value=0.5,  max_value=2.0, default_value=1.0)
                        def _reset_color():
                            dpg.set_value("brightness_sl", 0.0)
                            dpg.set_value("contrast_sl",   1.0)
                            dpg.set_value("saturation_sl", 1.0)
                            dpg.set_value("gamma_sl",      1.0)
                        dpg.add_button(label="Reset Color", callback=lambda: _reset_color(), width=-1)

                        dpg.add_separator()
                        dpg.add_text("Feedback Engine", color=(200, 200, 200))
                        dpg.add_slider_float(label="Audio Smooth",   tag="audio_smooth_sl", min_value=0.0, max_value=0.99, default_value=0.7)
                        dpg.add_slider_float(label="Zoom Base",      tag="zoom_base_sl",  min_value=0.8, max_value=1.1,  default_value=0.98)
                        dpg.add_slider_float(label="Zoom React",    tag="zoom_sens_sl",  min_value=0.0, max_value=2.0,  default_value=1.0)
                        dpg.add_slider_float(label="Rotate Base",    tag="rot_base_sl",   min_value=-0.1, max_value=0.1, default_value=0.01)
                        dpg.add_slider_float(label="Rotate React",  tag="rot_sens_sl",   min_value=0.0, max_value=2.0,  default_value=1.0)
                        dpg.add_combo(
                            items=["Off", "Mirror-fold", "Anisotropic stretch", "Stretch-in-folds"],
                            default_value="Off",
                            label="Kaleido Mode", tag="kaleido_mode_combo",
                        )
                        dpg.add_combo(
                            items=["Bass", "Mids", "Highs"],
                            default_value="Bass",
                            label="Kaleido Band", tag="kaleido_band_combo",
                        )
                        dpg.add_slider_float(label="Kaleido Base",   tag="kaleido_base_sl", min_value=0.0, max_value=1.0, default_value=0.0)
                        dpg.add_slider_float(label="Kaleido React",  tag="kaleido_sens_sl", min_value=0.0, max_value=2.0, default_value=1.0)

                    # ---------------------------------------------- Dream
                    with dpg.tab(label="Dream"):
                        def _toggle_dream(s, a):
                            state["deep_dream"] = a
                            if a and dreamer.latest_dream is None:
                                dreamer.request_dream()
                        dpg.add_checkbox(label="Enable Deep Dream", tag="deep_dream_cb", default_value=False, callback=_toggle_dream)
                        dpg.add_checkbox(
                            label="Run llama on CPU (smoother FPS)",
                            tag="dream_cpu_cb", default_value=True,
                            callback=lambda s, a: dreamer.set_cpu_only(a),
                        )
                        dpg.add_combo(items=DREAM_MODELS, default_value=DREAM_MODELS[0], tag="dream_model_cb", callback=lambda s, a: dreamer.set_model(a), width=-1)
                        dpg.add_slider_float(label="Dream Temp", tag="dream_temp_sl", min_value=0.3, max_value=1.6, default_value=1.1, callback=lambda s, a: dreamer.set_temperature(a))
                        dpg.add_input_text(
                            label="Influences", tag="dream_keywords_in",
                            hint="e.g. underwater, neon, glass",
                            callback=lambda s, a: dreamer.set_keywords(a),
                            width=px(-80),
                        )
                        dpg.add_text("Current dream:")
                        add_copyable_text("(idle)", tag="dream_text", wrap=px(320))
                        add_copyable_text("", tag="dream_status", color=(200, 160, 80))

                        def _reset_dream():
                            # Clear LLM history + cached dream so the next
                            # generation starts fresh. Reset the visible
                            # text so the click feels like it did something
                            # (otherwise dream_text keeps the last value
                            # since the live-update branch skips on None).
                            # Kick off a new dream immediately if Deep
                            # Dream is on, so the cycle restarts without
                            # waiting for the next interval / manual click.
                            dreamer.reset()
                            if dpg.does_item_exist("dream_text"):
                                dpg.set_value("dream_text", "(idle)")
                            if state["deep_dream"]:
                                dreamer.request_dream()
                        dpg.add_button(label="Reset Dream", callback=lambda: _reset_dream(), width=-1)

                    # ---------------------------------------------- Devices
                    with dpg.tab(label="Devices"):
                        # ----- Audio Input -----
                        dpg.add_text("Audio Input", color=(200, 200, 200))
                        def _refresh_audio_devices():
                            devices = AudioAnalyzer.list_input_devices()
                            items = [f"{idx}: {name}" for idx, name in devices] or ["(none)"]
                            dpg.configure_item("audio_in_combo", items=items)
                            cur = audio.current_device
                            match = next(
                                (s for s in items if cur is not None and s.startswith(f"{cur}:")),
                                items[0],
                            )
                            dpg.set_value("audio_in_combo", match)

                        def _select_audio_device(s, a):
                            if not a or a == "(none)":
                                return
                            idx_str, _, _ = a.partition(":")
                            try:
                                audio.set_device(int(idx_str))
                            except ValueError:
                                pass

                        dpg.add_combo(
                            items=["(none)"], default_value="(none)", tag="audio_in_combo",
                            label="Device", callback=_select_audio_device, width=px(-80),
                        )
                        dpg.add_button(label="Refresh Devices", callback=lambda: _refresh_audio_devices(), width=-1)
                        dpg.add_text(
                            "Tip: on Linux, pick a 'monitor' source to react to system audio.",
                            color=(160, 160, 160), wrap=px(320),
                        )
                        _refresh_audio_devices()

                        dpg.add_separator()
                        # ----- Fullscreen Output -----
                        dpg.add_text("Fullscreen Output", color=(200, 200, 200))
                        def _refresh_monitors():
                            try:
                                mons = FullscreenOutput.list_monitors()
                            except Exception as e:
                                dpg.set_value("fs_status", f"pygame error: {e}")
                                dpg.configure_item("fs_monitor_combo", items=["(none)"])
                                return
                            items = [f"{i}: {w}x{h}" for i, (w, h) in mons] or ["(none)"]
                            dpg.configure_item("fs_monitor_combo", items=items)
                            if mons:
                                cur = dpg.get_value("fs_monitor_combo")
                                if not cur or cur not in items:
                                    dpg.set_value("fs_monitor_combo", items[-1])

                        def _open_fullscreen():
                            sel = dpg.get_value("fs_monitor_combo")
                            if not sel or sel == "(none)":
                                dpg.set_value("fs_status", "no monitor selected")
                                return
                            try:
                                idx = int(sel.split(":", 1)[0])
                            except ValueError:
                                return
                            try:
                                fullscreen.open(idx, _output_size())
                                dpg.set_value("fs_status", f"open on monitor {idx} (ESC to close)")
                                dpg.set_item_label("fs_toggle_btn", "Close Fullscreen")
                            except Exception as e:
                                dpg.set_value("fs_status", f"open failed: {e}")

                        def _close_fullscreen():
                            fullscreen.close()
                            dpg.set_value("fs_status", "closed")
                            dpg.set_item_label("fs_toggle_btn", "Open Fullscreen")

                        def _toggle_fullscreen():
                            if fullscreen.is_open():
                                _close_fullscreen()
                            else:
                                _open_fullscreen()

                        dpg.add_combo(
                            items=["(none)"], default_value="(none)", tag="fs_monitor_combo",
                            label="Monitor", width=px(-80),
                        )
                        dpg.add_button(label="Refresh Monitors", callback=lambda: _refresh_monitors(), width=-1)
                        dpg.add_button(label="Open Fullscreen", tag="fs_toggle_btn", callback=lambda: _toggle_fullscreen(), width=-1)
                        add_copyable_text("closed", tag="fs_status", color=(160, 200, 160))
                        _refresh_monitors()

                        dpg.add_separator()
                        # ----- GPU Upscaler -----
                        dpg.add_text("GPU Upscaler (fullscreen + recording)", color=(200, 200, 200))

                        def _toggle_upscaler():
                            want = dpg.get_value("upscale_cb")
                            if recorder.is_recording:
                                dpg.set_value("upscale_cb", upscaler.enabled)
                                dpg.set_value("upscale_status", "stop recording first")
                                return
                            if want and not upscaler.is_loaded():
                                dpg.set_value("upscale_status", "loading model...")
                                try:
                                    upscaler.load()
                                except Exception as e:
                                    dpg.set_value("upscale_cb", False)
                                    dpg.set_value("upscale_status", f"load failed: {e}")
                                    return
                            upscaler.enabled = bool(want)
                            if fullscreen.is_open():
                                mon = fullscreen.monitor
                                fullscreen.close()
                                if mon is not None:
                                    try:
                                        fullscreen.open(mon, _output_size())
                                    except Exception as e:
                                        dpg.set_value("fs_status", f"reopen failed: {e}")
                            w, h = _output_size()
                            dpg.set_value(
                                "upscale_status",
                                f"on (output {w}x{h})" if upscaler.enabled else "off",
                            )

                        def _select_upscaler_profile(s, a):
                            if recorder.is_recording or fullscreen.is_open():
                                dpg.set_value("upscale_profile_combo", upscaler.profile)
                                dpg.set_value("upscale_status", "close fullscreen / stop recording first")
                                return
                            try:
                                upscaler.set_profile(a)
                                w, h = _output_size()
                                dpg.set_value(
                                    "upscale_status",
                                    f"profile {a}; on (output {w}x{h})" if upscaler.enabled else f"profile {a}; off",
                                )
                            except Exception as e:
                                dpg.set_value("upscale_status", f"profile change failed: {e}")

                        dpg.add_combo(
                            items=Upscaler.list_profiles(), default_value=upscaler.profile,
                            label="Model", tag="upscale_profile_combo",
                            callback=_select_upscaler_profile, width=px(-80),
                        )
                        dpg.add_checkbox(
                            label="Enable GPU Upscale", tag="upscale_cb",
                            default_value=False, callback=lambda: _toggle_upscaler(),
                        )
                        add_copyable_text("off", tag="upscale_status", color=(160, 160, 160), wrap=px(320))

                        dpg.add_separator()
                        # ----- Recording -----
                        dpg.add_text("Recording", color=(200, 200, 200))
                        def _toggle_record(s, a, u):
                            if recorder.is_recording:
                                recorder.stop()
                                dpg.set_item_label("record_btn", "Start Recording")
                            else:
                                w, h = _output_size()
                                recorder.start(
                                    include_audio=dpg.get_value("record_audio_cb"),
                                    audio_source=dpg.get_value("audio_source_combo"),
                                    width=w, height=h,
                                )
                                dpg.set_item_label("record_btn", "Stop Recording")
                        dpg.add_checkbox(label="Include audio", tag="record_audio_cb", default_value=True)
                        dpg.add_combo(items=["system", "mic"], default_value="system",
                                      label="Audio source", tag="audio_source_combo")
                        dpg.add_button(label="Start Recording", tag="record_btn", callback=_toggle_record, width=-1)
                        add_copyable_text("", tag="record_status", color=(220, 120, 120))

                        dpg.add_separator()
                        # ----- MIDI Learn -----
                        dpg.add_text("MIDI Learn", color=(200, 200, 200))
                        def _refresh_ports():
                            ports = MidiController.list_inputs()
                            if not ports:
                                ports = ["(none)"]
                            dpg.configure_item("midi_port_combo", items=ports)
                            if midi.port_name and midi.port_name in ports:
                                dpg.set_value("midi_port_combo", midi.port_name)
                            else:
                                dpg.set_value("midi_port_combo", ports[0])

                        def _connect_port(s, a):
                            if a and a != "(none)":
                                midi.open(a)
                                dpg.set_value("midi_status", f"connected: {a}")
                            else:
                                midi.close()
                                dpg.set_value("midi_status", "disconnected")

                        def _start_learn():
                            sel = dpg.get_value("midi_target_combo")
                            for tag, label, ctype, vmin, vmax in MIDI_CONTROLS:
                                if label == sel:
                                    midi.start_learn(tag, ctype, vmin, vmax)
                                    return

                        def _cancel_learn():
                            midi.cancel_learn()

                        def _clear_mapping():
                            sel = dpg.get_value("midi_target_combo")
                            for tag, label, *_ in MIDI_CONTROLS:
                                if label == sel:
                                    midi.remove_mapping(tag)
                                    return

                        dpg.add_combo(items=[], tag="midi_port_combo", label="Port", callback=_connect_port, width=px(-80))
                        dpg.add_button(label="Refresh Ports", callback=lambda: _refresh_ports(), width=-1)
                        add_copyable_text("disconnected", tag="midi_status", color=(180, 180, 180))
                        dpg.add_separator()
                        dpg.add_combo(
                            items=[label for _, label, *_ in MIDI_CONTROLS],
                            tag="midi_target_combo",
                            label="Control",
                            default_value=MIDI_CONTROLS[0][1],
                            width=px(-80),
                        )
                        with dpg.group(horizontal=True):
                            dpg.add_button(label="Listen", callback=lambda: _start_learn())
                            dpg.add_button(label="Cancel", callback=lambda: _cancel_learn())
                            dpg.add_button(label="Clear", callback=lambda: _clear_mapping())
                        add_copyable_text("", tag="midi_event", color=(200, 200, 120), wrap=px(320))

                        _refresh_ports()
                        initial_ports = [p for p in MidiController.list_inputs() if "Through" not in p]
                        if initial_ports:
                            midi.open(initial_ports[0])
                            dpg.set_value("midi_port_combo", initial_ports[0])
                            dpg.set_value("midi_status", f"connected: {initial_ports[0]}")
            with dpg.group():
                dpg.add_image("ai_tex", width=DISPLAY_W, height=DISPLAY_H)

dpg.create_viewport(title="113.Recursive AI VJ — RV6", width=px(400) + DISPLAY_W, height=DISPLAY_H + px(230))
dpg.setup_dearpygui()
dpg.show_viewport()
# A hidden window's vsync can be throttled to ~1 fps by the desktop, which would
# drag the fullscreen output and recordings down with it. The loop caps itself.
dpg.set_viewport_vsync(False)
# Pin the main window to the viewport so DPG doesn't render its own
# title bar + frame inside the OS window (the "window in a window" look).
dpg.set_primary_window("main_window", True)

# ---------------------------------------------------------------------------
# RESTORE WIDGET STATE FROM settings.json
# ---------------------------------------------------------------------------
# Tags here are restored via dpg.set_value, which does NOT fire callbacks —
# anything that's callback-driven (state dict mirrors, dreamer setters, the
# SD engine swap, audio device select) is re-synced explicitly below.
_PERSISTED_WIDGETS = (
    "strength_sl", "delta_sl", "audio_smooth_sl",
    "zoom_base_sl", "zoom_sens_sl", "rot_base_sl", "rot_sens_sl",
    "kaleido_mode_combo", "kaleido_band_combo",
    "kaleido_base_sl", "kaleido_sens_sl",
    "interval_sl", "auto_sw_cb", "shuffle_cb", "bypass_ai_cb", "fast_vae_cb",
    "detail_cb", "refresh_sl", "smooth_cb",
    "shape_cb", "shape_mode_combo", "shape_strength_sl", "shape_size_sl", "shape_glow_sl",
    "shape_react_sl", "shape_invert_cb", "shape_text_in", "shape_image_in",
    "scene_cb", "scene_mode_combo", "scene_strength_sl", "scene_speed_sl", "scene_react_sl",
    "brightness_sl", "contrast_sl", "saturation_sl", "gamma_sl",
    "deep_dream_cb", "dream_cpu_cb", "dream_model_cb", "dream_temp_sl",
    "dream_keywords_in", "record_audio_cb", "audio_source_combo",
    "upscale_profile_combo",
    "neg_prompt_in", "neg_strength_sl",
)
for _tag in _PERSISTED_WIDGETS:
    if _tag in _SAVED and dpg.does_item_exist(_tag):
        try:
            dpg.set_value(_tag, _SAVED[_tag])
        except Exception as e:
            print(f"[settings] restore {_tag}: {e}")

state["auto_switch"] = dpg.get_value("auto_sw_cb")
state["shuffle"] = dpg.get_value("shuffle_cb")
state["deep_dream"] = dpg.get_value("deep_dream_cb")
state["switch_interval"] = dpg.get_value("interval_sl")
dreamer.set_temperature(dpg.get_value("dream_temp_sl"))
dreamer.set_keywords(dpg.get_value("dream_keywords_in"))
dreamer.set_model(dpg.get_value("dream_model_cb"))
dreamer.set_cpu_only(dpg.get_value("dream_cpu_cb"))
# Mirror the side effect of _toggle_dream: setting the checkbox via
# dpg.set_value above does NOT fire its callback, so without this kick
# the dreamer never gets a request and dream_text sits at "(idle)".
if state["deep_dream"] and dreamer.latest_dream is None:
    dreamer.request_dream()

# SD engine: only swap if the saved engine differs from the startup pick and
# still exists on disk. Engines can be deleted between sessions.
_saved_engine = _SAVED.get("sd_model_combo")
if _saved_engine and _saved_engine in _engine_paths and _saved_engine != STARTUP_ENGINE_NAME:
    dpg.set_value("sd_model_combo", _saved_engine)
    _swap_sd_model(None, _saved_engine)
if (dpg.get_value("shape_cb") or dpg.get_value("scene_cb")) and not ai.control_ready:
    _load_shape_engines(dpg.get_value("sd_model_combo"))
dpg.set_value("prompt_in", state["current_p"])
update_embeds(state["current_p"])
if dpg.does_item_exist("neg_prompt_in"):
    state["neg_p"] = dpg.get_value("neg_prompt_in")
update_neg_embeds(state["neg_p"])

# Combos with dynamic item lists: only set the value if it's still in the
# current items, else fall back to whatever the refresh helper picked.
_saved_audio = _SAVED.get("audio_in_combo")
if _saved_audio and dpg.does_item_exist("audio_in_combo"):
    if _saved_audio in dpg.get_item_configuration("audio_in_combo").get("items", []):
        dpg.set_value("audio_in_combo", _saved_audio)
        _select_audio_device(None, _saved_audio)

_saved_mon = _SAVED.get("fs_monitor_combo")
if _saved_mon and dpg.does_item_exist("fs_monitor_combo"):
    if _saved_mon in dpg.get_item_configuration("fs_monitor_combo").get("items", []):
        dpg.set_value("fs_monitor_combo", _saved_mon)

# Upscaler: restore the on/off intent but actually load the model lazily,
# matching _toggle_upscaler's behavior. A load failure shouldn't block startup.
if _SAVED.get("upscale_cb"):
    try:
        upscaler.load()
        upscaler.enabled = True
        dpg.set_value("upscale_cb", True)
    except Exception as e:
        dpg.set_value("upscale_cb", False)
        print(f"[settings] upscaler load failed: {e}")


def _collect_settings() -> dict:
    out = {tag: dpg.get_value(tag) for tag in _PERSISTED_WIDGETS if dpg.does_item_exist(tag)}
    out["render_size"] = int(dpg.get_value("render_size_combo"))
    out["prompts"] = list(state["prompts"])
    out["current_p_idx"] = state["current_p_idx"]
    out["current_p"] = state["current_p"]
    for tag in ("sd_model_combo", "audio_in_combo", "fs_monitor_combo", "upscale_cb"):
        if dpg.does_item_exist(tag):
            out[tag] = dpg.get_value(tag)
    return out


_last_save = time.time()

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
# Recursive state stays on GPU between frames — only crosses to CPU for the
# UI texture upload at the bottom of the loop.
ai_tensor = torch.rand(1, 3, HEIGHT, WIDTH, device="cuda", dtype=torch.float16)
ai_rgba = np.ones((HEIGHT, WIDTH, 4), dtype=np.float32)

print("VJ SYSTEM ONLINE (RECURSIVE MODE)!", flush=True)
fps_frames = 0
fps_t0 = time.time()

# DEBUG: surface unhandled exceptions with a tagged traceback so an external
# monitor can spot them quickly. Default Python excepthook already prints to
# stderr, but the [FATAL] tag is grep-friendly.
def _debug_excepthook(exc_type, exc_value, tb):
    sys.stderr.write("\n[FATAL] unhandled exception in render thread:\n")
    traceback.print_exception(exc_type, exc_value, tb, file=sys.stderr)
    sys.stderr.flush()
sys.excepthook = _debug_excepthook

MAX_FPS = 120.0

# DearPyGui sometimes blocks in glfwWaitEvents() (it does so when it thinks the
# window is minimised) and stays there until the desktop sends an event, which
# freezes everything. Post an empty event whenever a render call takes too long.
_render_started = None


def _wake_stuck_window():
    try:
        import dearpygui._dearpygui as native
        post_event = ctypes.CDLL(native.__file__).glfwPostEmptyEvent
    except (ImportError, OSError, AttributeError) as e:
        print(f"[ui] can't guard against window stalls: {e}")
        return
    while True:
        time.sleep(0.004)
        started = _render_started
        if started is not None and time.perf_counter() - started > 0.008:
            post_event()


threading.Thread(target=_wake_stuck_window, daemon=True).start()

SMOOTH_FPS = 60.0   # how often to draw while the AI is painting
BLEND_PART = 0.5    # share of the wait spent dissolving into the new AI frame

# In-between frames run on their own GPU stream so they don't queue up behind
# the AI's work.
_draw_stream = torch.cuda.Stream()
_shown_frames = 0


def show(image, overlay=None):
    """Draw one frame everywhere: window, fullscreen output and recording.

    image is the AI picture; overlay replaces it for the preview checkboxes."""
    global _render_started, _shown_frames
    # Color decoration goes on the DISPLAY path only. The recursive ai_tensor
    # stays raw so a brightness boost doesn't compound to white in a few frames.
    display_tensor = overlay if overlay is not None else adjust_color(
        image,
        brightness=dpg.get_value("brightness_sl"),
        contrast=dpg.get_value("contrast_sl"),
        saturation=dpg.get_value("saturation_sl"),
        gamma=dpg.get_value("gamma_sl"),
    )
    # Single GPU→CPU copy per frame for the UI texture (always at native res).
    ai_rgba[:, :, :3] = display_tensor[0].permute(1, 2, 0).float().cpu().numpy()
    dpg.set_value("ai_tex", ai_rgba.ravel())

    # Downstream consumers (recorder, fullscreen) want the upscaled frame
    # when the upscaler is on, the color-adjusted native frame otherwise.
    # The DPG preview always stays at native res — no point spending GPU on
    # a higher-res preview that just gets squashed back into the UI thumbnail.
    if recorder.is_recording or fullscreen.is_open():
        if upscaler.enabled and upscaler.is_loaded():
            upscaled = upscaler.upscale(display_tensor)
            output_rgb = (
                upscaled[0].permute(1, 2, 0).float().cpu().numpy() * 255.0
            ).clip(0, 255).astype(np.uint8)
        else:
            output_rgb = (ai_rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
        if recorder.is_recording:
            recorder.write_frame(output_rgb)
        if fullscreen.is_open():
            fullscreen.update(output_rgb)

    _render_started = time.perf_counter()
    dpg.render_dearpygui_frame()
    _render_started = None
    _shown_frames += 1


def run_parts(parts, idle):
    """Run a generator of GPU work, calling idle() while the GPU is busy.
    Keeps two parts queued: enough that the GPU never waits for us, few enough
    that queueing doesn't block (it does once the GPU's queue is full)."""
    pending = []
    result, finished = None, False
    while pending or not finished:
        if not finished and len(pending) < 2:
            try:
                next(parts)
            except StopIteration as done:
                result, finished = done.value, True
            event = torch.cuda.Event()
            event.record()
            pending.append(event)
        if pending[0].query():
            pending.pop(0)
        elif finished or len(pending) >= 2:
            idle()
    return result


_last_frame_t = time.perf_counter()
last_shape_mask = older_shape_mask = None
aligned_tensor = None  # previous picture, moved to line up with ai_tensor
anchor = None          # latest fresh image, warped along with the feedback
anchor_embeds = None   # prompt it was painted for
anchor_t = 0.0
while dpg.is_dearpygui_running():
    _now = time.perf_counter()
    # Clamped so a stall (model swap, window drag) doesn't cause a visible jump.
    motion_dt = _now - _last_frame_t
    motion_step = min(2.0, motion_dt * MOTION_REF_FPS)
    _last_frame_t = _now
    ai.fast_vae = dpg.get_value("fast_vae_cb")

    if state["auto_switch"] and (time.time() - state["last_switch"] > state["switch_interval"]):
        next_prompt()

    # Deep Dream auto-promote: when active, every fresh dream becomes the
    # SD prompt. The LLM is the prompt source, so its cadence — not the
    # auto-switch interval — drives the rhythm. Without this, with
    # auto-switch off, dreams accumulate in dreamer.latest_dream without
    # ever reaching the pipeline.
    if state["deep_dream"]:
        latest = dreamer.latest_dream
        if latest and latest != state["current_p"]:
            update_embeds(latest)
            dpg.set_value("prompt_in", latest)
            dreamer.request_dream()
            state["last_switch"] = time.time()

    apply_midi_updates()

    audio.smoothing_factor = dpg.get_value("audio_smooth_sl")
    bands = audio.get_bands()

    viz_config = {
        'zoom_base':     dpg.get_value("zoom_base_sl"),
        'zoom_sens':     dpg.get_value("zoom_sens_sl"),
        'rot_base':      dpg.get_value("rot_base_sl"),
        'rot_sens':      dpg.get_value("rot_sens_sl"),
        'kaleido_mode':  dpg.get_value("kaleido_mode_combo"),
        'kaleido_band':  dpg.get_value("kaleido_band_combo"),
        'kaleido_base':  dpg.get_value("kaleido_base_sl"),
        'kaleido_sens':  dpg.get_value("kaleido_sens_sl"),
    }
    shape_mask = None
    if dpg.get_value("shape_cb") or dpg.get_value("shape_preview_cb"):
        shape_mask = shapes.render(
            dpg.get_value("shape_mode_combo"), bands, audio.get_spectrum(), audio.get_beat(),
            dt=motion_step / MOTION_REF_FPS,
            scale=dpg.get_value("shape_size_sl"),
            react=dpg.get_value("shape_react_sl"),
            text=dpg.get_value("shape_text_in"),
            image_path=dpg.get_value("shape_image_in"),
            invert=dpg.get_value("shape_invert_cb"),
        )
    shape_on = shape_mask is not None and dpg.get_value("shape_cb")
    shape_glow = dpg.get_value("shape_glow_sl")

    scene_depth = None
    scene_on = dpg.get_value("scene_cb")
    if scene_on or dpg.get_value("scene_preview_cb"):
        # The camera flies as fast as the 2D zoom would have pulled the picture.
        zoom, roll = viz.motion(bands, viz_config, motion_step)
        advance = -math.log(zoom) * ZOOM_DISTANCE * dpg.get_value("scene_speed_sl")
        scene_mode = dpg.get_value("scene_mode_combo")
        if scene_mode not in SCENE_ROLLS:
            roll = 0.0
        scene_depth = scenes.render(
            scene_mode, bands, audio.get_beat(), advance, roll, dpg.get_value("scene_react_sl"),
        )

    controls = []
    if scene_on:
        controls.append(("depth", scenes.control_image(scene_depth, shape_mask if shape_on else None), dpg.get_value("scene_strength_sl")))
    if shape_on:
        shape_strength = dpg.get_value("shape_strength_sl")
        if dpg.get_value("shape_mode_combo") == POSE_MODE:
            controls.append(("pose", shapes.pose_image, 0.5 * shape_strength))
        else:
            controls.append(("shape", shapes.control_image(shape_mask, shape_glow), shape_strength))
    ai.controls = controls

    # The picture on screen was painted around earlier shapes, not this one.
    matte = None
    if scene_on and shape_on:
        matte = scenes.matte(shape_mask if last_shape_mask is None else last_shape_mask, older_shape_mask)
    older_shape_mask, last_shape_mask = last_shape_mask, shape_mask

    def move(image, fade=True, part=1.0):
        """One AI frame's worth of camera motion, or the given part of it:
        through the 3D scene, or the 2D zoom."""
        if scene_on:
            # Two layers: the scenery flies past, the shape stays with the camera.
            scenery = image if matte is None else scenes.fill_behind(image, matte)
            moved = viz.fly(
                scenery, scene_depth / SCENE_NEAR, advance * part, roll * part,
                SCENE_HORIZON.get(scene_mode, 0.0), bands[2], motion_step * part, fade,
            )
            return moved if matte is None else torch.lerp(moved, image, matte.to(image.dtype))
        return viz.apply_feedback(image, bands, viz_config, motion_step * part, fade=fade)

    overlay = None
    if shape_mask is not None and dpg.get_value("shape_preview_cb"):
        overlay = shape_mask.expand(1, 3, -1, -1)
    if scene_depth is not None and dpg.get_value("scene_preview_cb"):
        overlay = scenes.control_image(scene_depth)

    img_tensor = move(ai_tensor)
    warped_tensor = img_tensor

    # While the AI paints the next frame, keep the camera moving through the
    # current one. At the end of the wait the picture has moved by exactly
    # move(), which is what the next AI frame was painted from, so they line up.
    smooth = dpg.get_value("smooth_cb") and not dpg.get_value("bypass_ai_cb")
    if smooth:
        # Dissolve from the previous picture, moved to where it lines up.
        dissolve_from = aligned_tensor
        current_tensor = ai_tensor
        aligned_tensor = move(ai_tensor, fade=False)
        # The kaleidoscope folds the whole picture, so part of a fold is
        # meaningless. Only dissolve then.
        glide = scene_on or viz_config['kaleido_mode'] == 'Off'
        _ready = torch.cuda.Event()
        _ready.record()
        _draw_stream.wait_event(_ready)
        _wait_expected = min(0.25, motion_dt)
        _wait_started = _next_draw = time.perf_counter()

    def draw_between():
        global _next_draw
        now = time.perf_counter()
        if not smooth or now < _next_draw:
            time.sleep(0.0005)
            return
        _next_draw = max(_next_draw + 1.0 / SMOOTH_FPS, now)
        part = min(1.0, (now - _wait_started) / max(_wait_expected, 1e-3))
        with torch.cuda.stream(_draw_stream):
            picture = current_tensor
            if part < BLEND_PART and dissolve_from is not None:
                picture = torch.lerp(dissolve_from, picture, part / BLEND_PART)
            show(move(picture, fade=False, part=part) if glide else picture, overlay)

    if dpg.get_value("bypass_ai_cb"):
        ai_tensor = img_tensor
    else:
        strength = dpg.get_value("strength_sl")
        delta    = dpg.get_value("delta_sl")
        neg_strength = dpg.get_value("neg_strength_sl")

        # Scene refresh: the feedback loop slowly dissolves the subject into
        # streaks, so keep mixing in a little of a freshly painted image.
        refresh = dpg.get_value("refresh_sl")
        if refresh > 0.0:
            if anchor is not None:
                anchor = move(anchor, fade=False)
            if (anchor is None or anchor_embeds is not state["embeds"]
                    or _now - anchor_t > REFRESH_INTERVAL_S):
                fresh = run_parts(
                    ai.refresh_parts(state["embeds"], state["neg_embeds"], neg_strength), draw_between,
                )
                if fresh is not None:
                    anchor, anchor_embeds, anchor_t = fresh, state["embeds"], _now
            # Don't pull toward the previous prompt while the new one is painted.
            if anchor is not None and anchor_embeds is state["embeds"]:
                frames = motion_step * REFRESH_REF_FPS / MOTION_REF_FPS
                img_tensor = torch.lerp(img_tensor, anchor, 1.0 - (1.0 - refresh) ** frames)
        else:
            anchor = None

        hint = None
        if any(scale > 0 for _, _, scale in controls):
            hint = shapes.light(img_tensor, shape_mask, shape_glow) if shape_on else img_tensor

        painted = run_parts(ai.step_parts(
            img_tensor, state["embeds"], strength, delta,
            neg_embeds=state["neg_embeds"], neg_strength=neg_strength,
            detail=dpg.get_value("detail_cb"),
            hint=hint,
        ), draw_between)
        if painted is img_tensor:
            # The AI is busy loading a model. Hold the last picture: moving it
            # without repainting would smear it to nothing within a second.
            smooth = False
        else:
            ai_tensor = painted

    # With smooth motion the new frame dissolves in during the next wait.
    if not smooth:
        aligned_tensor = None
        show(ai_tensor, overlay)
    _spare = 1.0 / MAX_FPS - (time.perf_counter() - _now)
    if _spare > 0:
        time.sleep(_spare)

    # Cheap (<1 ms JSON dump of a small dict) but no need to do it every
    # frame — once every 10 s caps disk wear and still bounds crash loss.
    if time.time() - _last_save > 10.0:
        settings_io.save(_collect_settings())
        _last_save = time.time()

    fps_frames += 1
    if fps_frames >= 30:
        now = time.time()
        fps = fps_frames / max(now - fps_t0, 1e-6)
        shown_fps = _shown_frames / max(now - fps_t0, 1e-6)
        _shown_frames = 0
        ai_diff = (warped_tensor - ai_tensor).abs().mean().item()
        b, m, h = bands
        zoom_live = dpg.get_value("zoom_base_sl") - (b * 0.25 * dpg.get_value("zoom_sens_sl"))
        rot_live  = dpg.get_value("rot_base_sl")  + (m * 0.15 * dpg.get_value("rot_sens_sl"))
        line = (
            f"{fps:.1f} fps | shown {shown_fps:.0f} | bass {b:.2f} mid {m:.2f} hi {h:.2f} "
            f"| zoom {zoom_live:.3f} rot {rot_live:+.3f} "
            f"| ai_diff {ai_diff:.4f}"
        )
        dpg.set_viewport_title(line)
        print(line, flush=True)
        fps_frames = 0
        fps_t0 = now

        if dpg.does_item_exist("dream_status"):
            if dreamer.error:
                dpg.set_value("dream_status", f"⚠ {dreamer.error}")
            elif dreamer.is_dreaming:
                dpg.set_value("dream_status", "dreaming…")
            else:
                dpg.set_value("dream_status", "")

        # Show the latest dream as soon as it's produced, not when it's
        # eventually consumed by next_prompt — otherwise with auto-switch
        # off the panel sits at "(idle)" even though a dream is ready.
        if dpg.does_item_exist("dream_text"):
            latest = dreamer.latest_dream
            if latest and dpg.get_value("dream_text") != latest:
                dpg.set_value("dream_text", latest)

        if dpg.does_item_exist("record_status"):
            if recorder.is_recording:
                dpg.set_value("record_status", f"REC ● {int(recorder.elapsed())}s")
            else:
                dpg.set_value("record_status", recorder.last_message)

        if dpg.does_item_exist("fs_toggle_btn"):
            expected_label = "Close Fullscreen" if fullscreen.is_open() else "Open Fullscreen"
            if dpg.get_item_label("fs_toggle_btn") != expected_label:
                dpg.set_item_label("fs_toggle_btn", expected_label)
                dpg.set_value(
                    "fs_status",
                    "open" if fullscreen.is_open() else "closed (ESC pressed)",
                )

        if dpg.does_item_exist("midi_event"):
            if midi.is_learning():
                dpg.set_value("midi_event", f"learning {midi.learn_target_tag()} — touch a MIDI control")
            else:
                dpg.set_value("midi_event", midi.last_event)

settings_io.save(_collect_settings())
if recorder.is_recording:
    recorder.stop()
audio.close()
dreamer.shutdown()
midi.close()
fullscreen.close()
# Not dpg.destroy_context(): it holds the GIL while joining DearPyGui's callback
# thread, so quitting during a model load deadlocks. A normal interpreter exit
# can hit the same thing. Everything is saved and closed, so just leave.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
