"""Music-driven shapes for the ControlNet to paint the scene onto.

Everything is drawn on the GPU as a mask: 1 inside the shape, 0 outside.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

MODES = ("Blobs", "Spectrum ring", "Bars", "Dancer", "Logo / text")

_FONTS = (
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _font(size: int):
    path = next((p for p in _FONTS if os.path.exists(p)), None)
    if path is None:
        return ImageFont.load_default(size)
    font = ImageFont.truetype(path, size)
    try:
        font.set_variation_by_axes(
            [900 if a["name"] in (b"Weight", "Weight") else a["default"]
             for a in font.get_variation_axes()]
        )
    except Exception:
        pass  # not a variable font
    return font


class Shapes:
    def __init__(self, size: int, device="cuda"):
        self.size = size
        self.device = device
        axis = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2 - 1
        self.Y, self.X = torch.meshgrid(axis, axis, indexing="ij")
        self.R = torch.sqrt(self.X ** 2 + self.Y ** 2)
        # 0 at the top, 1 at the bottom, mirrored left/right.
        self.A = torch.atan2(self.X.abs(), -self.Y) / math.pi
        self.phase = 0.0       # advances with the music, so motion follows it
        self._logo_key = None
        self._logo = None

    def render(self, mode, bands, spectrum, beat, dt, scale=1.0, react=1.0,
               text="", image_path="", invert=False):
        """Returns a (1, 1, S, S) float16 mask in [0, 1].

        beat is (count, seconds since). dt is the frame time in seconds."""
        bass, mids, highs = (min(1.2, b) * react for b in bands)
        count, since = beat
        pulse = math.exp(-since * 6.0) * react  # 1 on the beat, gone in ~0.4 s
        self.phase += dt * (0.5 + 1.6 * mids + 1.2 * pulse)

        if mode == "Blobs":
            mask = self._blobs(bass, highs, pulse, scale)
        elif mode == "Spectrum ring":
            mask = self._ring(spectrum, bass, react, scale)
        elif mode == "Bars":
            mask = self._bars(spectrum, react, scale)
        elif mode == "Dancer":
            mask = self._dancer(bass, mids, highs, pulse, count, scale)
        else:
            mask = self._logo_mask(text, image_path, bass, pulse, scale)

        mask = mask.clamp(0, 1)
        if invert:
            mask = 1.0 - mask
        return mask.half()[None, None]

    @staticmethod
    def control_image(mask, glow):
        """Mask → ControlNet input. The model reads grey as "no opinion" and
        black as "dark here", so low glow leaves the surroundings free and the
        shape hides in the scenery; from 0.25 up it's a light on a dark stage."""
        background = 0.5 * (1.0 - min(1.0, glow / 0.25))
        return (background + (1.0 - background) * mask).expand(1, 3, -1, -1)

    @staticmethod
    def light(image, mask, glow, step=1.0):
        """Pull the frame's brightness toward the shape before the AI repaints
        it. Applied every frame, so the lit side settles around 0.6 rather than
        blowing out to white. step is the frame time relative to 33 fps."""
        if glow <= 0.0:
            return image
        lit = 0.14 + 0.77 * image  # mostly scaling, so colours survive
        dim = 0.35 * image
        return torch.lerp(image, torch.lerp(dim, lit, mask), 1.0 - (1.0 - min(glow, 0.95)) ** step)

    def _edge(self, sdf):
        """Signed distance (negative inside) → antialiased 0..1 mask."""
        return (0.5 - sdf * self.size / 4).clamp(0, 1)

    def _blobs(self, bass, highs, pulse, scale):
        # Metaballs: fields add up, so blobs stretch and merge as they pass.
        field = torch.zeros_like(self.X)
        for i in range(6):
            a = self.phase * (0.7 + 0.13 * i) + i * 2.4
            orbit = (0.25 + 0.09 * i) * (1.0 + 0.35 * pulse) * scale
            x = math.cos(a) * orbit
            y = math.sin(a * 1.3 + i) * orbit
            r = (0.15 + 0.03 * (i % 3) + (0.10 * bass if i % 2 else 0.12 * highs)) * scale
            field += r * r / ((self.X - x) ** 2 + (self.Y - y) ** 2 + 1e-3)
        # Bright rim, darker core: reads as liquid and leaves the AI room to
        # paint inside instead of filling a flat patch.
        core = ((field - 1.0) / 1.6).clamp(0, 1)
        return ((field - 1.0) * 6.0 + 0.5).clamp(0, 1) * (1.0 - 0.65 * core)

    def _levels(self, position, spectrum):
        """Sample the spectrum at positions in [0, 1], smoothly interpolated."""
        s = torch.as_tensor(np.asarray(spectrum), device=self.device, dtype=torch.float32)
        p = position.clamp(0, 1) * (len(s) - 1)
        lo = p.floor().long()
        return torch.lerp(s[lo], s[(lo + 1).clamp(max=len(s) - 1)], p - lo)

    def _ring(self, spectrum, bass, react, scale):
        inner = (0.30 + 0.10 * bass) * scale
        outer = inner + (0.08 + 0.45 * react * self._levels(self.A, spectrum)) * scale
        return self._edge(torch.maximum(self.R - outer, inner - self.R))

    def _bars(self, spectrum, react, scale):
        n = 12
        pos = (self.X * 0.5 + 0.5) * n
        idx = pos.floor().clamp(0, n - 1)
        height = (0.06 + 0.75 * react * self._levels(idx / (n - 1), spectrum)) * scale
        across = ((pos - idx) - 0.5).abs() * 2 / n - 0.7 / n
        return self._edge(torch.maximum(across, self.Y.abs() - height))

    def _capsule(self, a, b, r):
        ax, ay = a
        dx, dy = b[0] - ax, b[1] - ay
        px, py = self.X - ax, self.Y - ay
        t = ((px * dx + py * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0, 1)
        return torch.sqrt((px - t * dx) ** 2 + (py - t * dy) ** 2) - r

    def _dancer(self, bass, mids, highs, pulse, count, scale):
        """Silhouette built from limbs. Hips and knees drop on the beat, the
        lead side swaps every beat, arms lift with the mids and highs."""
        s = scale
        p = self.phase * 2.2
        # Ease the weight shift across so it doesn't snap on the beat.
        side = 1.0 if count % 2 else -1.0
        lean = side * (1.0 - 2.0 * min(1.0, max(0.0, pulse)))

        def at(origin, angle, length):
            # Angle 0 points down, positive swings right.
            return (origin[0] + math.sin(angle) * length * s,
                    origin[1] + math.cos(angle) * length * s)

        hip = ((0.10 * lean + 0.03 * math.sin(p)) * s, (0.10 + 0.09 * pulse) * s)
        neck = at(hip, math.pi + 0.14 * lean, 0.46)
        head = at(neck, math.pi - 0.18 * lean, 0.17)
        parts = [
            (self._capsule(hip, neck, 0.105 * s)),
            (self._capsule(head, head, 0.115 * s)),
        ]
        for sgn in (-1.0, 1.0):
            shoulder = (neck[0] + sgn * 0.13 * s, neck[1] + 0.05 * s)
            lift = 0.9 + 1.1 * min(1.0, mids) + 0.5 * math.sin(p + sgn * 1.3)
            elbow = at(shoulder, sgn * lift, 0.25)
            hand = at(elbow, sgn * (lift + 0.8 + 0.7 * min(1.0, highs) * math.sin(p * 1.7 + sgn)), 0.25)
            parts += [self._capsule(shoulder, elbow, 0.052 * s), self._capsule(elbow, hand, 0.042 * s)]

            hip_joint = (hip[0] + sgn * 0.075 * s, hip[1] + 0.03 * s)
            bend = 0.25 + 0.55 * pulse + 0.15 * min(1.0, bass) + 0.12 * (1.0 + sgn * lean)
            knee = at(hip_joint, sgn * bend, 0.34)
            foot = at(knee, sgn * (bend * -0.45), 0.36)
            parts += [self._capsule(hip_joint, knee, 0.075 * s), self._capsule(knee, foot, 0.055 * s)]
        return self._edge(torch.stack(parts).amin(dim=0))

    def _logo_mask(self, text, image_path, bass, pulse, scale):
        key = (text, image_path)
        if key != self._logo_key:
            self._logo_key = key
            self._logo = self._load_logo(text, image_path)
        zoom = 1.0 / max(0.05, scale * (0.8 + 0.12 * bass + 0.10 * pulse))
        tilt = 0.05 * math.sin(self.phase)
        c, s = math.cos(tilt) * zoom, math.sin(tilt) * zoom
        grid = torch.stack((self.X * c - self.Y * s, self.X * s + self.Y * c), dim=-1)
        return F.grid_sample(
            self._logo, grid.unsqueeze(0), mode="bilinear",
            padding_mode="zeros", align_corners=False,
        )[0, 0]

    def _load_logo(self, text, image_path):
        n = 1024
        canvas = Image.new("L", (n, n), 0)
        if image_path:
            try:
                img = Image.open(os.path.expanduser(image_path)).convert("RGBA")
                alpha = img.getchannel("A")
                # Transparent logos use their outline, opaque ones brightness.
                art = alpha if alpha.getextrema()[0] < 250 else img.convert("L")
                art.thumbnail((int(n * 0.9), int(n * 0.9)))
                canvas.paste(art, ((n - art.width) // 2, (n - art.height) // 2))
                return self._to_tensor(canvas)
            except Exception as e:
                print(f"[shapes] can't load {image_path}: {e}")
        text = text.strip().replace("\\n", "\n")
        if text:
            draw = ImageDraw.Draw(canvas)
            box = draw.multiline_textbbox((0, 0), text, font=_font(200), align="center")
            fit = min(n * 0.92 / max(1, box[2] - box[0]), n * 0.9 / max(1, box[3] - box[1]))
            draw.multiline_text(
                (n / 2, n / 2), text, fill=255, anchor="mm", align="center",
                font=_font(max(12, int(200 * fit))),
            )
        return self._to_tensor(canvas)

    def _to_tensor(self, img):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr.copy()).to(self.device)[None, None]
