"""3D scenes that move with the music, drawn as depth for the depth ControlNet.

Every scene returns inverse depth: 1 is right at the camera, 0 is infinitely far.
That is what the ControlNet expects, and it lets the feedback warp move each
pixel by the right amount as the camera flies (see Visualizer.apply_feedback).
"""

import math

import torch
import torch.nn.functional as F

MODES = ("Tunnel", "Corridor", "City street", "Landscape")

NEAR = 0.55        # distance that maps to inverse depth 1
SLICES = 112       # depth steps for the height-map scenes
FAR = 40.0
HORIZON = {"City street": 0.06, "Landscape": -0.05}  # vanishing point, screen y
ROLLS = ("Tunnel", "Corridor")  # scenes that can spin; the others stay upright
# Distance at which a point moves exactly as fast as the 2D zoom would move it.
ZOOM_DISTANCE = 2.5


def _noise(x, z):
    """Smooth, endless pseudo-terrain in about [0, 1]."""
    return 0.5 + 0.25 * (
        torch.sin(x * 0.9 + 1.3 * torch.sin(z * 0.37))
        + 0.6 * torch.sin(z * 1.1 + 1.7 * torch.sin(x * 0.53))
        + 0.4 * torch.sin(x * 2.3 + z * 1.9)
    )


def _hash(a, b):
    """Repeatable random value in [0, 1) per integer cell."""
    v = torch.sin(a * 127.1 + b * 311.7) * 43758.5453
    return v - v.floor()


class Scenes:
    def __init__(self, size: int, device="cuda"):
        self.size = size
        axis = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2 - 1
        self.Y, self.X = torch.meshgrid(axis, axis, indexing="ij")
        self.axis = axis
        # Evenly spaced on screen rather than in the world, so near and far
        # get the same detail.
        self.inv_z = torch.linspace(1.0 / NEAR, 1.0 / FAR, SLICES, device=device)
        self.travel = 0.0
        self.roll = 0.0

    def render(self, mode, bands, beat, advance, roll=0.0, react=1.0):
        """Returns (1, 1, S, S) inverse depth in [0, 1].

        advance is how far the camera moves this frame, in world units."""
        bass, mids, highs = (min(1.2, b) * react for b in bands)
        pulse = math.exp(-beat[1] * 5.0) * react
        # Wrapped for float precision, hours apart at normal speed.
        self.travel = (self.travel + advance) % 65536.0
        self.roll = 0.0 if mode not in ROLLS else (self.roll + roll) % (2 * math.pi)
        if mode == "Tunnel":
            inv = self._tunnel(bass, mids, highs, pulse)
        elif mode == "Corridor":
            inv = self._corridor(bass, pulse)
        elif mode == "City street":
            inv = self._heightmap(self._city, 0.75, HORIZON[mode], bass, pulse)
        else:
            inv = self._heightmap(self._land, 1.5, HORIZON[mode], bass, pulse)
        return (inv * NEAR).clamp(0, 1)[None, None]

    def _rolled(self):
        c, s = math.cos(self.roll), math.sin(self.roll)
        return self.X * c - self.Y * s, self.X * s + self.Y * c

    def _ribs(self, inv, period, width):
        """1 on ribs spaced along the direction of travel, 0 between them."""
        z = 1.0 / inv.clamp(min=1.0 / FAR) + self.travel
        d = ((z / period) % 1.0 - 0.5).abs() * 2.0
        # Fade ribs out before they get thinner than a few pixels.
        fade = (inv * 3.0 - 0.25).clamp(0, 1)
        return ((d - (1.0 - width)) * 14.0 + 0.5).clamp(0, 1) * fade

    def _tunnel(self, bass, mids, highs, pulse):
        x, y = self._rolled()
        r = torch.sqrt(x * x + y * y)
        ang = torch.atan2(y, x)
        radius = 1.0 + 0.12 * bass
        # Lobes that grow with the mids turn the pipe into a flower-like cave.
        wall = radius * (1.0 + (0.05 + 0.10 * mids) * torch.cos(ang * 6.0))
        inv = r / wall
        rib = self._ribs(inv, 1.6, 0.22)
        return inv * (1.0 + rib * (0.22 + 0.25 * pulse))

    def _corridor(self, bass, pulse):
        x, y = self._rolled()
        w, h = 1.0 + 0.10 * bass, 0.72
        inv = torch.maximum(x.abs() / w, y.abs() / h)
        # Frames across the walls and ceiling, not the floor.
        rib = self._ribs(inv, 2.0, 0.24) * ((y / h) < x.abs() / w + 0.02)
        return inv * (1.0 + rib * (0.28 + 0.22 * pulse))

    def _heightmap(self, height, eye, horizon, bass, pulse):
        """Column renderer: for each slice of distance, find how high the
        ground reaches on screen, and keep the nearest slice that covers a pixel."""
        inv = self.inv_z[:, None]                       # (N, 1)
        z = 1.0 / inv
        ground = height(self.axis[None] * z, z + self.travel, z, bass, pulse)  # (N, S)
        top = (eye - ground) * inv + horizon            # screen y, down is +
        # Soft edge a pixel wide, so silhouettes don't shimmer.
        cover = ((self.axis[None, :, None] - top[:, None, :]) * self.size / 2 + 0.5).clamp(0, 1)
        return (cover * inv[:, :, None]).amax(dim=0)

    @staticmethod
    def _city(x, z, dist, bass, pulse):
        block = 2.2
        cell = (z / block).floor()
        side = torch.sign(x)
        rnd = _hash(cell, side)
        # Buildings step back from the road by different amounts.
        front = 0.95 + 0.5 * _hash(cell + 17.0, side)
        gap = ((z / block) - cell) < 0.86
        tall = (1.4 + 3.6 * rnd) * (1.0 + 0.10 * bass + 0.18 * pulse * (rnd > 0.5))
        second = x.abs() > front + 1.6
        building = torch.where(second, 3.0 + 4.0 * _hash(cell + 5.0, side + 3.0), tall)
        solid = (x.abs() > front) & (gap | second)
        return torch.where(solid, building, torch.zeros_like(x))

    @staticmethod
    def _land(x, z, dist, bass, pulse):
        # A valley: flat where the camera flies, mountains to the sides.
        valley = ((x.abs() - 0.7) / 4.0).clamp(0, 1)
        hills = _noise(x * 0.8, z * 0.8) * (3.6 + 0.8 * bass)
        ripple = 0.10 * pulse * torch.sin(dist * 3.0)
        return valley * hills + 0.18 * _noise(x * 2.0, z * 2.0) + ripple

    @staticmethod
    def matte(mask, older=None):
        """Soft cut-out around a shape, a little wider than the shape itself
        because the AI paints clothes and hair outside it."""
        if older is not None:
            mask = torch.maximum(mask, older)
        small = F.max_pool2d(F.max_pool2d(mask.float(), 8), 5, stride=1, padding=2)
        small = F.avg_pool2d(small, 3, stride=1, padding=1, count_include_pad=False)
        return F.interpolate(small, size=mask.shape[-2:], mode="bilinear", align_corners=False)

    @staticmethod
    def fill_behind(image, matte):
        """Paint over what the matte covers with colours from around it, so the
        scenery can move without dragging pieces of the shape along."""
        keep = 1.0 - matte
        levels = [(image.float() * keep, keep)]
        while levels[-1][1].shape[-1] > 4:
            levels.append(tuple(F.avg_pool2d(t, 2) for t in levels[-1]))
        color, weight = levels[-1]
        filled = color / weight.clamp(min=1e-3)
        for color, weight in reversed(levels[:-1]):
            coarse = F.interpolate(filled, size=color.shape[-2:], mode="bilinear", align_corners=False)
            # Where a level saw enough of the real picture, use that.
            sure = (weight * 2.0).clamp(0, 1)
            filled = torch.lerp(coarse, color / weight.clamp(min=1e-3), sure)
        return torch.lerp(filled, image.float(), keep).to(image.dtype)

    @staticmethod
    def control_image(inverse_depth, shape_mask=None):
        """Scene → ControlNet input. A shape is added as an object standing
        close to the camera, so the AI builds it into the scene."""
        # A light blur hides the distance steps on walls seen edge-on.
        soft = F.avg_pool2d(inverse_depth, 3, stride=1, padding=1, count_include_pad=False)
        # Square root lifts the distance, which would otherwise be all black.
        image = soft.sqrt().half()
        if shape_mask is not None:
            image = torch.lerp(image, torch.full_like(image, 0.92), shape_mask)
        return image.expand(1, 3, -1, -1)
