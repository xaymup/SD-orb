"""Match the UI to the desktop's display scale.

DearPyGui is an X11 app with no DPI handling. On a scaled Wayland desktop the
compositor has X11 apps draw at an integer multiple (published as Xft.dpi) and
shrinks the result, so an app that ignores it ends up tiny and blurry.

Override with SDORB_UI_SCALE=1.5 python main.py.
"""

import ctypes
import os
import subprocess

import dearpygui.dearpygui as dpg

BASE_FONT_PX = 15

_FONT_CANDIDATES = (
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def detect_scale() -> float:
    override = os.environ.get("SDORB_UI_SCALE")
    try:
        if override:
            return max(0.5, min(4.0, float(override)))
        res = subprocess.run(
            ["xrdb", "-query"], capture_output=True, text=True, timeout=3,
        ).stdout
        for line in res.splitlines():
            if line.lower().startswith("xft.dpi:"):
                return max(1.0, min(4.0, float(line.split(":")[1]) / 96.0))
    except Exception as e:
        print(f"[ui] scale detection failed, using 1.0: {e}")
    return 1.0


def screen_height() -> int | None:
    """Height of the X screen in the same pixels DearPyGui draws in."""
    try:
        x = ctypes.CDLL("libX11.so.6")
        x.XOpenDisplay.restype = ctypes.c_void_p
        x.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x.XDefaultScreen.argtypes = [ctypes.c_void_p]
        x.XCloseDisplay.argtypes = [ctypes.c_void_p]
        d = x.XOpenDisplay(None)
        if not d:
            return None
        try:
            return x.XDisplayHeight(d, x.XDefaultScreen(d))
        finally:
            x.XCloseDisplay(d)
    except Exception:
        return None


def apply(scale: float) -> None:
    """Bind a font rasterized at the target size, plus matching spacing.
    Call after dpg.create_context()."""
    path = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
    if path:
        with dpg.font_registry():
            font = dpg.add_font(path, round(BASE_FONT_PX * scale))
        dpg.bind_font(font)
    else:
        dpg.set_global_font_scale(scale)

    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            for var, *vals in (
                (dpg.mvStyleVar_WindowPadding, 8, 8),
                (dpg.mvStyleVar_FramePadding, 4, 3),
                (dpg.mvStyleVar_ItemSpacing, 8, 4),
                (dpg.mvStyleVar_ItemInnerSpacing, 4, 4),
                (dpg.mvStyleVar_CellPadding, 4, 2),
                (dpg.mvStyleVar_ScrollbarSize, 14),
                (dpg.mvStyleVar_GrabMinSize, 10),
            ):
                dpg.add_theme_style(
                    var, *(v * scale for v in vals), category=dpg.mvThemeCat_Core,
                )
    dpg.bind_theme(theme)
