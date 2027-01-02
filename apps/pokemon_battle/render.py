"""Battle snapshot -> battle-screen image: the "screenshot" a model sees when prompted.

Laid out like the Gen 3 battle screen: the foe's info box top-left and its Pokémon top-right,
yours bottom-left with its info box on the right, and the move menu below. Pokémon are drawn as
discs in their type colours with the species name (no game sprites, so the images are ours to
publish), and the move menu shows type, PP and greys out moves that can't be used. After a faint,
the menu becomes the party list.

The image complements the action log rather than replacing it: at 224x224 a vision encoder can
read the colours, HP bars and layout but not reliably small text, so the exact options stay in
the text prompt.
"""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TYPE_COLORS = {
    "Normal": (168, 167, 122), "Fire": (238, 129, 48), "Water": (99, 144, 240),
    "Electric": (247, 208, 44), "Grass": (122, 199, 76), "Ice": (150, 217, 214),
    "Fighting": (194, 46, 40), "Poison": (163, 62, 161), "Ground": (226, 191, 101),
    "Flying": (169, 143, 243), "Psychic": (249, 85, 135), "Bug": (166, 185, 26),
    "Rock": (182, 161, 54), "Ghost": (115, 87, 151), "Dragon": (111, 53, 252),
    "Dark": (112, 87, 70), "Steel": (183, 183, 206), "???": (104, 160, 144),
}  # fmt: skip
STATUS_COLORS = {"par": (216, 180, 0), "brn": (230, 90, 40), "psn": (160, 64, 160),
                 "tox": (120, 30, 120), "slp": (140, 140, 140), "frz": (90, 180, 220)}  # fmt: skip
_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial.ttf",
)
BASE = 224  # layout units; everything scales with the output size


def _font(px: int) -> ImageFont.ImageFont:
    for p in _FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, px)
    return ImageFont.load_default(size=px)


def _hp_color(frac: float) -> tuple[int, int, int]:
    return (64, 200, 72) if frac > 0.5 else (240, 200, 40) if frac > 0.2 else (230, 60, 50)


class BattleRenderer:
    """``render(snapshot) -> uint8 (size, size, 3)``."""

    def __init__(self, size: int = 224) -> None:
        self.size = size
        self.s = size / BASE
        self.f_small, self.f_med, self.f_big = (_font(round(px * self.s)) for px in (8, 10, 12))

    def _xy(self, *v: float) -> list[float]:
        return [x * self.s for x in v]

    def render(self, snap: dict[str, Any]) -> np.ndarray:
        img = Image.new("RGB", (self.size, self.size), (232, 240, 248))
        d = ImageDraw.Draw(img)
        self._scene(d, snap)
        if snap.get("foe"):
            self._mon(d, snap["foe"], center=(168, 52), radius=24)
            self._info_box(d, snap["foe"], (6, 8, 116, 44), own=False, snap=snap)
        if snap.get("me") and not snap["me"]["fainted"]:
            self._mon(d, snap["me"], center=(56, 112), radius=30)
        if snap.get("me"):
            self._info_box(d, snap["me"], (108, 86, 218, 136), own=True, snap=snap)
        if snap.get("force_switch"):
            self._party_menu(d, snap)
        else:
            self._move_menu(d, snap)
        return np.asarray(img)

    __call__ = render

    # ------------------------------------------------------------------ pieces

    def _scene(self, d: ImageDraw.ImageDraw, snap: dict[str, Any]) -> None:
        weather = snap.get("weather") or []
        if weather:
            tint = {"raindance": (170, 190, 230), "sunnyday": (250, 225, 160),
                    "sandstorm": (220, 200, 150), "hail": (220, 235, 245)}  # fmt: skip
            d.rectangle(self._xy(0, 0, BASE, 148), fill=tint.get(weather[0], (232, 240, 248)))
            d.text(self._xy(120, 136), weather[0], fill=(60, 60, 60), font=self.f_small)
        d.ellipse(self._xy(126, 62, 210, 84), fill=(170, 200, 130))  # foe platform
        d.ellipse(self._xy(8, 128, 110, 152), fill=(160, 190, 120))  # own platform

    def _mon(self, d: ImageDraw.ImageDraw, mon: dict[str, Any], center, radius) -> None:
        types = mon.get("types") or ["???"]
        cx, cy = center
        outer = TYPE_COLORS.get(types[-1], TYPE_COLORS["???"])
        inner = TYPE_COLORS.get(types[0], TYPE_COLORS["???"])
        d.ellipse(self._xy(cx - radius, cy - radius, cx + radius, cy + radius), fill=outer,
                  outline=(40, 40, 40), width=max(1, round(self.s)))  # fmt: skip
        r2 = radius * 0.62
        d.ellipse(self._xy(cx - r2, cy - r2, cx + r2, cy + r2), fill=inner)
        name = mon["species"][:8].title()
        w = d.textlength(name, font=self.f_small)
        d.text((cx * self.s - w / 2, (cy - 5) * self.s), name, fill=(20, 20, 20), font=self.f_small)

    def _info_box(self, d, mon, box, own: bool, snap) -> None:
        x0, y0, x1, y1 = box
        d.rounded_rectangle(self._xy(*box), radius=4 * self.s, fill=(248, 248, 232),
                            outline=(60, 60, 60), width=max(1, round(self.s)))  # fmt: skip
        d.text(self._xy(x0 + 4, y0 + 3), mon["species"][:11].title(), fill=(20, 20, 20),
               font=self.f_med)  # fmt: skip
        d.text(self._xy(x1 - 30, y0 + 3), f"Lv{mon['level']}", fill=(20, 20, 20),
               font=self.f_med)  # fmt: skip
        frac = max(0.0, min(1.0, mon["hp_fraction"]))
        bx0, by0, bx1, by1 = x0 + 22, y0 + 18, x1 - 6, y0 + 24
        d.text(self._xy(x0 + 4, y0 + 15), "HP", fill=(200, 120, 0), font=self.f_small)
        d.rectangle(self._xy(bx0, by0, bx1, by1), fill=(80, 80, 80))
        d.rectangle(self._xy(bx0, by0, bx0 + (bx1 - bx0) * frac, by1), fill=_hp_color(frac))
        if mon.get("status"):
            st = mon["status"]
            d.rounded_rectangle(self._xy(x0 + 4, y1 - 13, x0 + 26, y1 - 3), radius=2 * self.s,
                                fill=STATUS_COLORS.get(st, (120, 120, 120)))  # fmt: skip
            d.text(self._xy(x0 + 6, y1 - 13), st.upper(), fill=(255, 255, 255), font=self.f_small)
        if own and mon.get("max_hp"):
            d.text(self._xy(x1 - 52, y0 + 27), f"{max(mon['hp'], 0)}/{mon['max_hp']}",
                   fill=(20, 20, 20), font=self.f_med)  # fmt: skip
        # Party balls: own team below the own box, foe's seen/fainted inside the foe box.
        if own:
            for i, t in enumerate(snap.get("team", [])[:6]):
                cx = x0 + 34 + i * 12
                color = (120, 120, 120) if t["fainted"] else (220, 50, 50)
                d.ellipse(self._xy(cx, y1 + 3, cx + 8, y1 + 11), fill=color, outline=(40, 40, 40))
        else:
            for i in range(snap.get("foe_seen", 0)):
                cx = x0 + 34 + i * 10
                color = (120, 120, 120) if i < snap.get("foe_fainted", 0) else (220, 50, 50)
                d.ellipse(self._xy(cx, y1 - 11, cx + 7, y1 - 4), fill=color)

    def _move_menu(self, d, snap) -> None:
        d.rectangle(self._xy(0, 156, BASE, BASE), fill=(56, 56, 72))
        moves = snap.get("moves", [])
        for i in range(4):
            col, row = i % 2, i // 2
            x0, y0 = 4 + col * 110, 160 + row * 32
            box = (x0, y0, x0 + 106, y0 + 29)
            if i >= len(moves):
                d.rounded_rectangle(self._xy(*box), radius=3 * self.s, fill=(80, 80, 92))
                continue
            m = moves[i]
            color = TYPE_COLORS.get(m["type"], TYPE_COLORS["???"])
            fill = (240, 240, 240) if m["legal"] else (150, 150, 150)
            d.rounded_rectangle(self._xy(*box), radius=3 * self.s, fill=fill)
            d.rectangle(self._xy(x0, y0, x0 + 6, y0 + 29), fill=color)
            d.text(self._xy(x0 + 9, y0 + 2), m["name"][:14], fill=(20, 20, 20), font=self.f_med)
            d.text(self._xy(x0 + 9, y0 + 16), m["type"].upper(), fill=color, font=self.f_small)
            pp = f"PP {m['pp']}/{m['max_pp']}"
            w = d.textlength(pp, font=self.f_small)
            d.text(((x0 + 103) * self.s - w, (y0 + 16) * self.s), pp, fill=(40, 40, 40),
                   font=self.f_small)  # fmt: skip
            eff = m.get("effectiveness")
            if eff is not None and eff != 1:
                mark = {0: "x0", 0.25: "--", 0.5: "-", 2: "+", 4: "++"}.get(eff, f"x{eff:g}")
                w = d.textlength(mark, font=self.f_med)
                color = (200, 40, 40) if eff > 1 else (60, 60, 160)
                d.text(((x0 + 103) * self.s - w, (y0 + 2) * self.s), mark, fill=color,
                       font=self.f_med)  # fmt: skip

    def _party_menu(self, d, snap) -> None:
        d.rectangle(self._xy(0, 150, BASE, BASE), fill=(56, 72, 56))
        d.text(self._xy(6, 151), "Choose a Pokemon:", fill=(255, 255, 255), font=self.f_small)
        for i, t in enumerate(snap.get("team", [])[:6]):
            col, row = i % 2, i // 2
            x0, y0 = 4 + col * 110, 162 + row * 20
            fill = (240, 240, 240) if t["legal"] else (130, 130, 130)
            d.rounded_rectangle(self._xy(x0, y0, x0 + 106, y0 + 18), radius=3 * self.s, fill=fill)
            d.text(self._xy(x0 + 4, y0 + 3), t["species"][:10].title(), fill=(20, 20, 20),
                   font=self.f_small)  # fmt: skip
            frac = max(0.0, min(1.0, t["hp_fraction"]))
            d.rectangle(self._xy(x0 + 60, y0 + 7, x0 + 100, y0 + 11), fill=(80, 80, 80))
            d.rectangle(self._xy(x0 + 60, y0 + 7, x0 + 60 + 40 * frac, y0 + 11),
                        fill=_hp_color(frac))  # fmt: skip
