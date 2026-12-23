#!/usr/bin/env python3
"""生成 MILC 应用图标：黑色底板 + 层叠的多张图片 + 向内收窄的压缩条。

设计要点
- 纯黑圆角底板（极弱渐变 + 细内描边），高级感来自大面积黑与克制的点缀色。
- 后面两张半透明卡片错位叠放，代表“一批图”。
- 最前面一张白色卡片里，四条居中收窄的黑条构成漏斗，最下方收成一个方块：
  “多张图被压成一份归档”。

输出（assets/）：
  icon.png / logo.png   1024×1024
  icon.ico              Windows exe 资源（16–256）
  icon.icns             macOS 应用包图标

用法：python tools/make_icon.py
"""
import io
import os
import struct

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(os.path.dirname(HERE), "assets")
S = 1024

BLACK_TOP = (0x26, 0x26, 0x2A)
BLACK_BOTTOM = (0x04, 0x04, 0x06)
WHITE = (255, 255, 255)
INK = (0x0A, 0x0A, 0x0C)
ACCENT = (0x31, 0x8A, 0xFF)


def gradient(size):
    g = Image.new("RGB", (1, size))
    for y in range(size):
        t = y / (size - 1)
        g.putpixel((0, y), tuple(round(BLACK_TOP[i] + (BLACK_BOTTOM[i] - BLACK_TOP[i]) * t) for i in range(3)))
    return g.resize((size, size))


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return m


def card(w, h, radius, fill):
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=fill)
    return layer


def build():
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(gradient(S), (0, 0), rounded_mask(S, 232))

    # 细内描边：黑底图标在深色系统主题下也有轮廓
    edge = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([2, 2, S - 3, S - 3], radius=228, outline=(255, 255, 255, 28), width=3)
    icon.alpha_composite(edge)

    # 三张卡片：后两张半透明并向下左错位，最前一张纯白，形成一叠
    back = [(170, 430, 360, 360, (255, 255, 255, 38), 38),
            (248, 344, 420, 420, (255, 255, 255, 96), 44)]
    for (x, y, w, h, fill, r) in back:
        icon.alpha_composite(card(w, h, r, fill), (x, y))

    fx, fy, fw, fh, fr = 330, 240, 470, 470, 52
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([fx - 4, fy + 20, fx + fw + 4, fy + fh + 34], radius=fr, fill=(0, 0, 0, 160))
    icon.alpha_composite(sh.filter(ImageFilter.GaussianBlur(30)))
    icon.alpha_composite(card(fw, fh, fr, (255, 255, 255, 250)), (fx, fy))

    # 前卡内的漏斗：四条居中收窄的条 + 底部方块
    d = ImageDraw.Draw(icon)
    cx = fx + fw / 2
    top = fy + 92
    widths = [296, 226, 156, 86]
    gap = 66
    for i, w in enumerate(widths):
        y = top + i * gap
        d.rounded_rectangle([cx - w / 2, y, cx + w / 2, y + 34], radius=17, fill=INK)
    # 底部：压成的小方块（归档），用强调色点出“输出”
    bw = 86
    by = top + len(widths) * gap + 8
    d.rounded_rectangle([cx - bw / 2, by, cx + bw / 2, by + 62], radius=16, fill=ACCENT)

    os.makedirs(ASSETS, exist_ok=True)
    icon.save(os.path.join(ASSETS, "icon.png"))
    icon.save(os.path.join(ASSETS, "logo.png"))

    icon.save(os.path.join(ASSETS, "icon.ico"), sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])

    entries = [(b"icp4", 16), (b"icp5", 32), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)]
    chunks = b""
    for tag, size in entries:
        buf = io.BytesIO()
        icon.resize((size, size), Image.LANCZOS).save(buf, "PNG")
        data = buf.getvalue()
        chunks += tag + struct.pack(">I", len(data) + 8) + data
    with open(os.path.join(ASSETS, "icon.icns"), "wb") as f:
        f.write(b"icns" + struct.pack(">I", len(chunks) + 8) + chunks)
    print("已生成", ASSETS)


if __name__ == "__main__":
    build()
