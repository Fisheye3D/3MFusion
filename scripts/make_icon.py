"""Draw the original 3MFusion icon: three solid pieces of one hexagon, slightly apart."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
out = Path(sys.argv[1]); S = 1024
im = Image.new("RGBA", (S, S)); d = ImageDraw.Draw(im)
d.rounded_rectangle((32, 32, S - 32, S - 32), 200, fill="#23272e")
hexa = [np.array([np.cos(np.radians(90 + 60 * k)), -np.sin(np.radians(90 + 60 * k))]) for k in range(6)]
for i, c in enumerate(("#2fb5a4", "#f2a33a", "#7b5cc4")):
    k = (2 * i + 5) % 6
    q = np.array([[0, 0], hexa[k], hexa[(k + 1) % 6], hexa[(k + 2) % 6]])
    off = q.mean(0) / np.linalg.norm(q.mean(0)) * 34
    d.polygon([tuple(p * 330 + off + S / 2) for p in q], fill=c)
im = im.resize((512, 512), Image.LANCZOS)
im.save(out / "3mfusion.png"); im.save(out / "3mfusion.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
im.save(out / "3mfusion.icns")
