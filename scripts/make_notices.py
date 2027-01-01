"""Write THIRD-PARTY-NOTICES.txt from the packages installed in this environment:
every runtime dependency of 3MFusion, its version, licence and licence text."""
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = ["numpy", "scipy", "trimesh", "manifold3d", "numba", "open3d", "PySide6-Essentials", "vtk", "pyvista", "pyvistaqt", "wgpu"]
LABEL = {"manifold3d": "Apache-2.0", "scipy": "BSD-3-Clause", "matplotlib": "Matplotlib licence (PSF based)", "trimesh": "MIT",
         "rendercanvas": "BSD-2-Clause", "cycler": "BSD-3-Clause", "kiwisolver": "BSD-3-Clause", "colorama": "BSD-3-Clause", "markdown-it-py": "MIT", "mdurl": "MIT",
         "vtk": "BSD-3-Clause", "pyside6-essentials": "LGPL-3.0-only (chosen from LGPL-3.0, GPL-2.0, GPL-3.0)",
         "shiboken6": "LGPL-3.0-only (chosen from LGPL-3.0, GPL-2.0, GPL-3.0)"}
HEAD = """3MFusion third-party notices
============================

3MFusion itself is released under the MIT licence with the Commons Clause, so it
may not be sold (see LICENSE). That condition does not apply to the packages
below, which keep their own licences.

Qt for Python (PySide6, shiboken6) and Qt are used under the GNU Lesser General
Public License, version 3. They are unmodified and are loaded as separate shared
libraries, so you may replace them with your own compatible build: in an
installed copy they are the files in the PySide6 and shiboken6 folders under
_internal. The LGPL and GPL texts are in the "licenses" folder. Source code:
https://code.qt.io/cgit/pyside/pyside-setup.git and https://download.qt.io/

Open3D's binary contains other open source libraries (Embree, oneTBB and
others). Their list and licences are kept by the Open3D project at
https://github.com/isl-org/Open3D/tree/main/3rdparty

The wgpu package holds the wgpu-native library (MIT or Apache-2.0,
https://github.com/gfx-rs/wgpu-native), through which the graphics card is used.

"""


def key(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main():
    found, queue = {}, list(SEEDS)
    while queue:
        name = key(queue.pop())
        if name in found:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue                                # optional, or not needed on this system
        found[name] = d
        for r in d.requires or []:
            if "extra ==" not in r:
                queue.append(re.match(r"[\w.-]+", r).group())
    out = [HEAD, "Packages\n--------\n"]
    texts = []
    for name, d in sorted(found.items()):
        label = LABEL.get(name) or d.metadata.get("License-Expression") or (d.metadata.get("License") or "see text").splitlines()[0][:60]
        out.append("%s %s: %s\n" % (d.metadata["Name"], d.version, label))
        files = [f for f in d.files or [] if ".dist-info" in str(f) and re.search(r"licen|copying|notice", Path(str(f)).name, re.I)
                 and "Commercial" not in str(f)]
        body = "\n\n".join(Path(d.locate_file(f)).read_text("utf-8", "replace").strip() for f in files)
        if not body and "side6" not in name and "shiboken" not in name:
            sys.exit("no licence text found for " + name)
        if body:
            texts.append("\n\n%s\n%s %s\n%s\n\n%s\n" % ("=" * 78, d.metadata["Name"], d.version, "=" * 78, body))
    py = Path(sys.base_prefix) / "LICENSE.txt"
    if py.exists():
        out.append("Python %s: PSF-2.0\n" % sys.version.split()[0])
        texts.append("\n\n%s\nPython\n%s\n\n%s\n" % ("=" * 78, "=" * 78, py.read_text("utf-8", "replace").strip()))
    (ROOT / "THIRD-PARTY-NOTICES.txt").write_text("".join(out + texts), "utf-8", newline="\n")
    print("%d packages" % len(found))


if __name__ == "__main__":
    main()
