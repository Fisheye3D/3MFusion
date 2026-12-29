# PyInstaller build for Windows, macOS and Linux:  pyinstaller packaging/3mfusion.spec
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "packaging" / "launch.py")],
    pathex=[str(root / "src")],
    binaries=[b for b in collect_dynamic_libs("open3d") if "torch_ops" not in b[0]] + collect_dynamic_libs("manifold3d"),
    datas=collect_data_files("pyvista") + [
        (str(root / "src/threemfusion/app/assets"), "threemfusion/app/assets"),
        (str(root / "samples"), "samples"),
        (str(root / "LICENSE"), "."), (str(root / "THIRD-PARTY-NOTICES.txt"), "."), (str(root / "licenses"), "licenses"),
    ],
    hiddenimports=["vtkmodules.all", "vtkmodules.util.numpy_support", "vtkmodules.qt.QVTKRenderWindowInteractor", "manifold3d"],
    excludes=["tkinter", "pytest", "IPython", "jupyter", "notebook", "plotly", "dash", "flask", "torch", "tensorflow", "PyQt5", "PyQt6",
              "open3d.examples", "lib3mf"],
)
pyz = PYZ(a.pure)
icon = str(root / "packaging/assets" / ("3mfusion.icns" if sys.platform == "darwin" else "3mfusion.ico"))
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="3MFusion", console=False, icon=icon, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="3MFusion", upx=False)
if sys.platform == "darwin":
    app = BUNDLE(coll, name="3MFusion.app", icon=icon, bundle_identifier="io.github.3mfusion",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.5.0",
                             "CFBundleDocumentTypes": [{"CFBundleTypeName": "3D model", "CFBundleTypeRole": "Editor",
                                                        "CFBundleTypeExtensions": ["3mf", "stl", "obj", "3mfusion"]}]})
