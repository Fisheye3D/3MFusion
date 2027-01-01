3MFusion splits painted multicolor 3MF models into printable solid parts, and assembles models that come as separate parts from anywhere (3MF, STL or OBJ).

**This is a beta.** Expect bugs. Keep your original files, and check every result in your slicer before you print it.

## New in 0.6.0

- **Splitting** follows the painted borders exactly, and keeps strokes that used to be too thin.
- **Assembling** is much faster and more accurate. It uses your graphics card when there is one, and works without one too.
- Parts that were cut in a slicer go back exactly where they were, with their pins.
- When a part is left without a place, the app shows how to [place it by hand](https://github.com/Fisheye3D/3MFusion/blob/main/docs/PLACE-PARTS-BY-HAND.md), usually with two clicks.
- **Options** tab: mouse, zoom, dark or light, processor and graphics card.
- **Color Split AI Assist**, experimental and off at first. It looks for stray specks of color, and runs on your own computer without a download.

The app prepares its calculations once, which takes about a minute. On Windows that happens in the background after the first start, on Mac and Linux when you first put a model together. All changes are in the [change list](https://github.com/Fisheye3D/3MFusion/blob/main/CHANGELOG.md).

## Download

Each file is added as soon as it is built and has passed its tests. If one is missing, GitHub is still working on it.

| System | File | How far it is tested |
| --- | --- | --- |
| Windows 10 or 11, 64-bit | `3MFusion_Windows_Installer_V0.6.0-beta_x64.exe` | Used and tested on one Windows 11 PC |
| Mac with Apple silicon (M1 or newer), macOS 14 or newer | `3MFusion_Mac_V0.6.0-beta_AppleSilicon.dmg` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Mac** |
| Mac with Intel chip, macOS 14 or newer | Not yet for 0.6.0 | Two automatic assembly tests still fail on Intel Macs, so it is held back until that is fixed. Until then, [0.5.0](https://github.com/Fisheye3D/3MFusion/releases/tag/v0.5.0-beta) can be used there |
| Linux, 64-bit Intel or AMD, Ubuntu 22.04 or later | `3MFusion_Linux_V0.6.0-beta_x86_64.AppImage` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Linux PC** |
| Linux, 64-bit ARM, Ubuntu 24.04 or later | `3MFusion_Linux_V0.6.0-beta_aarch64.AppImage` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Linux PC** |

The files are not signed, so your system will warn you the first time. The [README](https://github.com/Fisheye3D/3MFusion#readme) says how to start them and holds the complete guide.

Found a problem? [Report it here](https://github.com/Fisheye3D/3MFusion/issues/new/choose). See also the [known limitations](https://github.com/Fisheye3D/3MFusion/blob/main/KNOWN-LIMITATIONS.md).
