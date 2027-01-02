3MFusion splits painted multicolor 3MF models into printable solid parts, and assembles models that come as separate parts from anywhere (3MF, STL or OBJ).

**This is a beta.** Expect bugs. Keep your original files, and check every result in your slicer before you print it.

## New in 0.6.1

- **You see what a file holds before parts are put together.** Many downloads also hold the complete figure, a second version or spare parts. The app sorts them, gives the reason for each, and you decide with tick boxes.
- **Loose plugs** that fit two holes equally well no longer keep a joint open. In 0.6.0 this could leave parts over, on any computer.
- **More careful:** parts that only hold each other and hang beside the figure are a guess now, not certain.
- When a file shows the figure only roughly, the app uses that view to find parts it could not place before.
- **After a split,** every tiny painted spot that could not be kept is listed with its place. The way models are split has not changed.
- **Color Split AI Assist is gone.** On 21 real painted models it did not help enough. There is no AI in the app now, and it downloads nothing.
- The version for **Macs with an Intel chip** is back.

Models with many parts or very fine paint can take several minutes, and the largest one tested, with 75 parts, took 17. The app also prepares its calculations once, which takes about a minute. On Windows that happens in the background after the first start, on Mac and Linux when you first put a model together. All changes are in the [change list](https://github.com/Fisheye3D/3MFusion/blob/main/CHANGELOG.md).

## Download

Each file is added as soon as it is built and has passed its tests. If one is missing, GitHub is still working on it.

| System | File | How far it is tested |
| --- | --- | --- |
| Windows 10 or 11, 64-bit | `3MFusion_Windows_Installer_V0.6.1-beta_x64.exe` | Used and tested on one Windows 11 PC |
| Mac with Apple silicon (M1 or newer), macOS 14 or newer | `3MFusion_Mac_V0.6.1-beta_AppleSilicon.dmg` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Mac** |
| Mac with Intel chip, macOS 14 or newer | `3MFusion_Mac_V0.6.1-beta_Intel.dmg` | Built by GitHub with older versions of three libraries, passed its automatic self-test there. **Never tried on a real Mac** |
| Linux, 64-bit Intel or AMD, Ubuntu 22.04 or later | `3MFusion_Linux_V0.6.1-beta_x86_64.AppImage` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Linux PC** |
| Linux, 64-bit ARM, Ubuntu 24.04 or later | `3MFusion_Linux_V0.6.1-beta_aarch64.AppImage` | Built by GitHub, passed its automatic self-test there. **Never tried on a real Linux PC** |

The files are not signed, so your system will warn you the first time. The [README](https://github.com/Fisheye3D/3MFusion#readme) says how to start them and holds the complete guide.

Found a problem? [Report it here](https://github.com/Fisheye3D/3MFusion/issues/new/choose). See also the [known limitations](https://github.com/Fisheye3D/3MFusion/blob/main/KNOWN-LIMITATIONS.md).
