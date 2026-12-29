# Install, build and sign

## System requirements

| System | Needs |
| --- | --- |
| Windows | 10 or 11, 64-bit Intel or AMD |
| macOS | 14 or newer. Apple silicon, or Intel with older versions of Open3D, Numba and NumPy (`requirements-intel-mac.lock`, Python 3.12), because the current ones have no build for Intel Macs. |
| Linux | 64-bit Intel or AMD with glibc 2.35 or newer (Ubuntu 22.04 and later), or 64-bit ARM with glibc 2.39 or newer (Ubuntu 24.04 and later) |

A graphics driver with OpenGL 3.2 or newer is needed for the 3D view.

## Run from source

Install Python 3.13, then follow the commands in the [README](../README.md). Keep `--no-deps`: Open3D also asks for a web plotting stack that 3MFusion never uses, and the lock file already lists everything that is needed.

## Run the tests

```
.venv/Scripts/python -m pytest -n 6
```

Add `-m "not gui"` on a machine without a display.

## Build the application

```
.venv/Scripts/python scripts/make_notices.py
.venv/Scripts/python -m PyInstaller packaging/3mfusion.spec --noconfirm
```

The result is in `dist/3MFusion` (`dist/3MFusion.app` on macOS) and does not need Python. Check it with:

```
dist/3MFusion/3MFusion.exe --self-test self-test.txt
```

That splits a painted sample, checks the parts, exports and reopens them, and ends the report with PASS or FAIL.

## Make an installer

| System | Command | Needs |
| --- | --- | --- |
| Windows | `ISCC packaging\windows.iss` | [Inno Setup 6](https://jrsoftware.org/isinfo.php) |
| macOS | `bash packaging/make_dmg.sh` | Xcode command line tools |
| Linux | `bash packaging/make_appimage.sh` | downloads `appimagetool`, or set `APPIMAGETOOL` |

Installers are written to `release/`. The GitHub Actions workflow does all of this on each system, and a tag such as `v0.5.0-beta` publishes the files and their checksums as a beta release.

## Signing

Nothing is signed by default. Windows SmartScreen and macOS Gatekeeper will therefore warn about downloaded copies.

**macOS.** With an Apple Developer account, create a "Developer ID Application" certificate, store the notary login once with `xcrun notarytool store-credentials`, then run:

```
SIGN_IDENTITY="Developer ID Application: ..." NOTARY_PROFILE=your-profile bash packaging/make_dmg.sh
```

The script signs the app, builds the disk image, submits it to Apple and staples the ticket.

**Windows.** Sign `dist/3MFusion/3MFusion.exe` and the finished installer with `signtool sign /fd SHA256 /tr <timestamp server> /td SHA256`, using a code signing certificate.
