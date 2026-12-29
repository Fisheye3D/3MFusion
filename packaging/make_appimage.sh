#!/bin/bash
# Make the Linux AppImage from dist/3MFusion. Uses APPIMAGETOOL if set, otherwise downloads it.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(python -c "import threemfusion; print(threemfusion.__version__)")
arch=$(uname -m)
dir=build/3MFusion.AppDir
rm -rf "$dir"; mkdir -p "$dir/usr/bin" release
cp -r dist/3MFusion/. "$dir/usr/bin/"
cp packaging/linux/3mfusion.desktop packaging/assets/3mfusion.png "$dir/"
printf '#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/bin/3MFusion" "$@"\n' > "$dir/AppRun"
chmod +x "$dir/AppRun"
tool=${APPIMAGETOOL:-build/appimagetool}
if [ ! -x "$tool" ]; then
  curl -fL -o "$tool" https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$arch.AppImage
  chmod +x "$tool"
fi
ARCH=$arch APPIMAGE_EXTRACT_AND_RUN=1 "$tool" "$dir" "release/3MFusion_Linux_V$version-beta_$arch.AppImage"
