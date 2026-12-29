#!/bin/bash
# Make the macOS disk image from dist/3MFusion.app. Signs and notarizes only when
# SIGN_IDENTITY and NOTARY_PROFILE are set; see docs/INSTALL.md.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(python -c "import threemfusion; print(threemfusion.__version__)")
app=dist/3MFusion.app
if [ -n "${SIGN_IDENTITY:-}" ]; then
  codesign --force --deep --options runtime --timestamp --entitlements packaging/entitlements.plist --sign "$SIGN_IDENTITY" "$app"
fi
stage=$(mktemp -d)
cp -R "$app" "$stage/"; ln -s /Applications "$stage/Applications"
mkdir -p release
[ "$(uname -m)" = arm64 ] && chip=AppleSilicon || chip=Intel
dmg="release/3MFusion_Mac_V$version-beta_$chip.dmg"
hdiutil create -volname 3MFusion -srcfolder "$stage" -ov -format UDZO "$dmg"
if [ -n "${NOTARY_PROFILE:-}" ]; then
  xcrun notarytool submit "$dmg" --keychain-profile "$NOTARY_PROFILE" --wait
  xcrun stapler staple "$dmg"
fi
