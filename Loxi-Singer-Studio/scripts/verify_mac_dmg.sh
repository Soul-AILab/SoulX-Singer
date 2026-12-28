#!/bin/bash
# By default only verify the internal test build. Distribution checks are opt-in.
set -euo pipefail
distribution=0
if [[ ${1:-} == --distribution ]]; then
    distribution=1
    shift
fi
if [[ $# != 1 || ! -f "$1" || $(uname -s) != Darwin ]]; then
    echo "Usage on macOS: $0 [--distribution] path/to/Studio.dmg" >&2
    exit 2
fi
image=$1
work=$(mktemp -d)
mounted=0
cleanup() {
    if (( mounted )); then hdiutil detach "$work/mount" || return; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
mkdir "$work/mount"
hdiutil attach -readonly -nobrowse -mountpoint "$work/mount" "$image"
mounted=1
app="Loxi Singer Studio.app"
codesign --verify --deep --strict --verbose=3 "$work/mount/$app"
ditto --rsrc --extattr "$work/mount/$app" "$work/$app"
codesign --verify --deep --strict --verbose=3 "$work/$app"

if (( ! distribution )); then
    echo "Internal build verified. Notarization and Gatekeeper were not checked."
    exit 0
fi
# A valid ad-hoc signature is insufficient for public distribution. Validate
# the final, stapled DMG and the copied app with macOS 14+ policy tools.
signature=$(codesign -dv --verbose=4 "$work/$app" 2>&1)
if ! grep -q '^Authority=Developer ID Application:' <<<"$signature"; then
    echo "Missing Developer ID Application signature." >&2
    exit 1
fi
xcrun stapler validate "$image"
syspolicy_check distribution "$work/$app"
if ! LC_ALL=C spctl --status | grep -qx 'assessments enabled'; then
    echo "Run the distribution check on a Mac with Gatekeeper enabled." >&2
    exit 1
fi
spctl --assess --type open --context context:primary-signature --verbose=4 "$image"
spctl --assess --type execute --verbose=4 "$work/$app"
echo "Distribution checks passed on this Mac."
