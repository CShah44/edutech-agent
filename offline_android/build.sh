#!/bin/sh
set -eu

: "${ANDROID_SDK_ROOT:?Set ANDROID_SDK_ROOT to your Android SDK directory}"
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /absolute/path/EduTech-Offline.apk" >&2
    exit 2
fi
output=$1
case "$output" in
    /*) ;;
    *) echo "Use an absolute output path." >&2; exit 2 ;;
esac

app=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tools="$ANDROID_SDK_ROOT/build-tools/35.0.0"
platform="$ANDROID_SDK_ROOT/platforms/android-35/android.jar"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
jdk_bin=${JAVA_HOME:+$JAVA_HOME/bin/}
mkdir -p "$scratch/classes" "$(dirname "$output")"

"${jdk_bin}javac" --release 11 -cp "$platform" -d "$scratch/classes" \
    "$app/src/org/edutech/offline/MainActivity.java"
"$tools/d8" --min-api 28 --lib "$platform" --output "$scratch" \
    "$scratch"/classes/org/edutech/offline/*.class
"$tools/aapt2" link -I "$platform" --manifest "$app/AndroidManifest.xml" \
    -A "$app/assets" -o "$scratch/unsigned.apk"
(cd "$scratch" && zip -q unsigned.apk classes.dex)
"$tools/zipalign" -f 4 "$scratch/unsigned.apk" "$scratch/aligned.apk"
key="${EDUTECH_DEBUG_KEYSTORE:-${XDG_CACHE_HOME:-$HOME/.cache}/edutech-offline/debug.keystore}"
mkdir -p "$(dirname "$key")"
if [ ! -f "$key" ]; then
    "${jdk_bin}keytool" -genkeypair -keystore "$key" -storepass android -keypass android \
        -alias androiddebugkey -dname "CN=EduTech Offline Development" -keyalg RSA -validity 3650
fi
"$tools/apksigner" sign --ks "$key" --ks-pass pass:android --key-pass pass:android \
    --v4-signing-enabled false --out "$output" "$scratch/aligned.apk"
"$tools/apksigner" verify "$output"
