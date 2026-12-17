#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
target="$root/prebuilts/eyeson-runtime"
if [[ $# != 0 && $# != 2 ]]; then
    echo "Usage: $0 [onnxruntime-android-qnn-1.29.0.aar qnn-runtime-2.42.0.aar]" >&2
    exit 2
fi

stage=$(mktemp -d "$root/prebuilts/.eyeson-runtime.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
maven=https://repo.maven.apache.org/maven2
if [[ $# == 2 ]]; then
    cp "$1" "$stage/ort.aar"
    cp "$2" "$stage/qnn.aar"
else
    curl -fLsS --retry 2 "$maven/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.29.0/onnxruntime-android-qnn-1.29.0.aar" -o "$stage/ort.aar"
    curl -fLsS --retry 2 "$maven/com/qualcomm/qti/qnn-runtime/2.42.0/qnn-runtime-2.42.0.aar" -o "$stage/qnn.aar"
fi
(
    cd "$stage"
    shasum -a 256 -c <<'CHECKSUMS'
cc4cfd72a47703aee65d8e6ce7448fa7488e3fff6556f9d6d354ec1687347cfd  ort.aar
ecb69bd6a7b1be4717ef10805199fb49ec6b60ca3f481d3068ed9605fba91d5b  qnn.aar
CHECKSUMS
)
mkdir "$stage/runtime"
unzip -q "$stage/ort.aar" jni/arm64-v8a/libonnxruntime.so -d "$stage/runtime"
unzip -q "$stage/qnn.aar" \
    jni/arm64-v8a/libQnnHtp.so jni/arm64-v8a/libQnnHtpPrepare.so \
    jni/arm64-v8a/libQnnHtpV73Stub.so jni/arm64-v8a/libQnnHtpV73Skel.so \
    jni/arm64-v8a/libQnnSystem.so jni/arm64-v8a/libQnnGpu.so NOTICE.txt LICENSE.pdf -d "$stage/runtime"
for lib in libonnxruntime libQnnGpu libQnnHtp libQnnHtpPrepare libQnnHtpV73Stub libQnnHtpV73Skel libQnnSystem; do
    destination=eyeson
    if [[ "$lib" == "libQnnHtpV73Skel" ]]; then
        destination=rfsa/adsp
    fi
    cat >> "$stage/runtime/Android.bp" <<BLUEPRINT
cc_prebuilt_library_shared {
    name: "miniv-eyeson-$lib",
    vendor: true,
    compile_multilib: "64",
    srcs: ["jni/arm64-v8a/$lib.so"],
    stem: "$lib",
    relative_install_path: "$destination",
    strip: { none: true },
    check_elf_files: false,
    system_shared_libs: [],
}
BLUEPRINT
    printf 'PRODUCT_PACKAGES += miniv-eyeson-%s\n' "$lib" >> "$stage/runtime/product.mk"
done
if [[ -d "$target" ]]; then
    # Install all libraries before publishing the updated Soong definitions.
    mkdir -p "$target/jni/arm64-v8a"
    mv "$stage/runtime/jni/arm64-v8a/"*.so "$target/jni/arm64-v8a/"
    mv "$stage/runtime/"{NOTICE.txt,LICENSE.pdf,Android.bp,product.mk} "$target/"
else
    mv "$stage/runtime" "$target"
fi
printf 'Staged EyesOn runtime at %s\n' "$target"
