#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: sh scripts/download-model.sh NEW_MODEL_DIRECTORY" >&2
    exit 2
fi

destination=$1
if [ -e "$destination" ] || [ -L "$destination" ]; then
    echo "Destination already exists: $destination" >&2
    exit 2
fi

revision=bd954d7888f863e37a6af8846bb523bf6aec214f
base="https://huggingface.co/AnticPan/mini-pixel-art/resolve/$revision"
temporary=$(mktemp -d -- "$(dirname -- "$destination")/.pixelforge-model.XXXXXXXX")
trap 'rm -f -- "$temporary/model.onnx" "$temporary/vocab.json" "$temporary/LICENSE" "$temporary/NOTICE"; rmdir -- "$temporary" 2>/dev/null || :' EXIT
trap 'exit 1' HUP INT TERM
for item in m-p2/model.onnx vocab.json LICENSE NOTICE; do
    curl -qfsSL --proto '=https' --proto-redir '=https' --retry 2 --max-time 120 \
        "$base/$item" -o "$temporary/${item##*/}"
done
(
    cd "$temporary"
    sha256sum -c <<'EOF'
c8809d3592081c46acf88409b44e1f08d3c7bb1412a73c159206604b25964040  model.onnx
a4568a00cc140e9b321f26a31bbed91dd15e9a664fa3f65b90e269d228456178  vocab.json
EOF
)
mv -T --no-clobber -- "$temporary" "$destination"
if [ -d "$temporary" ]; then
    echo "Could not publish model directory: $destination" >&2
    exit 1
fi
