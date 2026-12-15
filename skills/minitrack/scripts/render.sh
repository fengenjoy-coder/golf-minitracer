#!/bin/sh
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
if [ "$#" -ge 2 ] && { [ -e "$2" ] || [ -e "$2.track.json" ] || [ -e "$2.json" ]; }; then
    echo "输出或同名标记文件已存在，请选新的 MP4 文件名。" >&2
    exit 2
fi
if [ -n "${MINITRACK_APP:-}" ]; then
    resources="$MINITRACK_APP/Contents/Resources"
    export MINITRACK_FFMPEG="$resources/ffmpeg"
    exec "$resources/Runtime/engine" "$@"
fi
exec "${MINITRACK_PYTHON:-python3}" "$here/tracer.py" "$@"
