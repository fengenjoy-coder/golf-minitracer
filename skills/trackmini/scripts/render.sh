#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
if [ "$#" -ge 2 ] && { [ -e "$2" ] || [ -e "$2.track.json" ] || [ -e "$2.json" ]; }; then
    echo "输出或同名标记文件已存在，请选新的文件名。" >&2
    exit 2
fi
# The legacy app flattens an analysis image. Use the verified renderer for delivery.
if [ -n "${TRACKMINI_APP:-${MINITRACK_APP:-}}" ]; then
    echo "保色校验需要 Python 渲染器，已跳过旧版 App 引擎。" >&2
fi
runtime=python3
if [ -x "$here/../../../.venv/bin/python" ]; then
    runtime="$here/../../../.venv/bin/python"
fi
exec "${TRACKMINI_PYTHON:-${MINITRACK_PYTHON:-$runtime}}" "$here/tracer.py" "$@"
