#!/bin/bash
# Video integration tests - validates k, origin, and signature against ground truth
# PYTHON=... picks another interpreter, JOBS=... how many videos run at once
cd "$(dirname "$0")"

export PYTHON="${PYTHON:-./venv/bin/python}"
JOBS="${JOBS:-4}"

test_video() {
    local video="$1" expected="k=$2 origin=$3 P=$4 N=$5"
    local output k origin P N matches
    output=$("$PYTHON" main.py "../test_videos/$video" 2>&1)
    k=$(echo "$output" | sed -n 's/.*Minute identifier (k): //p')
    origin=$(echo "$output" | grep -A1 "Clock origin" | tail -1 | tr -d ' ')
    P=$(echo "$output" | sed -n 's/^  P: //p')
    N=$(echo "$output" | sed -n 's/^  N: //p')
    matches=$(echo "$output" | grep -oE '[0-9]+/60')

    if [ "k=$k origin=$origin P=$P N=$N" = "$expected" ]; then
        echo "PASS $video: $expected ($matches)"
    else
        echo "FAIL $video:"
        echo "  Expected: $expected"
        echo "  Got:      k=$k origin=$origin P=$P N=$N ($matches)"
        echo "$output" | grep -i error
        return 1
    fi
}
export -f test_video

echo "=== Video Integration Tests ==="

# video, k, origin (UTC), P, N; raw k = minute * P + N
# The first three were recorded before the change to UTC (local time origin)
if xargs -P "$JOBS" -L1 bash -c 'test_video "$@"' _ <<'EOF'
IMG_6703.MOV 29457038 1969-12-3123:00:00 1 0
IMG_6707.MOV 29457282 1969-12-3123:00:00 1 0
IMG_6709.MOV 29457321 1969-12-3123:00:00 1 0
IMG_6712.MOV 29457295 1970-01-0100:00:00 1 0
IMG_6717.MOV 13679798 2000-01-0100:00:00 1 0
IMG_6719.MOV 13679847 2000-01-0100:00:00 1 0
IMG_6743.MOV 29458875 1970-01-0100:00:00 1 0
IMG_6746.MOV 1065579753 0000-01-0100:00:00 1 0
IMG_6782.MOV 241355295366 1970-01-0100:00:00 8191 1983
IMG_6789.MOV 36381401836815 1970-01-0100:00:00 1234567 196
IMG_6791.MOV 248953580 1983-01-0100:00:00 11 7
IMG_7062.MOV 29562951 1970-01-0100:00:00 1 0
EOF
then
    echo "All video tests passed!"
else
    echo "Some video tests FAILED"
    exit 1
fi
