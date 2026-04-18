#!/bin/bash
# Build a patched vLLM Docker image with the Qwen3-Next MTP exclude_modules fix.
#
# Usage:
#   ./build-patched-image.sh [BASE_IMAGE] [OUTPUT_IMAGE]
#
# Defaults:
#   BASE_IMAGE    = vllm/vllm-openai:cu130-nightly
#   OUTPUT_IMAGE  = vllm-patched:mtp-fix

set -e

BASE_IMAGE="${1:-vllm/vllm-openai:cu130-nightly}"
OUTPUT_IMAGE="${2:-vllm-patched:mtp-fix}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCH_FILE="$SCRIPT_DIR/../patches/qwen3_next_mtp_exclude_modules_fix.patch"
VLLM_MTP_PATH="/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_next_mtp.py"

if [ ! -f "$PATCH_FILE" ]; then
    echo "ERROR: patch file not found: $PATCH_FILE"
    exit 1
fi

echo "=== Building $OUTPUT_IMAGE from $BASE_IMAGE ==="

# IMPORTANT: use --entrypoint /bin/bash (not sleep) so the original
# ENTRYPOINT is preserved by docker commit below.
TEMP=$(docker run -d --entrypoint /bin/bash "$BASE_IMAGE" -c "sleep 600")
echo "temp container: $TEMP"
trap "docker rm -f $TEMP >/dev/null 2>&1 || true" EXIT

# Pull out the original file, apply patch, copy back.
docker cp "$TEMP:$VLLM_MTP_PATH" /tmp/qwen3_next_mtp.py.orig

python3 - <<'PYEOF'
import sys, re

orig_path = "/tmp/qwen3_next_mtp.py.orig"
patch_path = __import__("os").environ.get("PATCH_FILE") or "../patches/qwen3_next_mtp_exclude_modules_fix.patch"

with open(orig_path) as f:
    src = f.read()

# Extract the patch body (lines between the top-level ``` markers is what we want,
# but in our .patch file it's just plain Python). We grab everything from the
# first "if (" line to the end of the insertion snippet.
with open(patch_path) as f:
    patch_lines = f.read().splitlines()

# The patch block starts at the line beginning with "if (" and ends with the
# last "quant_config.exclude_modules.append(pattern)" line.
start = None
end = None
for i, line in enumerate(patch_lines):
    if line.startswith("if (") and start is None:
        start = i
    if "quant_config.exclude_modules.append(pattern)" in line:
        end = i
if start is None or end is None:
    print("ERROR: could not locate patch block in patch file", file=sys.stderr)
    sys.exit(2)

# We also want the preceding explanatory comments.
# Scan upward from start for consecutive lines starting with "# PATCH" or "# ".
comment_start = start
while comment_start > 0 and patch_lines[comment_start - 1].startswith("#"):
    comment_start -= 1

patch_block = "\n".join(patch_lines[comment_start:end + 1])

# Insertion marker: the line `quant_config = vllm_config.quant_config` inside
# class Qwen3NextMultiTokenPredictor.__init__. We insert directly after it.
marker = "quant_config = vllm_config.quant_config"
if marker not in src:
    print(f"ERROR: marker not found in source: {marker}", file=sys.stderr)
    sys.exit(3)

# Indent the patch to match the surrounding code (8 spaces for class method body).
indented = "\n".join("        " + l if l.strip() else l for l in patch_block.splitlines())

# Insert after the first occurrence of the marker line.
pattern = re.compile(r"(        " + re.escape(marker) + r"\n)", re.MULTILINE)
new_src, n = pattern.subn(r"\1\n" + indented + "\n", src, count=1)
if n != 1:
    print("ERROR: insertion failed — marker not matched with expected indentation", file=sys.stderr)
    sys.exit(4)

with open("/tmp/qwen3_next_mtp.py.patched", "w") as f:
    f.write(new_src)
print("patched file written to /tmp/qwen3_next_mtp.py.patched")
PYEOF

if [ ! -f /tmp/qwen3_next_mtp.py.patched ]; then
    echo "ERROR: patched file not created"
    exit 5
fi

docker cp /tmp/qwen3_next_mtp.py.patched "$TEMP:$VLLM_MTP_PATH"

# Clear pyc cache for this module so the new file is loaded fresh.
docker exec "$TEMP" find /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/__pycache__ -name "qwen3_next_mtp*" -delete 2>/dev/null || true

# Verify patch marker is present.
docker exec "$TEMP" grep -q "mtp.fc" "$VLLM_MTP_PATH" && echo "verified patch content present"

# Preserve the original ENTRYPOINT via --change.
ORIG_ENTRY=$(docker inspect "$BASE_IMAGE" --format '{{json .Config.Entrypoint}}')
docker commit \
  --change "ENTRYPOINT $ORIG_ENTRY" \
  --change 'LABEL qwen3-next-mtp-patch="exclude_modules_fix_v1"' \
  "$TEMP" "$OUTPUT_IMAGE"

echo "=== $OUTPUT_IMAGE built ==="
docker images "$OUTPUT_IMAGE" --format "{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}"
