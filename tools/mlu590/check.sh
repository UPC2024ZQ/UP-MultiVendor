#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
card=$1
[[ "$card" =~ ^[0-7]$ ]]
exec docker run --rm --network none --shm-size=8g --device /dev/cambricon_ctl \
    --device "/dev/cambricon_dev$card:/dev/cambricon_dev0" \
    --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" \
    -v "$PWD:/up-src:ro" -w /up-src -v "${UP_OLD_OUTPUTS:-/data1/UP-MultiVendor-main/outputs}/resnet50-mlu590/packages:/up-deps:ro" \
    -e PYTHONPATH=/up-src:/up-deps -e UP_PLATFORM=cambricon_mlu -e PLATFORM=cambricon_mlu \
    -e UP_MLU590_DETR=J -e UP_MLU590_RESNET_HI=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e UP_YOLO26_TAL_LIB=/up-src/build/mlu590/tal.so -e UP_YOLO26_BNSILU_LIB=/up-src/build/mlu590/fused.so \
    -e DEFAULT_TASKS=cls:det -e OMP_NUM_THREADS=1 "${TRAIN_IMAGE:-zhangqiao-mlu590-classification:1.0}" bash -ec '
source /torch/venv3/pytorch/bin/activate
status=0
for file in resnet50 detr_r50 yolo26s; do
    python -u "tools/mlu590/checks/$file.py" || status=1
done
exit "$status"'
