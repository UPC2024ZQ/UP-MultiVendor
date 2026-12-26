#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
target=${1:-"$PWD/build/mlu590"}
mkdir -p "$target"
target=$(realpath "$target")
docker run --rm --network none -v "$PWD:/src:ro" -v "$target:/libout" -w /src "${TRAIN_IMAGE:-zhangqiao-mlu590-classification:1.0}" bash -euc '
n=/usr/local/neuware
compile() {
  "$n/bin/cncc" -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared "$1" -o "/libout/$2.so" -lcnrt
}
g++ -std=c++17 -O3 -shared -fPIC up/models/backbones/mlu590/bn_relu.cpp -I"$n/include" -L"$n/lib64" -lcnnl -lcnrt -o /libout/bn_relu.so
compile up/tasks/det/plugins/detr/official/mlu590/g.mlu g
compile up/tasks/det/plugins/detr/official/mlu590/pad_rows.mlu pad_rows
compile up/tasks/det/plugins/yolo26/models/tal_fused.mlu tal
compile up/tasks/det/plugins/yolo26/models/bn_silu.mlu fused
'
