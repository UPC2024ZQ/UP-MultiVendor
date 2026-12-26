#!/usr/bin/env bash
# Launch the native UP entry points from this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
work=${UP_WORK:-$(dirname "$repo")}
old=${UP_OLD_OUTPUTS:-/data1/UP-MultiVendor-main/outputs}
model=$1
stage=$2
IFS=, read -ra cards <<< "$3"
case "$model" in
    resnet50) cfg=cls/resnet/res50; images=/datasets/imagenet/val;;
    yolo26s) cfg=det/yolo26/yolo26s; images=/datasets/coco/val2017;;
    detr-r50) cfg=det/detr/detr_r50; images=/datasets/coco/val2017;;
    *) echo "Unknown model $model" >&2; exit 2;;
esac
case "$stage" in
    inference|profile|smoke) gpus=1;;
    efficiency|time|count|train-smoke|count-smoke) gpus=4;;
    *) echo "Unknown stage $stage" >&2; exit 2;;
esac
[[ ${#cards[@]} -eq $gpus && $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) -eq $gpus ]] || exit 2
args=(docker run --rm --network none --shm-size=64g --ulimit nofile=65536:65536 --device /dev/cambricon_ctl)
for i in "${!cards[@]}"; do
    j=${cards[$i]}
    [[ "$j" =~ ^[0-7]$ ]] || exit 2
    args+=(--device "/dev/cambricon_dev$j:/dev/cambricon_dev$i" --device "/dev/cambricon_ipcm$j:/dev/cambricon_ipcm$i")
done
ro() {
    [[ -e "$1" ]] || { echo "Missing $1" >&2; exit 1; }
    args+=(-v "$1:$2:ro")
}
outputs=${UP_RUNS:-$repo/outputs}
mkdir -p "$outputs"
out=$(mktemp -d "$(realpath "$outputs")/$model-$stage.XXXXXXXX")
echo "Output $out"
args+=(-v "$out:/job" -w /job -e MODEL="$model" -e CARD="$3" -e MODE="$stage"
       -e PYTHONDONTWRITEBYTECODE=1 -e MPLBACKEND=Agg -e OMP_NUM_THREADS=1 -e PLATFORM=cambricon_mlu
       -e UP_IMAGENET_ROOT=/datasets/imagenet -e COCO_ROOT=/datasets/coco -e YOLO_AUTOINSTALL=false
       -e YOLO_CONFIG_DIR=/job/yolo-settings -e COCO_YOLO_YAML=/work/data/coco/coco.yaml)
ro "$work/data" /datasets
ro "$work/data" /work/data
if [[ $gpus == 1 ]]; then
    root=/work/UP-MultiVendor
    ro "$repo" "$root"
    case "$model" in
        resnet50) weights=${RESNET_E90:-$old/resnet50-fair-accuracy-mlu590/runs/cambricon_mlu/resnet50-3w2A45yI/outputs/checkpoints/ckpt_e90.pth};;
        yolo26s) weights="$work/weights/yolo26s-det/ckpt_best.pth";ro "$work/yolo26-detect-557e95b" /work/yolo26-detect-557e95b
                 ro "$work/weights/yolo26s-objv1-150.pt" /weights/yolo26s-objv1-150.pt;;
        detr-r50) weights="$work/weights/detr-r50/ckpt_best.pth";;
    esac
    ro "$weights" /weights/model.pth
    args+=(-e UP_MLU590_INFERENCE="$stage" -e PYTHONPATH="$root" -e RUN=/job
           -e DETR_SOURCE="$root/up/tasks/det/plugins/detr/official" -e UP_FAIR_OUTPUT_ROOT=/job/outputs
           -e YOLO26_DETECT_SOURCE=/work/yolo26-detect-557e95b -e OBJECTS365_WEIGHTS=/weights/yolo26s-objv1-150.pt
           -e CFG="$root/configs/$cfg.yaml" -e IMAGES="$images"
           "${INFER_IMAGE:-up-multivendor:mlu590-20261212.1}" bash -ec '
        mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
        sha256sum /weights/model.pth "$CFG" >inputs.sha256
        python -u -m up inference --config "$CFG" --ng 1 --launch pytorch --ckpt /weights/model.pth \
          --img_path "$IMAGES" --batch-size 8 --output /job/val.jsonl --opts runtime.platform cambricon_mlu
        if [[ "$MODE" == inference ]]; then python "$PYTHONPATH/tools/mlu590/score.py" /job; fi')
else
    source "$repo/tools/mlu590/train_args.sh"
fi
printf '%q ' "${args[@]}" >"$out/command.txt"
if [[ ${4:-} == --run ]]; then
    "${args[@]}" 2>&1 | tee "$out/run.log"
else
    echo "Prepared only. Add --run to execute."
fi
