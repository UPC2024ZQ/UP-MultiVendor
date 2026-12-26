# Sourced by scripts/mlu590.sh after validating the model and the four cards.
ro "$repo" /up-src
ro "$old/resnet50-mlu590/packages" /up-deps
cp "$repo/configs/mlu590/$model.yaml" "$out/experiment.yaml"
paths=/up-src:/up-deps
if [[ $stage != efficiency ]]; then args+=(-e UP_MLU590_MFU_DIR=/job); fi
case "$model" in
    resnet50)
        if [[ $stage != efficiency ]]; then
            [[ -s build/mlu590/bn_relu.so ]]
            args+=(-e UP_MLU590_RESNET_HI=1)
        fi
        ;;
    detr-r50)
        ro "$old/detr-r50-mlu590/verified-cache" /torch-cache
        [[ -s build/mlu590/g.so ]]
        variant=G
        if [[ $stage == efficiency ]]; then
            [[ -s build/mlu590/pad_rows.so ]]
            variant=J
        fi
        args+=(-e UP_MLU590_DETR="$variant" -e TORCH_HOME=/torch-cache -e DETR_SOURCE=/up-src/up/tasks/det/plugins/detr/official)
        ;;
    yolo26s)
        [[ -s build/mlu590/fused.so && -s build/mlu590/tal.so ]]
        ro "$work/yolo26-detect-557e95b" /yolo26-detect
        ro "$work/weights/yolo26s-objv1-150.pt" /weights/yolo26s-objv1-150.pt
        ro "$old/mlu-acceptance-7CYdYwtx/yolo-deps" /yolo-deps
        ro "${YOLO11N:-$repo/weights/yolo11n.pt}" /job/yolo11n.pt
        paths=/up-src:/yolo-deps:/up-deps
        args+=(-e UP_YOLO26_FP16_NECK=1 -e UP_YOLO26_REDUCE_COPIES=1
               -e UP_YOLO26_BATCH_UPDATE=1 -e UP_YOLO26_GROUPED_MUON=1
               -e UP_YOLO26_TAL_LIB=/up-src/build/mlu590/tal.so
               -e UP_YOLO26_BNSILU_LIB=/up-src/build/mlu590/fused.so
               -e YOLO26_DETECT_SOURCE=/yolo26-detect -e OBJECTS365_WEIGHTS=/weights/yolo26s-objv1-150.pt)
        ;;
esac
args+=(-e PYTHONPATH="$paths" -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
       "${TRAIN_IMAGE:-zhangqiao-mlu590-classification:1.0}" bash -ec '
    source /torch/venv3/pytorch/bin/activate
    python -u /up-src/tools/mlu590/train.py /job/experiment.yaml --up-root /up-src')
