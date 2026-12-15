#!/bin/bash
# Runs every HW4 experiment, one after another, on one GPU. Unmodified default configs.
cd ~/hw4 || exit 1
export PYTHONUNBUFFERED=1
PY=python3
L=~/hw4/run_logs; mkdir -p $L
T=$L/timeline.txt
mark() { echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> $T; }
nvidia-smi > $L/nvidia_smi.txt 2>&1; $PY -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0))" > $L/versions.txt 2>&1
mark begin

ev() { # name, dir  [extra args]
  n=$1; d=$2; shift 2
  mark ${n}_start
  (cd $d/code && $PY eval_det.py ../pretrained/det_voc_res18.yaml ../pretrained/det_voc_res18.pth.tar "$@") > $L/$n.log 2>&1
  mark ${n}_end
}
# ---- Part I: evaluation of both implementations with the same HW2 checkpoint (order B A A B) ----
ev eval_baseline_run1 a2_base
ev eval_agent_run1    a2_agent
ev eval_agent_run2    a2_agent
ev eval_baseline_run2 a2_base
# detections (visualization) from the same test images
ev viz_baseline a2_base -v
ev viz_agent    a2_agent -v

# ---- Part I: train the AI-assisted detector once with the default configuration ----
mark fcos_train_start
(cd a2_agent/code && $PY train_det.py ./configs/det_voc_fcos.yaml) > $L/train_fcos.log 2>&1
mark fcos_train_end
EXP=$(ls -d a2_agent/logs/det_voc_fcos_* | tail -1)
mark fcos_eval_start
(cd a2_agent/code && $PY eval_det.py ./configs/det_voc_fcos.yaml ../logs/$(basename $EXP)) > $L/eval_fcos_trained.log 2>&1
mark fcos_eval_end
(cd a2_agent/code && $PY eval_det.py ./configs/det_voc_fcos.yaml ../logs/$(basename $EXP) -v) > $L/viz_fcos_trained.log 2>&1
mark fcos_viz_end

# ---- Part II: flow matching + ViT on MNIST, 30 epochs, default command ----
mark mnist_train_start
(cd a3_agent/code && $PY train.py ../results/configs/mnist_fm_vit_epoch30.yaml) > $L/train_mnist_fm_vit.log 2>&1
mark mnist_train_end
E3=$(ls -d a3_agent/logs/mnist_fm_vit_epoch30_* | tail -1)
(cd a3_agent/code && $PY ~/hw4/sample_time.py ../results/configs/mnist_fm_vit_epoch30.yaml ../logs/$(basename $E3)/epoch_029.pth.tar ../results/sample_grid_final_10per_class.png ../results/sampling_time.json) > $L/sample_time.log 2>&1
mark sampling_end
mark ALL_DONE
