#!/bin/bash
cd ~/hw4 || exit 1
export PYTHONUNBUFFERED=1
PY=python3; L=~/hw4/run_logs; T=$L/timeline.txt
mark() { echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> $T; }
mark mnist_retry_begin
mark mnist_train_start
(cd a3_agent/code && $PY train.py ../results/configs/mnist_fm_vit_epoch30.yaml) > $L/train_mnist_fm_vit.log 2>&1
mark mnist_train_end
E3=$(ls -d a3_agent/logs/mnist_fm_vit_epoch30_* | tail -1)
(cd a3_agent/code && $PY ~/hw4/sample_time.py ../results/configs/mnist_fm_vit_epoch30.yaml ../logs/$(basename $E3)/epoch_029.pth.tar ../results/sample_grid_final_10per_class.png ../results/sampling_time.json) > $L/sample_time.log 2>&1
mark sampling_end
mark MNIST_ALL_DONE
