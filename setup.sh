#!/bin/bash
# one-time VM setup; no model code is changed here
set -e
cd ~/hw4
mkdir -p shared && tar -xf a2_data.tar -C shared && mkdir -p shared/a2data && mv shared/VOCdevkit shared/trainval.json shared/test.json shared/a2data/
mkdir -p shared/a3data && tar -xf a3_data.tar -C shared/a3data
for d in a2_base a2_agent; do
  mkdir -p $d/logs $d/pretrained
  tar -xf $d.tar -C $d            # unpacks code/
  cp pre/det_voc_res18.pth.tar pre/det_voc_res18.yaml $d/pretrained/
  ln -sfn ~/hw4/shared/a2data $d/data
done
mkdir -p a3_agent/logs a3_agent/results/configs && tar -xf a3_agent.tar -C a3_agent
ln -sfn ~/hw4/shared/a3data a3_agent/data
mkdir -p ~/.cache/torch/hub/checkpoints && cp resnet18-f37072fd.pth ~/.cache/torch/hub/checkpoints/
pip install --quiet pycocotools tensorboard pyyaml scipy tqdm pillow matplotlib 2>&1 | tail -2
sudo apt-get update -qq && sudo apt-get install -y -qq fonts-freefont-ttf >/dev/null 2>&1 || true
python3 -c "import torch;print(torch.__version__, torch.cuda.is_available())"
