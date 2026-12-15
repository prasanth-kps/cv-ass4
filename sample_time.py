# usage: python sample_time.py CONFIG CKPT OUT_PNG OUT_JSON   (run from the HW3 code/ folder)
import sys, time, json, torch
from torchvision.utils import save_image
from libs import load_config
from libs.models import build_model
from libs.datasets import build_dataset
cfg = load_config(sys.argv[1])
_, nc, shape = build_dataset(cfg["dataset"]["name"], "test", cfg["dataset"]["data_folder"])
cfg["model"]["num_classes"] = nc; cfg["model"]["img_shape"] = shape
dev = torch.device(cfg["devices"][0])
model = build_model(cfg["model_type"], cfg["model"]).to(dev).eval()
ck = torch.load(sys.argv[2], map_location=dev, weights_only=True)
model.load_state_dict(ck["state_dict_ema"])
torch.manual_seed(0)
def run(per_class, bs):
    labels = torch.arange(nc).repeat(per_class).to(dev)
    outs = []
    torch.cuda.synchronize(); t = time.time()
    for ch in labels.split(bs): outs.append(model.generate(ch).cpu())
    torch.cuda.synchronize(); return torch.cat(outs), time.time() - t
run(1, 20)  # warm-up
res = {"nfe": cfg["model"]["timesteps"], "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
imgs, dt = run(10, 20); res["grid_100"] = {"images": len(imgs), "seconds": dt, "batch": 20}
save_image(imgs, sys.argv[3], nrow=nc)
imgs, dt = run(100, 50); res["imgs_1000"] = {"images": len(imgs), "seconds": dt, "batch": 50}
json.dump(res, open(sys.argv[4], "w"), indent=1); print(res)
