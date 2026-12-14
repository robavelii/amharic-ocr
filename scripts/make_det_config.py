"""Derive an Amharic page-detection config from stock PP-OCRv5 server det (DB).

    python scripts/make_det_config.py --data-dir out/pages_v1 --train out/pages_v1/train.txt \
        --val out/pages_v1/val.txt --save-dir runs/det --out configs/gen/det.yml
"""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "third_party/PaddleOCR/configs/det/PP-OCRv5/PP-OCRv5_server_det.yml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--pretrained", default=str(ROOT / "data/pretrained/PP-OCRv5_server_det_pretrained"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--amp", default="off", choices=["off", "O1", "O2"],
                    help="off by default: fp16 pushes DB DiceLoss past its loss<=1 assert")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    c = yaml.safe_load(BASE.read_text())
    g = c["Global"]
    g.update({
        "model_name": "amharic_server_det",
        "epoch_num": a.epochs,
        "save_model_dir": a.save_dir,
        "save_epoch_step": 10,
        "eval_batch_step": [0, a.eval_every],
        "pretrained_model": a.pretrained,
        "checkpoints": None,
        "distributed": False,
        "infer_img": None,
        "save_res_path": f"{a.save_dir}/predicts.txt",
    })
    if a.amp != "off":
        g.update(use_amp=True, amp_level=a.amp, amp_dtype="float16",
                 scale_loss=1024.0, use_dynamic_loss_scaling=True)
    c["Optimizer"]["lr"]["learning_rate"] = a.lr
    c["Optimizer"]["lr"]["warmup_epoch"] = 1

    tr = c["Train"]
    tr["dataset"]["data_dir"] = a.data_dir
    tr["dataset"]["label_file_list"] = [a.train]
    for t in tr["dataset"]["transforms"]:
        for k in ("MakeBorderMap", "MakeShrinkMap"):
            if k in t:
                t[k]["total_epoch"] = a.epochs  # was an anchor to epoch_num
    tr["loader"]["batch_size_per_card"] = a.bs
    tr["loader"]["num_workers"] = a.workers

    ev = c["Eval"]
    ev["dataset"]["data_dir"] = a.data_dir
    ev["dataset"]["label_file_list"] = [a.val]

    Path(a.out).write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
    print(f"wrote {a.out}: {a.epochs} epochs, bs {a.bs}, lr {a.lr}, amp {a.amp}")


if __name__ == "__main__":
    main()
