"""Derive an Amharic recognition config from the stock PP-OCRv5 server rec config.

    python scripts/make_rec_config.py --stage s1 --train out/synth_v1/train.txt \
        --val out/synth_v1/val.txt --data-dir out/synth_v1 --out configs/gen/rec_s1.yml

Stages differ in input width, because the backbones emit width/8 CTC time steps (in
training too, once scripts/patch_paddleocr.sh has run; upstream fixes training at 40 steps)
and CTC needs comfortably more steps than characters:
    s1    48x320  -> 40 steps,  labels <= 25 chars  (short synthetic lines)
    long  48x1920 -> 240 steps, labels <= 120 chars (Fidel typed lines are ~1750px wide at h=48)
"""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BASES = {  # both backbones emit width/8 CTC time steps (measured), so stages are shared
    "server": ROOT / "third_party/PaddleOCR/configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml",
    "mobile": ROOT / "third_party/PaddleOCR/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml",
    "v6_medium": ROOT / "third_party/PaddleOCR/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml",
}
PRETRAINED = {"server": "PP-OCRv5_server_rec", "mobile": "PP-OCRv5_mobile_rec", "v6_medium": "PP-OCRv6_medium_rec"}

STAGES = {
    "s1":   {"width": 320,  "max_len": 25,  "bs": 128, "epochs": 20, "lr": 5e-4},
    "long": {"width": 1920, "max_len": 120, "bs": 32,  "epochs": 20, "lr": 2e-4},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--model", choices=BASES, default="server")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train", nargs="+", required=True, help="label files (relative to --data-dir)")
    ap.add_argument("--ratio", nargs="+", type=float, help="sampling ratio per train label file")
    ap.add_argument("--val", required=True)
    ap.add_argument("--dict", default=str(ROOT / "dict/amharic_dict_v1.txt"))
    ap.add_argument("--pretrained", help="default: data/pretrained/PP-OCRv5_<model>_rec_pretrained")
    ap.add_argument("--checkpoint", help="resume/continue from this model (no .pdparams suffix)")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--bs", type=int)
    ap.add_argument("--lr", type=float, help="peak learning rate (default: the stage's)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--amp", default="O2", choices=["off", "O1", "O2"],
                    help="mixed precision; O2 measured 1.79x fp32 on the L40 for s1")
    ap.add_argument("--ds-width", action="store_true",
                    help="group batches by aspect ratio (label files need w,h columns: scripts/add_wh.py)")
    ap.add_argument("--max-w", type=int, default=3200, help="--ds-width: widest batch, px")
    ap.add_argument("--scan-degrade", type=float, default=0,
                    help="probability of scan-style damage on proclamation lines (paddle_ext/scan_degrade.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    st = dict(STAGES[a.stage])
    if a.epochs:
        st["epochs"] = a.epochs
    if a.bs:
        st["bs"] = a.bs
    if a.lr:
        st["lr"] = a.lr

    if not a.pretrained:
        a.pretrained = str(ROOT / f"data/pretrained/{PRETRAINED[a.model]}_pretrained")
    c = yaml.safe_load(BASES[a.model].read_text())
    g = c["Global"]
    g.update({
        "model_name": f"amharic_{a.model}_rec_{a.stage}",
        "save_epoch_step": 1,
        "epoch_num": st["epochs"],
        "save_model_dir": a.save_dir,
        "eval_batch_step": [0, a.eval_every],
        "character_dict_path": a.dict,
        "max_text_length": st["max_len"],
        "use_space_char": True,
        "distributed": False,
        "pretrained_model": None if a.checkpoint else a.pretrained,
        "checkpoints": None,
        "save_res_path": f"{a.save_dir}/predicts.txt",
        "d2s_train_image_shape": [3, 48, st["width"]],
        "infer_img": None,
    })
    if a.amp != "off":
        g.update(use_amp=True, amp_level=a.amp, amp_dtype="float16",
                 scale_loss=1024.0, use_dynamic_loss_scaling=True)
    if a.checkpoint:  # continue training from earlier stage weights (fresh optimizer)
        g["pretrained_model"] = a.checkpoint
    c["Optimizer"]["lr"]["learning_rate"] = st["lr"]
    c["Optimizer"]["lr"]["warmup_epoch"] = 1  # mobile ships with 5, longer than our whole run

    for h in c["Architecture"]["Head"]["head_list"]:
        if "NRTRHead" in h:
            h["NRTRHead"]["max_text_length"] = st["max_len"]

    tr = c["Train"]
    tr["dataset"]["data_dir"] = a.data_dir
    tr["dataset"]["label_file_list"] = a.train
    if a.ratio:
        tr["dataset"]["ratio_list"] = a.ratio
    if a.scan_degrade:  # right after DecodeImage, so RecConAug's extra lines get it too (ext_op_transform_idx 2)
        ts = tr["dataset"]["transforms"]
        assert "DecodeImage" in ts[0], ts[0]
        ts.insert(1, {"ScanDegrade": {"prob": a.scan_degrade, "match": ["proclamations"]}})
        tr["dataset"]["ext_op_transform_idx"] = 2
    for t in tr["dataset"]["transforms"]:
        if "RecConAug" in t:
            t["RecConAug"]["image_shape"] = [48, st["width"], 3]
            t["RecConAug"]["max_text_length"] = st["max_len"]
    s = tr["sampler"]
    # long lines at h=32 can get fewer CTC steps (width/8) than characters, so skip it there
    heights = [32, 48, 64] if a.stage == "s1" else [48, 64]
    s["scales"] = [[st["width"], h] for h in heights]
    s["first_bs"] = st["bs"]
    if a.ds_width:
        tr["dataset"]["ds_width"] = True
        s["max_w"] = a.max_w
    tr["loader"]["batch_size_per_card"] = st["bs"]
    tr["loader"]["num_workers"] = a.workers

    ev = c["Eval"]
    ev["dataset"]["data_dir"] = a.data_dir
    ev["dataset"]["label_file_list"] = [a.val]
    for t in ev["dataset"]["transforms"]:
        if "RecResizeImg" in t:
            t["RecResizeImg"]["image_shape"] = [3, 48, st["width"]]
    ev["loader"]["batch_size_per_card"] = st["bs"]

    Path(a.out).write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
    print(f"wrote {a.out}: {st['width']}px, max_len {st['max_len']}, bs {st['bs']}, {st['epochs']} epochs")


if __name__ == "__main__":
    main()
