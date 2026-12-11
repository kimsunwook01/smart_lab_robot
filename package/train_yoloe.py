"""Fine-tune YOLOE-11L-seg on the auto-labelled MuJoCo lab dataset (optional step in the plan).

Usage: python package/train_yoloe.py [epochs]
Result: runs/yoloe_lab/weights/best.pt  (copied to weights/yoloe_lab_best.pt)
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    model = YOLOE(str(ROOT / "weights" / "yoloe-11l-seg.pt"))
    model.train(data=str(ROOT / "datasets" / "lab_seg" / "data.yaml"), epochs=epochs, imgsz=640, batch=16,
                close_mosaic=5, optimizer="AdamW", lr0=1e-3, warmup_bias_lr=0.0, weight_decay=0.025,
                momentum=0.9, workers=8, device=0, trainer=YOLOEPESegTrainer, seed=0, deterministic=False,
                project=str(ROOT / "runs"), name="yoloe_lab", exist_ok=True, plots=True, verbose=False)
    best = ROOT / "runs" / "yoloe_lab" / "weights" / "best.pt"
    shutil.copy(best, ROOT / "weights" / "yoloe_lab_best.pt")
    print("saved", ROOT / "weights" / "yoloe_lab_best.pt")
