#!/usr/bin/env bash
# Re-run every evaluation and regenerate the executed notebook + demo video (final scene).
set -e
cd "$(dirname "$0")"
PY=~/.virtualenvs/Robot_Vision/bin/python
export DISPLAY=${DISPLAY:-:1}
echo "[1/5] perception evaluation"
$PY - <<'EOF'
import evaluation as E
from perception import Detector, Segmenter, PROMPTS_NAMES, PROMPTS_DESCRIPTIVE, W
for tag, w, pr in (("finetuned", W/"yoloe_lab_best.pt", None), ("zeroshot_names", W/"yoloe-11l-seg.pt", PROMPTS_NAMES),
                   ("zeroshot_descriptive", W/"yoloe-11l-seg.pt", PROMPTS_DESCRIPTIVE)):
    s, _, _ = E.evaluate_detector(Detector(w, prompts=pr), tag)
    print(tag, round(s["mAP50_mask"], 3), s["overall"], flush=True)
s, _ = E.evaluate_sam(Segmenter()); print("sam2", round(s["mean_iou"], 3), round(s["err3d_cm_median"], 2))
EOF
echo "[2/5] MolmoBot zero-shot"
$PY run_molmobot_eval.py
echo "[3/5] SmolVLA closed loop"
$PY run_smolvla_eval.py
echo "[4/5] notebook"
cd .. && $PY - <<'EOF'
import nbformat, time
from nbclient import NotebookClient
nb = nbformat.read("smart_lab_robot.ipynb", as_version=4)
t = time.time()
NotebookClient(nb, kernel_name="robot_vision", timeout=2400, resources={"metadata": {"path": "."}}, allow_errors=True).execute()
nbformat.write(nb, "smart_lab_robot.ipynb")
errs = [(i, o.get("ename"), o.get("evalue")[:200]) for i, c in enumerate(nb.cells) if c.cell_type == "code"
        for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("notebook", round(time.time() - t, 1), "s errors", errs)
EOF
echo "[5/5] video"
$PY package/make_video.py | grep -E "saved|segment"
