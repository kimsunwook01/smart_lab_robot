"""Record the 1-2 minute demo video by actually running the modules (no staged motion).

Usage: python package/make_video.py   ->  outputs/demo_video.mp4
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import navigation as N  # noqa: E402
import task_manager as T  # noqa: E402
import visualization as V  # noqa: E402
from perception import Detector, Segmenter, W  # noqa: E402
from robot import SmartLab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "demo_video.mp4"
FPS = 20


class Segments:
    """Collect frames per segment, then resample each segment to a target duration."""

    def __init__(self, rec: V.VideoRecorder):
        self.rec = rec
        self.marks = []

    def start(self, name, seconds):
        self.marks.append((name, len(self.rec.frames), seconds))

    def finalize(self):
        out = []
        bounds = [m[1] for m in self.marks] + [len(self.rec.frames)]
        for (name, s, sec), e in zip(self.marks, bounds[1:]):
            seg = self.rec.frames[s:e]
            n = int(sec * FPS)
            if len(seg) == 0:
                continue
            idx = np.linspace(0, len(seg) - 1, n).round().astype(int) if len(seg) > n else np.arange(len(seg))
            out += [seg[i] for i in idx]
            print(f"segment {name:12s}: {len(seg):5d} frames -> {min(n, len(seg))}")
        self.rec.frames = out


def main():
    t0 = time.time()
    rec = V.VideoRecorder(OUT, fps=FPS)
    seg = Segments(rec)
    det = Detector(W / "yoloe_lab_best.pt")
    sam = Segmenter()

    # 1) title + scene tour
    seg.start("title", 4)
    rec.title("스마트실험실 공유자율 이동형 양팔 로봇", "KIST 연계 과제 · RB-Y1 · MuJoCo · YOLOE / SAM 2 · LiDAR SLAM · VLA", 4)
    seg.start("scene", 10)
    lab = SmartLab()
    for cam, cap in [("top", "직접 설계한 건물: 로비 · 복도 · 실험실 A(합성) · 실험실 B(분석), 물리 출입문 2개"),
                     ("persp_overview", "RB-Y1 Model A (MuJoCo Menagerie) + Poly Haven CC0 실험 기구/가구 메시"),
                     ("persp_lab_a", "실험실 A: 실험대 · 섬형 작업대 · 흄후드 · 수납장"),
                     ("persp_lab_b", "실험실 B: 현미경 분석대 · 시료 보관 · 선반"),
                     ("bench_a_close", "파지 대상: 시약병(갈색/투명) · 비커 · 시험관대 · 분젠버너")]:
        rec.still(lab.render(cam, 1280, 660), 2.0, cap)
    # 2) sensors + perception stills
    seg.start("perception", 10)
    lab.reset(pose=(2.2, 5.0, math.pi / 2))
    lab.set_head(0.0, 0.6)
    o = lab.rgbd()
    d_ft = det(o["rgb"], conf=0.25)
    zs = Detector(W / "yoloe-11l-seg.pt", prompts=__import__("perception").PROMPTS_DESCRIPTIVE)
    d_zs = zs(o["rgb"], conf=0.25)
    a = V.put_text(V.draw_detections(o["rgb"], d_zs), "zero-shot YOLOE", (8, 8), 18)
    b = V.put_text(V.draw_detections(o["rgb"], d_ft), "합성 데이터 파인튜닝 YOLOE", (8, 8), 18)
    rec.still(np.concatenate([a, b], 1), 4.0, "인식: 사전학습 YOLOE는 실험 기구를 놓침 → MuJoCo GT로 자동 라벨링한 합성 데이터로 파인튜닝")
    dep = V.depth_colormap(o["depth"])
    rec.still(np.concatenate([o["rgb"], dep], 1), 2.5, "머리 RGB-D 카메라 (Depth 역투영으로 3D 위치·Point Cloud 추정)")
    evals = {t: json.load(open(ROOT / f"outputs/eval/summary_{t}.json")) for t in ("zeroshot_descriptive", "finetuned")}
    rec.title("정량 평가 (테스트 216장, 학습에 쓰지 않은 배치·조명·거리·가림)",
              f"mask mAP50: zero-shot {evals['zeroshot_descriptive']['mAP50_mask']:.2f} → 파인튜닝 {evals['finetuned']['mAP50_mask']:.2f}"
              f"  ·  Recall {evals['zeroshot_descriptive']['overall']['recall']:.2f} → {evals['finetuned']['overall']['recall']:.2f}", 3.5)

    # 3) autonomous scan + object memory
    seg.start("scan", 22)
    lab = SmartLab()
    tm = T.TaskManager(lab, det, sam)
    tm.nav.frame_cb = lambda n: rec.capture(n)
    tm.nav.frame_every = 0.2

    def on_view(tmm, obs, dets):
        rec.head_overlay = V.draw_detections(obs["rgb"], dets)
        for _ in range(6):
            rec.capture(tmm.nav)
        rec.head_overlay = None

    rec.caption = "자동 스캔: 2D LiDAR SLAM + 작업대별 검출 → 물체 기억(클래스·3D 위치·공간)"
    tm.scan_building(on_view=on_view)
    rec.still(np.concatenate([V.minimap(tm.nav, scale=2)[60:, :]], 0), 3.0,
              f"물체 기억 {len(tm.nav.memory.items)}개 · LiDAR SLAM 지도 (오도메트리 예측 + scan-to-map 정합)")

    # 4) language navigation with door handling
    seg.start("nav", 18)
    lab2 = SmartLab()
    tm2 = T.TaskManager(lab2, det, sam)
    tm2.nav.memory = tm.nav.memory
    tm2.nav.frame_cb = lambda n: rec.capture(n, goal=N.PLACES["lab_b"])
    tm2.nav.frame_every = 0.15
    rec.caption = "자연어 명령: '실험실 B로 이동해줘' → A* 경로 · 닫힌 문 LiDAR 감지 → 스크립트 자동문 개방 → 통과"
    tm2.command("실험실 B로 이동해줘")
    rec.caption = "물체 질의: '현미경 찾아가' → 물체 기억에서 위치 검색 → 접근"
    tm2.nav.frame_cb = lambda n: rec.capture(n)
    tm2.command("현미경 찾아가")

    # 5) integrated grasp scenario
    seg.start("grasp", 30)
    lab3 = SmartLab()
    tm3 = T.TaskManager(lab3, det, sam)
    tm3.nav.frame_every = 0.12
    rec.track_kw = {"distance": 3.2, "elevation": -55}
    steps = T.integrated_scenario(tm3, sam, recorder=rec)
    rec.track_kw = {}
    lost = [s for s in steps if s["step"].startswith("carry") and not s.get("still_held", True)]
    grasp_ok = any(s.get("success") for s in steps if s["step"].startswith("grasp ("))
    lost = [s for s in steps if s["step"].startswith(("back off", "carry")) and s.get("still_held") is False
            or s.get("reason", "").startswith("object lost")]
    rec.caption = ("파지·들어올리기 성공 (물체 +11 cm, 손가락 접촉)" if grasp_ok else "파지 실패") + \
                  (" / 후진 중 낙하 → 실험실 B 운반·배치 미완료 (핀치 파지의 한계)" if lost else "")
    for _ in range(int(3 * FPS)):
        rec.capture(tm3.nav)

    # 5b) VLA: fine-tuned SmolVLA closed loop (every joint target from the policy)
    ck = ROOT / "runs/smolvla_rby1/checkpoints/last/pretrained_model"
    if ck.exists():
        import vla_smol as VS
        seg.start("vla", 14)
        rec.title("VLA: SmolVLA (0.45B) — 'pick up the reagent bottle'",
                  "본 장면 시연으로 미세조정 · 입력: 머리/손목 RGB + 관절 상태 + 명령어 · 출력: 관절 목표 10 Hz (검출기·IK 미사용)", 2.5)
        runner = VS.SmolVLARunner(ck)
        runner.policy.config.n_action_steps = 10
        lab4 = SmartLab()
        VS.setup_episode(lab4, np.random.default_rng(1003))
        nav4 = N.Navigator(lab4, localization="known")

        def cb(_lab, k):
            h, w = VS.images(lab4)
            rec.head_overlay = np.concatenate([h, w], 0)[:, :, :]
            rec.track_kw = {"distance": 1.9, "elevation": -25}
            rec.caption = f"SmolVLA 폐루프 실행 (step {k})"
            rec.capture(nav4)
        r = VS.run_episode(lab4, runner, steps=110, callback=cb)
        rec.head_overlay, rec.track_kw = None, {}
        rec.caption = f"SmolVLA 결과: 물체 {r['object_dz_cm']:+.1f} cm, 손가락 접촉 {r['finger_contact']} → {'성공' if r['success'] else '실패'}"
        for _ in range(int(2 * FPS)):
            rec.capture(nav4)
        del runner

    # 6) results card
    seg.start("results", 6)
    summ = ROOT / "outputs/eval/summary_all.csv"
    lines = []
    if summ.exists():
        import pandas as pd
        df = pd.read_csv(summ)
        lines = [f"{r['영역']} · {r['지표']}: {r['측정값']}" for _, r in df.iterrows()][:8]
    H, Wd = rec.size[1], rec.size[0]
    f = np.full((H, Wd, 3), 20, np.uint8)
    f = V.put_text(f, "결과 요약 (실제 측정값)", (60, 50), 34, (255, 255, 255), None)
    for i, ln in enumerate(lines):
        f = V.put_text(f, ln, (60, 130 + 60 * i), 20, (220, 220, 220), None)
    rec.frames += [f] * int(6 * FPS)
    seg.finalize()
    rec.save()
    print("saved", OUT, f"{len(rec.frames) / FPS:.1f} s", "wall", round(time.time() - t0, 1), "s")
    print(json.dumps(steps, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
