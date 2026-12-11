"""Light-weight task manager (finite-state machine) that connects perception, memory and navigation.

States: IDLE -> PLANNING -> NAVIGATING (-> DOOR) -> SCANNING/PERCEIVING -> DONE | FAILED.
Every transition is logged so the notebook can show which module was in control.
"""
from __future__ import annotations

import math
import time

import numpy as np

import navigation as N
from perception import Detector, localize

# Scan viewpoints: (drive-pose x, y, yaw, head tilt, label)
SCAN_ROUTE = [
    ("corridor", (6.25, 8.4, math.pi / 2, 0.35)),
    ("lab_a", (2.5, 8.2, math.pi / 2, 0.62)),        # main bench, north wall
    ("lab_a", (2.2, 7.45, -math.pi / 2, 0.62)),      # island bench from the north
    ("lab_a", (3.8, 5.65, -math.pi / 2, 0.45)),      # fume hood work surface
    ("lab_b", (10.0, 8.2, math.pi / 2, 0.62)),       # analysis bench (microscopes)
    ("lab_b", (10.3, 7.45, -math.pi / 2, 0.62)),     # island bench from the north
]
HEAD_PANS = (-0.45, 0.0, 0.45)


class TaskManager:
    def __init__(self, lab, detector: Detector | None = None, segmenter=None, nav: N.Navigator | None = None):
        self.lab = lab
        self.nav = nav or N.Navigator(lab)
        self.detector = detector
        self.segmenter = segmenter
        self.state = "IDLE"
        self.events = []
        self.perception_log = []

    # ------------------------------------------------------------------ FSM helpers
    def _set(self, state, **info):
        self.state = state
        self.events.append({"t": round(self.lab.data.time, 1), "state": state, **info})
        # live-viewer caption (ASCII only: MuJoCo's viewer font has no Hangul)
        parts = [f"{k}={v}" for k, v in info.items() if str(v).isascii()]
        self.lab.viewer_caption = f"[{state}] " + ", ".join(parts)[:110]

    # ------------------------------------------------------------------ perception -> memory
    def perceive(self, min_conf=0.45, cam="head_rgbd"):
        """Detect objects in the current head image and write them into the object memory."""
        self._set("PERCEIVING", cam=cam)
        o = self.lab.rgbd(cam)
        K = self.lab.camera_intrinsics(cam)
        pos, R = self.nav.camera_pose(cam)       # map frame (SLAM pose x kinematics)
        dets = self.detector(o["rgb"], conf=min_conf)
        added = []
        for d in dets:
            loc = localize(d["mask"], o["depth"], K, pos, R)
            if loc is None or np.linalg.norm(loc["center"] - pos) > 4.0:
                continue
            item = self.nav.memory.update(d["cls"], loc["center"], d["conf"], self.lab.data.time,
                                          box=d["box"], mask_area=int(d["mask"].sum()), cam=cam)
            added.append((item.id, d["cls"], round(d["conf"], 2)))
        self.perception_log.append({"t": round(self.lab.data.time, 1), "n_det": len(dets), "items": added,
                                    "latency_ms": round(self.detector.last_ms, 1)})
        return o, dets

    def scan_building(self, route=SCAN_ROUTE, pans=HEAD_PANS, on_view=None):
        """Autonomous scan along waypoints: builds the occupancy grid (LiDAR SLAM by default) and the
        semantic object memory from real detections."""
        self._set("SCANNING", n_viewpoints=len(route))
        for room, (x, y, yaw, tilt) in route:
            self._set("NAVIGATING", goal=[x, y], room=room)
            if not self.nav.goto((x, y), final_yaw=yaw):
                self._set("FAILED", reason="viewpoint unreachable", goal=[x, y])
                continue
            for pan in pans:
                self.lab.set_head(pan, tilt, wait=False)
                self.nav.wait(0.6)
                o, dets = self.perceive()
                if on_view is not None:
                    on_view(self, o, dets)
            self.lab.set_head(0.0, 0.35, wait=False)
        self._set("DONE", task="scan")

    # ------------------------------------------------------------------ language commands
    def command(self, text: str):
        parsed = N.parse_command(text)
        self._set("PLANNING", command=text, parsed=str(parsed))
        if parsed is None:
            self._set("FAILED", reason="command not understood")
            return False
        kind, arg = parsed
        if kind == "place":
            goal = N.PLACES[arg]
        elif kind == "xy":
            goal = arg
        else:  # object search in memory -> go in front of the closest matching object
            items = self.nav.memory.query(cls=arg)
            if not items:
                self._set("FAILED", reason=f"no '{arg}' in memory")
                return False
            x0, y0, _ = self.nav.pose()
            it = min(items, key=lambda i: math.hypot(i.pos[0] - x0, i.pos[1] - y0))
            goal = self.standoff(it.pos)
            self._set("PLANNING", target_object=it.id, cls=it.cls, room=it.room, pos=np.round(it.pos, 2).tolist())
        self._set("NAVIGATING", goal=np.round(goal, 2).tolist())
        ok = self.nav.goto(goal)
        if ok and kind == "object":
            self.nav.rotate_to(math.atan2(it.pos[1] - goal[1], it.pos[0] - goal[0]))
        self._set("DONE" if ok else "FAILED", command=text)
        return ok

    def standoff(self, obj_pos, dist=0.85):
        """Free pose in front of an object (on the robot side of the bench), found on the occupancy grid."""
        best, bd = None, 1e9
        for ang in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            for r in (dist, dist + 0.25, dist + 0.5):
                p = np.array([obj_pos[0] + r * math.cos(ang), obj_pos[1] + r * math.sin(ang)])
                q = N.nearest_free(self.nav.grid, p, max_search=0.05)
                if q is None:
                    continue
                if N.room_of(*q) != N.room_of(*obj_pos[:2]):
                    continue
                # must be reachable on the current map (straight-line access from the room's door side)
                if N.plan_astar(self.nav.grid, N.DOOR_INSIDE.get(_door_of(N.room_of(*q)), self.nav.pose())[:2], q,
                                unknown_ok=False) is None:
                    continue
                score = r
                if score < bd:
                    best, bd = np.array(q), score
            if best is not None and bd <= dist + 1e-6:
                break
        return best if best is not None else np.array(obj_pos[:2])


def _door_of(room):
    for d, v in N.scene.DOORS.items():
        if v["room"] == room:
            return d
    return None


def memory_accuracy(lab, memory: N.ObjectMemory, classes, radius=0.2):
    """Compare the object memory with GT object positions (evaluation only)."""
    gt = []
    for name, o in lab.objects.items():
        if o["cls"] in classes:
            c = lab.data.body(name).xpos.copy()
            c[2] += 0.5 * o["size"][2]
            gt.append((name, o["cls"], c))
    used, tp, errs, rows = set(), 0, [], []
    for it in memory.items:
        best, bd = None, radius
        for j, (name, cls, c) in enumerate(gt):
            if j in used or cls != it.cls:
                continue
            dd = float(np.linalg.norm(it.pos[:2] - c[:2]))
            if dd < bd:
                best, bd = j, dd
        if best is not None:
            used.add(best)
            tp += 1
            errs.append(float(np.linalg.norm(it.pos - gt[best][2])))
        rows.append({"id": it.id, "class": it.cls, "matched_gt": gt[best][0] if best is not None else None,
                     "err_cm": round(100 * errs[-1], 1) if best is not None else None})
    missed = [gt[j][0] for j in range(len(gt)) if j not in used]
    return {"n_memory": len(memory.items), "n_gt": len(gt), "tp": tp,
            "precision": tp / max(len(memory.items), 1), "recall": tp / max(len(gt), 1),
            "median_err_cm": float(100 * np.median(errs)) if errs else None, "missed": missed}, rows


# ---------------------------------------------------------------------- integrated scenario
def _home_q(lab, side):
    import manipulation as M
    import robot
    ik = M.IK(lab, side)
    q = []
    for j in ik.jid:
        a = ik.act[j]
        name = __import__("mujoco").mj_id2name(lab.model, __import__("mujoco").mjtObj.mjOBJ_ACTUATOR, a)
        q.append({**robot.ARM_HOME, **robot.TORSO_HOME}.get(name, 0.0))
    return np.array(q)


def integrated_scenario(tm: TaskManager, seg, recorder=None, target_cls="reagent bottle", target_index=None,
                        place_room="lab_b", side="r"):
    """Lobby -> Lab A (door) -> detect -> user target -> grasp -> carry -> Lab B -> place.
    Returns a step-by-step result log; each step reports what actually happened."""
    import manipulation as M
    from perception import localize
    lab, nav = tm.lab, tm.nav
    out = []
    cb = None
    if recorder is not None:
        nav.frame_cb = lambda n: recorder.capture(n)
        cb = lambda _lab: recorder.capture(nav)

    en = {"①": "1) NL command 'go to Lab A' -> A* + door detection -> automatic door",
          "②": "2) observe bench: fine-tuned YOLOE + RGB-D 3D localisation",
          "③": "3) dock at the bench -> drag box (SAM 2) -> grasp candidates",
          "④": "4) execute grasp: IK (torso 3 + arm 7 DOF) + position control -> lift",
          "⑤": "5) carry to Lab B", "⑥": "6) place on the Lab B bench"}

    def caption(t):
        if recorder is not None:
            recorder.caption = t
        lab.viewer_caption = "[SCENARIO] " + en.get(t[:1], "")

    # 1) language command -> Lab A
    caption("① 자연어 명령: '실험실 A로 이동해줘'  (A* + 문 감지 → 자동문 개방)")
    ok = tm.command("실험실 A로 이동해줘")
    out.append({"step": "navigate to Lab A", "ok": ok})
    if not ok:
        return out
    # 2) look at the island bench and detect
    bench = "bench_a2"
    bxy = np.array(lab.objects[bench]["pos"][:2])
    caption("② 작업대 관측: YOLOE(파인튜닝) 검출 + RGB-D 3D 위치")
    view = (bxy[0], bxy[1] + 0.47 + 0.95)
    nav.goto(view, final_yaw=-math.pi / 2)
    lab.set_head(0.0, 0.62, wait=False)
    nav.wait(0.8)
    o, dets = tm.perceive(min_conf=0.45)
    K = lab.camera_intrinsics("head_rgbd")
    cp, cR = lab.camera_pose("head_rgbd")
    cands = []
    for d in dets:
        if d["cls"] != target_cls:
            continue
        loc = localize(d["mask"], o["depth"], K, cp, cR)
        if loc is not None:
            cands.append((d, loc))
    if recorder is not None:
        from visualization import draw_detections
        recorder.head_overlay = draw_detections(o["rgb"], dets)
        for _ in range(int(1.5 * recorder.fps)):
            recorder.capture(nav)
        recorder.head_overlay = None
    out.append({"step": "detect", "n_det": len(dets), f"n_{target_cls}": len(cands)})
    if not cands:
        return out
    # user choice: default = the target nearest to the bench edge on the robot side (easiest to reach)
    cands.sort(key=lambda c: -c[1]["center"][1])
    d0, loc0 = cands[target_index or 0]
    out.append({"step": "user target", "cls": d0["cls"], "conf": round(d0["conf"], 2),
                "est_pos": np.round(loc0["center"], 3).tolist()})
    # 3) drive to the grasp stand pose (real driving), re-perceive, SAM 2, grasp candidates
    caption("③ 파지 위치로 이동 → 드래그 영역(SAM 2) → 파지 후보 생성·선별")
    sx, sy, syaw = M.stand_pose_for(bxy, loc0["center"][:2], side)
    axle = (sx + 0.228 * math.cos(syaw), sy + 0.228 * math.sin(syaw))
    nav.dock(axle, syaw)
    lab.set_head(0.25 if side == "r" else -0.25, 0.9, wait=False)
    nav.wait(0.8)
    o2 = lab.rgbd()
    K = lab.camera_intrinsics("head_rgbd")
    cp, cR = lab.camera_pose("head_rgbd")
    dets2 = tm.detector(o2["rgb"], conf=0.4)
    best = None
    for d in dets2:
        l = localize(d["mask"], o2["depth"], K, cp, cR)
        if l is not None and d["cls"] == target_cls:
            dist = np.linalg.norm(l["center"][:2] - loc0["center"][:2])
            if best is None or dist < best[0]:
                best = (dist, d)
    if best is None:
        out.append({"step": "re-detect", "ok": False})
        return out
    res, g, a = None, None, None
    for attempt in range(1, 4):
        if attempt > 1:   # re-perceive after a failed attempt (the object may have moved)
            M.release_and_home(lab, side, callback=cb)
            M.IK(lab, side).move(np.array([lab.data.ctrl[M.IK(lab, side).act[j]] * 0 for j in M.IK(lab, side).jid])
                                 + _home_q(lab, side), 2.0, cb)
            lab.set_head(0.25 if side == "r" else -0.25, 0.9, wait=False)
            nav.wait(0.8)
            o2 = lab.rgbd()
            dets2 = tm.detector(o2["rgb"], conf=0.4)
            best = None
            for d in dets2:
                l = localize(d["mask"], o2["depth"], K, cp, cR)
                if l is not None and d["cls"] == target_cls:
                    dist = np.linalg.norm(l["center"][:2] - loc0["center"][:2])
                    if dist < 0.15 and (best is None or dist < best[0]):
                        best = (dist, d)
            if best is None:
                out.append({"step": f"re-detect (attempt {attempt})", "ok": False})
                break
        a = M.assist_from_box(lab, seg, o2["rgb"], o2["depth"], best[1]["box"], side)
        feas = [c for c in a["cands"] if c.feasible]
        out.append({"step": f"grasp candidates (attempt {attempt})", "n": len(a["cands"]), "feasible": len(feas)})
        if recorder is not None and attempt == 1:
            from visualization import draw_grasps, draw_mask
            img = draw_grasps(draw_mask(o2["rgb"], a["mask"], best[1]["box"]), a["cands"], K, cp, cR, highlight=0)
            recorder.head_overlay = img
            for _ in range(int(2.0 * recorder.fps)):
                recorder.capture(nav)
            recorder.head_overlay = None
        if not feas:
            break
        g = feas[min(attempt - 1, len(feas) - 1)]
        # identify the physical body only for the success check (evaluation)
        body = min((n for n, ob in lab.objects.items() if ob["movable"]),
                   key=lambda n: np.linalg.norm(lab.data.body(n).xpos[:2] - a["loc"]["center"][:2]))
        caption(f"④ 파지 후보 실행 (시도 {attempt}): IK(몸통 3 + 팔 7 DOF) + 위치 제어 → 집어 올리기")
        lab.set_head(0.0, 0.35, wait=False)
        res = M.execute_grasp(lab, g, side, obj_body=body, callback=cb)
        out.append({"step": f"grasp (attempt {attempt})", "target_body(eval)": body, **res})
        if res.get("success"):
            break
    if not (res and res.get("success")):
        return out
    table_z = a["geom"]["table_z"]
    grasp_h = float(g.pos[2] - table_z)
    # 4) carry to Lab B
    caption("⑤ 물체를 든 채 실험실 B로 운반")
    # keep the lifted posture (a pinch grasp on the bottle neck does not tolerate re-posing the arm)
    nav.accel, nav.alpha = 0.25, 0.5
    nav.backoff(0.45, v=0.1)
    held = M.finger_contact(lab, side, body)
    out.append({"step": "back off", "still_held": held})
    if not held:   # failure detected by the task manager -> stop instead of driving away empty-handed
        caption("⑤ 후진 중 물체 낙하 감지(손가락 접촉 소실) → 운반 중단")
        out.append({"step": "carry to Lab B", "ok": False, "reason": "object lost while backing off (pinch grasp slipped)"})
        nav.accel, nav.alpha = 0.8, 1.5
        if recorder is not None:
            for _ in range(int(2.5 * recorder.fps)):
                recorder.capture(nav)
        nav.frame_cb = None
        return out
    drop = {"t": None}
    prev_cb = nav.frame_cb

    def watch(n):
        if drop["t"] is None and not M.finger_contact(lab, side, body):
            drop["t"] = round(lab.data.time, 1)
            drop["at"] = np.round(lab.drive_pose()[:2], 2).tolist()
        if prev_cb is not None:
            prev_cb(n)
    nav.frame_cb = watch
    pb = "bench_b2"
    pbxy = np.array(lab.objects[pb]["pos"][:2])
    spot = np.array([pbxy[0] - 0.35, pbxy[1] + 0.3])   # free spot near the north edge of the Lab B island
    px, py, pyaw = M.stand_pose_for(pbxy, spot, side)
    ok = nav.dock((px + 0.228 * math.cos(pyaw), py + 0.228 * math.sin(pyaw)), pyaw, v_max=0.3)
    held = M.finger_contact(lab, side, body)
    nav.frame_cb = prev_cb
    out.append({"step": "carry to Lab B", "ok": ok, "still_held": held, "lost_at": drop})
    if not (ok and held):
        return out
    caption("⑥ 실험실 B 작업대에 내려놓기")
    pr = M.place(lab, spot, table_z, grasp_h, side, callback=cb)
    upright, z, cz = M.object_upright_on(lab, body, table_z)
    out.append({"step": "place", **pr, "upright_on_bench": upright, "obj_z": round(z, 3)})
    nav.frame_cb = None
    return out


def assisted_grasp(lab, detector, seg, box, side="r", max_attempts=3, callback=None, target_cls=None):
    """User box -> SAM 2 -> candidates -> execute; on failure re-perceive and try the next feasible candidate.
    Returns (attempt log, last assist result)."""
    import manipulation as M
    from perception import localize
    log, a, hint = [], None, None
    for attempt in range(1, max_attempts + 1):
        o = lab.rgbd()
        if attempt > 1:   # re-detect the same object near its previous position (it may have moved)
            K = lab.camera_intrinsics("head_rgbd")
            cp, cR = lab.camera_pose("head_rgbd")
            best = None
            for d in detector(o["rgb"], conf=0.4):
                l = localize(d["mask"], o["depth"], K, cp, cR)
                if l is not None and (target_cls is None or d["cls"] == target_cls):
                    dist = np.linalg.norm(l["center"][:2] - hint[:2])
                    if dist < 0.15 and (best is None or dist < best[0]):
                        best = (dist, d)
            if best is None:
                log.append({"attempt": attempt, "result": "target not re-detected"})
                break
            box = best[1]["box"]
        a = M.assist_from_box(lab, seg, o["rgb"], o["depth"], box, side)
        hint = a["loc"]["center"]
        feas = [c for c in a["cands"] if c.feasible]
        if not feas:
            log.append({"attempt": attempt, "result": "no feasible grasp"})
            break
        g = feas[min(attempt - 1, len(feas) - 1)]
        body = min((n for n, ob in lab.objects.items() if ob["movable"]),
                   key=lambda n: np.linalg.norm(lab.data.body(n).xpos[:2] - hint[:2]))   # success check only
        res = M.execute_grasp(lab, g, side, obj_body=body, callback=callback)
        log.append({"attempt": attempt, "candidate": next(i for i, c in enumerate(a["cands"]) if c is g), "type": g.kind, **res})
        if res.get("success"):
            break
        M.release_and_home(lab, side, callback=callback)
        M.IK(lab, side).move(_home_q(lab, side), 2.0, callback)
        lab.step(300)
    return log, a
