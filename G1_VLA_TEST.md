# G1 + Inspire 손 · GR00T N1.7 시험 보고서 (`g1_vla_test` 브랜치)

Unitree G1 휴머노이드(29 DOF)에 Inspire 5지 손을 단 모델을 MuJoCo에 올리고, NVIDIA GR00T N1.7-3B VLA가 이 로봇으로 기초 과제를 할 수 있는지 시험했다. 기본 모델을 그대로 써 보고(제로샷), 스크립트 시연으로 데이터를 모아 미세조정까지 진행했다. 모든 실행은 [`g1_vla_test.ipynb`](g1_vla_test.ipynb) 한 권에 있다.

## 요약

| 항목 | 결과 |
|---|---|
| G1 + Inspire 모델 (MuJoCo) | 고품질(재질)·경량 두 가지 모델, 손 동작·관절 제어 확인 |
| GR00T N1.7-3B Base, `REAL_G1` 제로샷 | 추론 파이프라인은 동작(추론 약 60 ms). **걷기·집기·손잡이 조작 모두 수행하지 못함** |
| 스크립트 걷기 (Unitree 정책) | 앞·뒤·좌·우, 전진하며 좌·우회전 36초, 넘어지지 않음 |
| 스크립트 집기 (사과 → 그릇) | 성공. 무작위 장면 30회 중 28회(약 93%) |
| 스크립트 손잡이 조작 (`door_lock.xml`) | 레버를 1.57 rad 돌려 걸쇠를 풀고 문을 0.295 rad 열었다 닫음 |
| 시연 데이터 | 성공 에피소드 200개, 50,556프레임(20 Hz, 42분), LeRobot v2 + GR00T `modality.json` |
| 미세조정 | RTX 5090 한 장, 6,000스텝, 55분. loss 1.25 → 0.0097 |
| 미세조정 모델 평가 | 학습 데이터 오픈루프 오차 0.004 rad. **새 장면 20개 폐루프 성공률 최고 35%** |

결론: GR00T Base는 이 시뮬레이션 G1에서 제로샷으로는 쓸 수 없었다. 시연 200개로 미세조정하자 학습 데이터는 거의 그대로 재현했지만, 새 장면에서는 오차가 쌓여 35% 이하에 그쳤다. 회복 동작이 담긴 데이터와 더 많은 시연이 필요하다.

---

## 1. 실행 환경

| 구분 | 내용 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 (32 GB, sm_120) |
| 노트북 커널 | Python 3.10 가상환경, MuJoCo 3.5.0, torch 2.7.1 (걷기 정책), PyAV (영상 저장) |
| GR00T 환경 | Isaac-GR00T 저장소의 `.venv` (Python 3.12, torch 2.9.0+cu128, flash-attn 2.8.3, transformers 4.57.3) |
| 두 환경 연결 | `third_party/groot_server.py`를 GR00T 환경에서 서버로 띄우고 `multiprocessing.connection`으로 통신. numpy 1.x/2.x 피클이 호환되지 않아 리스트와 바이트만 주고받는다 |

## 2. 로봇 모델과 장면 (노트북 1–6절)

![G1 모델](figures/g1_vla_test/models.png)

- **모델**: `assets/g1_inspire/g1_29dof_inspire_dfx.urdf`(doorman-lab 프로젝트에서 가져옴)를 MjSpec으로 읽는다.
  - URDF의 `<mimic>`은 MuJoCo가 무시하므로 관절 등식 제약 12개로 바꿨다.
  - 손가락이 불안정해서 관절 armature·damping을 넣고 적분기를 implicitfast로 바꿨다.
  - 엄지가 손바닥·손목 메시와 겹쳐 생기는 접촉은 제외했다.
- **두 가지 모양**: `look="real"`(실물처럼 어두운·은색 아노다이징 재질)과 `look="plain"`(URDF 기본 색, 경량). 텍스처를 입힌 원본 모델은 Isaac Sim 전용(USD/MDL)이라 MuJoCo에서는 재질 색으로 옮겼다.
- **골반 고정**: 균형 제어기가 없는 시험(조작)에서는 골반을 0.793 m에 고정하고 팔에 중력 보상을 준다.
- **문 장면**
  - [`door_scene.py`](door_scene.py): 직접 만든 레버 문에 robosuite의 나무·회벽·금속 텍스처를 입혔다.
  - robosuite `door_lock.xml`: 레버를 돌려야 걸쇠가 풀리는 잠금 문이다.

## 3. GR00T N1.7-3B Base 제로샷 시험 (7절과 8–10절의 GR00T 셀)

- **모델**: `nvidia/GR00T-N1.7-3B`, 백본 `nvidia/Cosmos-Reason2-2B`(승인이 필요한 gated 모델)
- **태그**: 사전학습 태그 `REAL_G1`(실제 Unitree G1, Dex3 3지 손)
- **입력 연결**
  - `ego_view`: 몸통에 단 카메라 `policy_cam`(640x360), t−20과 t 두 장
  - 팔 7+7, 허리 3
  - 손목 위치·회전(골반 좌표계로 가정)
  - Dex3 손 7값 ↔ Inspire 손의 쥔 정도(근사 변환)
- **출력**: 행동 40스텝 묶음. 20 Hz로 가정하고 16스텝마다 다시 추론한다. 걷기 명령 `navigate_command`는 걷기 정책에 넘긴다(8절).

| 시험 | 결과 |
|---|---|
| 추론 | 첫 호출 250–550 ms, 이후 약 56–69 ms |
| 걷기 (명령 7종) | `navigate_command`가 언어와 거의 무관. 예: "walk forward"의 평균 vx −0.10 m/s. 넘어지지는 않음 |
| 사과 집기 (1개 장면) | 팔만 조금 움직이고 사과는 그대로 |
| 손잡이 조작 (1개 장면) | 레버·문 모두 움직이지 않음 |

Isaac-GR00T FAQ도 미세조정 없이 새 환경에서 동작하는 VLA는 없다고 밝힌다. 이번 설정은 학습 조건과 다른 점이 많다.
- 실제 카메라 대신 MuJoCo 렌더링
- 카메라 위치·화각 추정
- Dex3 대신 Inspire 손
- 문서화되지 않은 상태 규약(손목 좌표계, 제어 주기)을 가정

## 4. 스크립트 시연 (8–10절)

장면과 제어기는 [`g1_tasks.py`](g1_tasks.py)에 있다.

### 4.1 걷기

![걷기 경로](figures/g1_vla_test/walking_path.png)

- **정책**: Unitree `unitree_rl_gym`의 G1 걷기 정책(`motion.pt`)을 공식 MuJoCo 배포 설정 그대로 쓴다.
  - 관측 47차원, 50 Hz
  - 다리 PD kp 100/100/100/150/40/40, kd 2/2/2/4/2/2, 관절 마찰 0.1
  - 발 접촉은 발마다 구 4개
- **골반**: 이 시험에서만 골반을 자유롭게 둔다. 정책이 상체를 고정한 G1으로 학습됐으므로 허리·팔은 자세를 고정하고 중력 보상을 끈다.
- **결과**: 36초 순서(전진 0.5 m/s, 후진 0.4 m/s, 좌·우 0.4 m/s, 전진하며 ±0.6 rad/s 회전) 동안 넘어지지 않았다. 4초 전진 명령에 약 1.6 m를 움직였다.
- **주의**: 정책을 같은 프로세스에서 돌릴 때 torch 기본 스레드 풀이 모든 코어에서 대기하며 CPU를 잡아먹어서 `torch.set_num_threads(1)`로 막았다.

### 4.2 YCB 사과를 집어 그릇에 넣기

![집기 순서](figures/g1_vla_test/pick_sequence.png)

- **장면**: 테이블(0.78 m) 위에 YCB 사과·오렌지·토마토 수프 캔·그릇.
  - 그릇은 오목해서 볼록 껍질 충돌을 쓸 수 없다. 실측한 단면(바닥 반지름 5 cm → 테 7.4 cm, 높이 5.4 cm)을 따라 원판 1개와 기울어진 판 16개로 충돌체를 만들었다.
- **제어**: 오른팔은 감쇠 최소제곱 IK로 경유점을 따라간다.
  - 연속한 경유점에서 IK가 나쁜 해의 가지에 갇히는 문제가 있었다. 첫 시도가 부정확하면 여러 시작점에서 다시 풀어 "정확한 해 중 가장 가까운 해"를 고르게 해서 해결했다.
- **파지**: 옆에서 쥐면 손가락 뿌리가 사과보다 앞에 있어 감싸지 못했다.
  - 손 자세 4종 × 물체 위치 36곳(144회)을 "다가가서 쥐고 12 cm 들기"로 자동 탐색했다. 35곳이 성공했다.
  - 가장 넓은 성공 영역의 중심을 골랐다: 손바닥을 아래로 하고 0.5 rad 안쪽으로 돌린 위쪽 파지, 사과 중심이 손가락 방향 0.11 m·손바닥 아래 0.055 m.
  - 잡기를 위해 마찰을 elliptic cone, impratio 10으로 설정했다.
- **결과**: 무작위 장면 30회 중 28회 성공.
  - 오렌지는 가볍고 작아서 이 파지에서 8회 중 5회 빠져나가 목표에서 뺐다.

### 4.3 `door_lock.xml` 손잡이 조작

![손잡이 조작 순서](figures/g1_vla_test/door_sequence.png)

- **걸쇠 조건**: 직접 재 보니 레버를 1.2 rad 돌려도 잠겨 있고, 약 1.43 rad에서 문이 열렸다.
- **쥐기**: 레버는 문짝에서 약 6.5 cm 앞에 있다. 손가락을 펴면 손바닥을 댈 수 없어서, 손가락을 반쯤 굽혀 갈고리 모양으로 만든 뒤 레버 바로 위에서 수직으로 내려와 쥔다.
- **순서**
  1. 레버 축을 중심으로 1.45 rad 아래로 돌린다.
  2. 경첩을 중심으로 0.3 rad 당겨 연다.
  3. 다시 닫는다.
  4. 레버를 되돌린다(걸쇠가 다시 걸림).
  5. 손을 뒤로 빼고 놓는다.
- **결과**: 레버 최대 1.571 rad, 문 최대 0.295 rad. 끝난 뒤 문은 닫혀 걸쇠가 걸린 상태였다.

## 5. 시연 데이터 수집 (11절)

![시연 데이터 시점 영상](figures/g1_vla_test/dataset_ego.png)

- **수집 방법**: 4.2의 스크립트를 무작위 장면에서 반복해 성공한 에피소드만 저장한다([`lerobot_writer.py`](lerobot_writer.py)).
- **무작위화**
  - 사과 x 0.30–0.37 m, y −0.24–−0.14 m
  - 그릇 x 0.40–0.48 m, y −0.05–0.07 m
  - 방해 물체(오렌지, 수프 캔)는 각자 영역 안에서 위치를 뽑는다
  - 모든 물체의 방향과 경유점 시간(±15%)
- **기록 (20 Hz, 제어 주기와 같음)**
  - 시점 영상: 640x360, H.264
  - 상태: 관절각 29개(양팔 7+7, 허리 3, 양손 6+6)
  - 행동: 같은 관절의 목표값
  - 명령 문장: "pick up the apple and place it in the bowl"
- **결과**: 200개, 50,556프레임, 247 MB(`datasets/g1_pick_apple/`, 커밋하지 않음).
- **검증**: Isaac-GR00T의 `generate_stats`와 `LeRobotEpisodeLoader`로 직접 읽어 확인했다([`third_party/check_groot_dataset.py`](third_party/check_groot_dataset.py)).
- **노트북 동작**: 노트북을 다시 실행하면 데이터셋에 이미 200개가 있을 때 수집을 건너뛴다.

## 6. 미세조정과 평가 (11-1, 11-2절)

![미세조정 결과](figures/g1_vla_test/finetune_results.png)

### 6.1 미세조정

- **설정**: [`third_party/g1_inspire_config.py`](third_party/g1_inspire_config.py)
  - `NEW_EMBODIMENT`, 행동 16스텝(0.8 s)
  - 팔은 현재 관절각 대비 상대 행동, 손·허리는 절대 행동
- **메모리**: 기본 설정(프로젝터 + 행동 생성 DiT, 학습 파라미터 16.2억 개, 전체의 51.5%)은 공식 문서상 VRAM 40 GB 이상이 필요하고, 5090에서는 메모리가 부족했다.
  - [`third_party/finetune_g1.py`](third_party/finetune_g1.py)가 옵티마이저만 bitsandbytes의 paged 8-bit AdamW로 바꾸고 공식 `launch_finetune.py`를 그대로 실행한다.
- **학습**: 배치 32, 6,000스텝(데이터 약 3.8회 반복), 1.81 스텝/s, 3,323초(55분).
  - GPU 메모리는 학습만 약 24 GB를 썼다.
  - 체크포인트는 2,000스텝마다 저장했고 하나에 15 GB다.
  - 노트북을 다시 실행하면 `checkpoint-6000`이 있을 때 학습을 건너뛰고, 중간 체크포인트만 있으면 이어서 학습한다.
- **loss**: 1.25 → 0.0097.

### 6.2 평가

| 평가 | 결과 |
|---|---|
| 오픈루프 (학습 에피소드 2개에서 예측 행동 vs 실제 행동) | MAE 0.0040 rad, MSE 2.1e-4 |
| 폐루프, 새 무작위 장면 20개, 18초, 한 번 추론 후 4스텝 실행 | 2/20 (10%) |
| 같은 조건, 8스텝 실행 (노트북 기본값) | 7/20 (35%). 다른 실행(16초)에서는 4/20 (20%) |
| 같은 조건, 16스텝 실행 | 0/20 (0%) |
| 추론 시간 | 중앙값 약 58 ms |

- **실패 형태**: 사과를 못 집고 지나가거나, 손으로 쳐서 테이블 밖으로 날려 버렸다(20회 중 4회).
- **흔들림**: 확산 모델의 샘플링이 확률적이라 같은 설정에서도 실행마다 결과가 크게 흔들린다.

## 7. 분석

- **제로샷 실패**는 학습 분포와의 차이(영상, 손, 상태 규약, 과제)로 설명된다. 다만 어댑터의 가정(손목 좌표계, 제어 주기, 손 변환)을 검증할 공개 `REAL_G1` 녹화 데이터가 없어서, 연결 코드의 오류 가능성은 배제하지 못했다.
- **미세조정 모델**은 학습 데이터는 거의 외웠지만(오픈루프 오차 0.004 rad), 실제로 돌리면 실패한다. 시연 모방 학습의 전형적인 공변량 이동(covariate shift)이다.
  - 스크립트 시연에는 늘 완벽한 경로만 있어서, 조금 빗나간 상태에서 되돌아오는 법을 배우지 못했다.
  - 시연 200개는 위치와 방향이 모두 바뀌는 장면을 덮기에 적다.
- **실행 스텝 수의 영향**: 8스텝마다 다시 추론할 때가 가장 나았다.
  - 16스텝은 0.8초 동안 화면을 보지 않고 움직여 오차가 커진다.
  - 4스텝은 확률적인 추론 결과가 자주 바뀌어 동작이 흔들린 것으로 보인다.

## 8. 다음 단계

1. **회복 데이터**: 시연 도중 팔에 일부러 잡음을 넣고 스크립트가 되돌리게 해서(DART 방식) 빗나간 상태의 행동을 데이터에 넣는다. 지금의 스크립트는 시간 기반이라, 상태를 보고 행동을 내는 전문가(IK 피드백)로 바꾸면 DAgger도 가능하다.
2. **시연 수 늘리기**: 수집 셀은 이어서 모으므로 `N_EPISODES`만 올리면 된다.
3. **평가 강화**: 장면 수를 늘리고, 체크포인트 4000과 6000을 비교하고, 실행 스텝 수를 더 촘촘하게 비교한다.
4. **다른 과제로 확장**: 손잡이 조작, 걷기와 조작의 결합.

## 9. 재현 방법

### 9.1 GR00T 환경 (sudo 불필요)

```bash
# micromamba 환경: Python 3.12 + uv, 이후 학습용 nvcc와 FFmpeg
micromamba create -n groot -c conda-forge python=3.12 uv
micromamba install -n groot -c conda-forge "ffmpeg>=6,<8" "cuda-nvcc=12.8"

# Isaac-GR00T (시험한 커밋 83485ee). LFS는 필요한 휠만 받는다
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T third_party/Isaac-GR00T
cd third_party/Isaac-GR00T
git lfs pull --include "scripts/deployment/dgpu/wheels/*"
G=$HOME/micromamba/envs/groot
$G/bin/uv sync --python $G/bin/python      # .venv 생성 (torch 2.9 cu128, flash-attn)
$G/bin/uv pip install --python .venv/bin/python bitsandbytes
cd ../..

# 가중치. Cosmos-Reason2-2B는 Hugging Face에서 접근 승인이 필요하고,
# fine-grained 토큰이면 "public gated repos" 읽기 권한을 켜야 한다.
hf download nvidia/GR00T-N1.7-3B --local-dir weights/GR00T-N1.7-3B
hf download nvidia/Cosmos-Reason2-2B
```

### 9.2 노트북 실행 순서

1. 1절의 코드 셀 세 개(설정, 모델, 공통 뷰어 함수)를 실행한다.
2. 보고 싶은 절을 실행한다. 뷰어 셀은 별도 창이 열리고, 창을 닫으면 셀이 끝난다.
3. GR00T 셀(7절 이후)은 7절의 정의 셀을 먼저 실행해야 한다. 8–11절은 8–10절 맨 앞의 준비 셀도 필요하다.
4. 11절은 수집 → 미리보기 → 검증 → 미세조정 → 시연 → 평가 순서다. 수집·미세조정은 결과가 있으면 건너뛴다.

걷기 정책(`weights/unitree_g1_walk/`)과 YCB 메시(`assets/ycb/`)는 처음 실행할 때 자동으로 내려받는다. 데이터셋, 체크포인트, 로그, Isaac-GR00T 복제본은 커밋하지 않는다.

### 9.3 파일

| 파일 | 내용 |
|---|---|
| `g1_vla_test.ipynb` | 1–11절 전체 실행 |
| `g1_tasks.py` | 걷기·집기·손잡이 장면, IK와 경유점 제어, 데이터 기록, 미세조정 정책 실행·평가 |
| `door_scene.py` | 레버 문 장면, 정책 카메라 |
| `lerobot_writer.py` | GR00T용 LeRobot v2.1 데이터셋 저장 |
| `third_party/groot_server.py` | GR00T 정책 서버 (GR00T 환경) |
| `third_party/g1_inspire_config.py` | GR00T `NEW_EMBODIMENT` 설정 |
| `third_party/finetune_g1.py` | 32 GB GPU용 미세조정 래퍼 (8-bit AdamW) |
| `third_party/check_groot_dataset.py` | GR00T 로더로 데이터셋 검증 |

## 10. 사용한 외부 모델·에셋

| 항목 | 출처 | 라이선스 | 저장소에 포함 |
|---|---|---|---|
| GR00T N1.7-3B, Cosmos-Reason2-2B | NVIDIA (Hugging Face) | 각 모델 카드 참조 | 아니요 (내려받음) |
| Isaac-GR00T 코드 | github.com/NVIDIA/Isaac-GR00T | Apache-2.0 | 아니요 (복제) |
| G1 걷기 정책 `motion.pt` | github.com/unitreerobotics/unitree_rl_gym | BSD-3-Clause | 아니요 (자동 내려받기) |
| YCB 물체 (사과, 오렌지, 수프 캔, 그릇) | ycbbenchmarks.com (google_16k) | CC BY 4.0 | 아니요 (자동 내려받기) |
| `door_lock.xml`, 문 텍스처 | robosuite 1.4.0 | MIT | 텍스처만 (`assets/textures/door`) |
| G1 29 DOF + Inspire 손 URDF | doorman-lab 프로젝트에서 가져옴 | 원 출처 라이선스 확인 필요 | 예 (`assets/g1_inspire`) |
