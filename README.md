# smart_lab_robot — 스마트실험실 공유자율 이동형 양팔 로봇 (MuJoCo)

KIST 스마트실험실 연구를 가정한 로봇 비전 과제 구현물이다. MuJoCo에서 RB-Y1 Model A가 다음을 수행한다.
- 직접 설계한 실험실 건물(로비·복도·실험실 A/B)에서 센서로 지도를 만든다.
- 실험 기구를 인식하고 기억한다.
- 자연어나 지도 클릭으로 받은 목적지까지 문을 지나 이동한다.
- 사용자가 1인칭 영상에서 고른 물체를 집는다.

모든 실행과 설명은 단일 노트북 `smart_lab_robot.ipynb`(Step 0~11)에 있다. 복잡한 구현은 `package/`에 둔다.

## 1. 디렉토리 구조
```text
smart_lab_robot/
├── smart_lab_robot.ipynb      # 단일 노트북 (실행 결과 포함)
├── package/
│   ├── scene.py               # 건물·문·흄후드 MJCF 생성 + 에셋 배치 + RB-Y1 패치(센서/카메라)
│   ├── robot.py               # SmartLab: 시뮬레이션, RGB-D/LiDAR/IMU/F-T/엔코더, 차동 구동, 렌더링
│   ├── perception.py          # YOLOE(검출·분할), SAM 2(프롬프트 분할), RGB-D 3D 위치 추정
│   ├── dataset.py             # MuJoCo GT 분할 기반 합성 데이터 자동 생성(학습/테스트 조건 격자)
│   ├── train_yoloe.py         # YOLOE-11L-seg 파인튜닝
│   ├── evaluation.py          # mAP50·P/R·mask IoU·3D 오차·조건별 분석
│   ├── slam.py                # 2D LiDAR SLAM (오도메트리 예측 + scan-to-map 상관 정합, 점유 격자)
│   ├── navigation.py          # 점유 지도, A*, Pure Pursuit, 문 처리, 도킹, 물체 기억 (SLAM/Known-pose 선택)
│   ├── task_manager.py        # FSM 작업 관리, 자동 스캔, 자연어 명령, 종합 시나리오
│   ├── manipulation.py        # 파지 후보 생성·선별, IK(몸통3+팔7), 실행, 성공 판정
│   ├── vla.py                 # MolmoBot-RBY1 클라이언트(관측 구성·행동 실행·에피소드)
│   ├── vla_smol.py            # SmolVLA: 시연 수집(LeRobotDataset), 추론·폐루프 실행
│   ├── run_molmobot_eval.py / run_smolvla_eval.py   # VLA 평가 스크립트
│   ├── live_demo.py           # MuJoCo 창 실시간 시연 (scan / nav / scenario / vla)
│   ├── visualization.py       # 시각화, ipympl 지도 클릭/드래그 위젯, 영상 기록
│   ├── fetch_assets.py        # Poly Haven glTF → OBJ/PNG 변환
│   └── make_video.py          # 시연 영상 생성
├── third_party/               # MolmoBot 공개 코드(Apache-2.0, 수정 없음) + molmobot_server.py(정책 서버)
├── environments/              # 생성된 smart_lab.xml, rby1a.xml(패치된 로봇), objects.json
├── assets/                    # rby1/(Menagerie), polyhaven/(변환 메시), textures/, licenses/
├── weights/                   # yoloe-11l-seg.pt, mobileclip_blt.ts, sam2.1_b.pt, yoloe_lab_best.pt(파인튜닝 결과)
├── datasets/                  # lab_seg/(학습 1500·검증 200), lab_test/(테스트 270 + GT), vla_demos/(SmolVLA 시연)
├── runs/                      # yoloe_lab/(YOLOE 학습), smolvla_rby1/(SmolVLA 학습)
├── outputs/                   # 그림, eval/(측정값 CSV·JSON), vla/(MolmoBot 설정), demo_video.mp4
├── requirements.txt
└── ASSET_SOURCES.csv          # 에셋 출처·라이선스·수정 사항
```

## 2. 실행 환경
| 항목 | 내용 |
|---|---|
| OS / GPU | Ubuntu 22.04, NVIDIA RTX 5090 32 GB (Blackwell sm_120), 드라이버 580 |
| Python | 3.10.12, 가상환경 `Robot_Vision` (`~/.virtualenvs/Robot_Vision`) |
| 핵심 패키지 | PyTorch 2.7.1+cu128, MuJoCo 3.5.0, Ultralytics 8.4.231(YOLOE, SAM 2), OpenCV 4.12, trimesh 5.2.3 |
| 실행 방식 | VS Code + Jupyter 확장, 커널 `Python (Robot_Vision)` |

GPU 서버 없이 로컬 PC 한 대에서 모든 결과를 만들었다.

## 3. 설치
```bash
python3 -m venv ~/.virtualenvs/Robot_Vision
source ~/.virtualenvs/Robot_Vision/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name Robot_Vision --display-name "Python (Robot_Vision)"
```
- `pynput`(lerobot 의존성)의 `evdev`는 소스에서 빌드되므로 Python 헤더가 필요하다. 먼저 `sudo apt install python3.10-dev`를 실행한다.
- MuJoCo는 GLFW로 오프스크린 렌더링을 하므로 X 디스플레이가 필요하다. 커널이나 셸에 `DISPLAY`가 없으면 `robot.py`가 실행 중인 X 서버(예: `:1`)를 자동으로 지정한다. X 서버가 없는 서버에서는 `export DISPLAY=...`로 직접 지정한다.

## 4. 에셋과 가중치
저장소에는 `assets/rby1`(RB-Y1)과 `assets/polyhaven`(변환된 모델)이 이미 들어 있으므로 아래 명령은 **해당 폴더가 없을 때만** 실행한다.
```bash
# RB-Y1 (MuJoCo Menagerie, Apache-2.0)
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git tmp_menagerie
cd tmp_menagerie && git sparse-checkout set rainbow_robotics_rby1 && cd ..
mv tmp_menagerie/rainbow_robotics_rby1 assets/rby1 && rm -rf tmp_menagerie
# Poly Haven CC0 모델 41종 다운로드 + OBJ/PNG 변환 (노트북 Step 1에서도 없으면 자동 실행)
python package/fetch_assets.py
```
- 사전학습 가중치 `yoloe-11l-seg.pt`, `mobileclip_blt.ts`, `sam2.1_b.pt`는 저장소에 넣지 않았다. Ultralytics가 처음 사용할 때 `weights/`에 자동으로 내려받는다(인터넷 필요, 약 800 MB).
- `weights/yoloe_lab_best.pt`는 Step 4 파인튜닝 결과이며 제출물에 포함한다. 다시 만들려면 아래 5절을 따른다.
- 바닥·벽 텍스처는 LIBERO(MIT) 텍스처를 복사해 쓴다. 모든 출처는 `ASSET_SOURCES.csv`에 있다.

### VLA 추가 준비
```bash
# (1) MolmoBot 정책 서버용 Python 3.11 환경 (micromamba 사용) — RTX 5090용 torch cu128
micromamba create -y -n molmobot -c conda-forge python=3.11
P=~/micromamba/envs/molmobot/bin/python
$P -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
$P -m pip install "omegaconf==2.3.0" "transformers==5.4.0" "tokenizers==0.22.2" "fiddle==0.3.0" "accelerate==1.13.0" \
  "numpy==2.4.3" "pydantic==2.12.5" absl-py cached_property rich boto3 "cached_path>=1.6.4" huggingface_hub sentencepiece \
  requests einops einops-exts tqdm imageio av safetensors scipy opencv-python-headless datasets google-cloud-storage gcsfs torchmetrics
$P -m pip install -e third_party/MolmoBot --no-deps
hf download allenai/MolmoBot-RBY1Multitask --local-dir weights/molmobot/MolmoBot-RBY1Multitask   # 20 GB
# (2) SmolVLA 초기 가중치
hf download lerobot/smolvla_base --local-dir weights/smolvla_base
```

## 5. 실행과 결과 재현
1. VS Code(또는 `jupyter notebook smart_lab_robot.ipynb`)에서 노트북을 열고 커널 `Python (Robot_Vision)`을 고른 뒤 **Step 1부터** 위에서 순서대로 실행한다. 저장된 결과를 불러오는 기본 설정에서는 약 5분 걸린다(Step 9-1 시연 제외). 커널을 재시작했다면 Step 1부터 다시 실행한다.
2. Step 1의 플래그로 실행 범위를 바꾼다.
   - `RUN_DATASET`: 합성 데이터셋 재생성
   - `RUN_TRAINING`: YOLOE 파인튜닝, RTX 5090에서 약 25분(40 epoch)
   - `RUN_FULL_EVAL`: 테스트 270장 평가 재실행
   - `RUN_GRASP_TRIALS`: 파지 시험 11회 재실행(기본값 켜짐, 약 30초)
   - `INTERACTIVE`: 지도 클릭과 드래그 선택 위젯 사용
   - `OPEN_VIEWER`: Step 2에서 MuJoCo 뷰어 열기
   - Step 8의 `RUN_MOLMOBOT`(MolmoBot 환경·20 GB 가중치 필요), `RUN_SMOLVLA_EVAL`(SmolVLA 미세조정 가중치 필요)은 기본값이 꺼져 있고, 꺼져 있으면 저장된 평가 결과를 불러온다.
3. **실시간 시뮬레이터 창 시연**: 노트북 Step 1을 실행한 뒤 Step 9-1 셀을 실행하거나, 터미널에서 아래처럼 실행한다. 창은 PC에 연결된 모니터에 나타나며, 원격 접속 화면에는 보이지 않는다. 로봇이 실제 물리 시뮬레이션으로 움직이며 임무를 수행하는 MuJoCo 창이 열린다. 노트북을 전체 실행하면 Step 9-1에서도 창이 열려 몇 분간 시연이 진행되므로, 모니터가 없는 원격·서버 환경에서는 이 셀을 건너뛴다. `vla` 시연에는 SmolVLA 미세조정 가중치가 필요하다(없으면 건너뜀).
```bash
python package/live_demo.py --demo scenario nav vla --speed 2    # scan / nav / scenario / vla 중 선택
```
   창에는 다음이 표시된다. 녹색은 A* 계획 경로, 분홍 원판은 목표, 파란 화살표는 SLAM 추정 자세, 오른쪽 아래는 머리 카메라, 왼쪽 위는 작업 상태다.
4. 개별 스크립트로도 실행할 수 있다.
```bash
cd package
python dataset.py test train          # datasets/lab_test, datasets/lab_seg 생성
python train_yoloe.py 40              # runs/yoloe_lab, weights/yoloe_lab_best.pt
python run_molmobot_eval.py           # MolmoBot zero-shot 평가 -> outputs/vla/molmobot_eval.json
python vla_smol.py 50                 # SmolVLA 시연 50개 수집 -> datasets/vla_demos
python -m lerobot.scripts.lerobot_train --policy.path=../weights/smolvla_base --dataset.repo_id=local/rby1_pick_bottle \
  --dataset.root=../datasets/vla_demos --rename_map='{"observation.images.head":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --policy.empty_cameras=1 --batch_size=32 --steps=3000 --save_freq=1500 --num_workers=8 --seed=0 --policy.device=cuda \
  --output_dir=../runs/smolvla_rby1 --policy.push_to_hub=false --wandb.enable=false   # 약 17분
python run_smolvla_eval.py            # SmolVLA 폐루프 평가 -> outputs/vla/smolvla_eval.json
python make_video.py                  # outputs/demo_video.mp4
```
- 측정값은 `outputs/eval/`에 저장한다.
  - `summary_*.json`: 인식
  - `navigation_eval.csv`: 주행
  - `grasp_trials.csv`: 파지
  - `summary_all.csv`: 종합
- 시뮬레이션은 결정적이지만, 파지는 접촉 조건에 민감하다. 같은 물체라도 도착 위치가 몇 mm 다르면 결과가 달라질 수 있다.
- **장면 수정 이력**: 흄후드 방향과 문 A 경첩 위치를 고친 뒤 데이터셋, YOLOE 학습, VLA 시연, 모든 평가를 다시 실행했다. 또 분할 정답 렌더링의 MSAA 문제를 고친 뒤의 값만 보고한다.

## 6. 구현 범위와 단순화 (계획서 대비)
| 계획서 항목 | 실제 구현 | 비고 |
|---|---|---|
| 건물·RB-Y1·센서 | 구현 | 문 2개(레버형, hinge), 흄후드는 기본 도형으로 직접 작성(적합한 CC0 메시 없음). 노브형 문은 구현하지 않음 |
| YOLOE / SAM 2 / 3D 위치 | 구현 | zero-shot 성능이 낮아 **합성 데이터 파인튜닝**(계획서 선택 항목)을 수행하고 학습 전후를 비교 |
| SLAM | **2D LiDAR SLAM** (`slam.py`) | Hector 방식(오도메트리 예측 + scan-to-map 상관 정합). 루프 클로저와 포즈 그래프는 없음. 지도 작성·경로 계획·제어·물체 기억에 모두 추정 자세를 씀. 초기 자세(지도 원점)만 알려진 것으로 가정함 |
| 자동 스캔 | 경유지 방식 | Frontier 탐색은 구현하지 않음 |
| 문 개폐 | **스크립트 자동문 액추에이터** | 문 닫힘 판정·개방 확인·통과는 LiDAR 기반. 문 열기를 맡기로 한 VLA는 성능(MolmoBot zero-shot 실패, 문 각도 0°)과 본 장면 적응에 필요한 시연·학습 시간의 한계로 적용하지 못함(8절) |
| 파지 후보 | 관측 Point Cloud 기반 기하학적 후보 | GraspNet 계열 모델은 사용하지 않음 |
| 파지 실행 | IK(몸통 3 + 팔 7 DOF) + 위치 서보 | 성공 판정은 물리 상태(물체 상승 + 손가락 접촉)로 함. 텔레포트 없음 |
| VLA | **MolmoBot zero-shot + SmolVLA 미세조정** | MolmoBot-RBY1(4B)을 원본 코드 그대로 정책 서버로 연동해 10 Hz 폐루프로 실행했으나 장면 차이로 실패(0/4). 경량 SmolVLA(0.45B)는 이 장면에서 IK 전문가가 성공한 시연으로 행동복제 미세조정 후 폐루프 평가(Step 8) |
| 종합 시나리오 | 이동 → 문 → 인식 → 도킹 → 파지 후보 생성까지 연결 | 최종 실행에서 파지 실패(3.8 cm 들었다 놓침)로 운반·배치는 실행하지 못함 |
| 비전 모델 파인튜닝 | 구현 | 학습 1,500장, 테스트는 학습에 쓰지 않은 배치·조건 270장 |

**Menagerie RB-Y1 모델 변경 사항** (`scene.patch_robot`):
- **센서 추가**: 머리·손목 카메라, LiDAR·IMU·F/T 사이트와 센서
- **파지 기준점**: 손가락 패드 중심(-0.226 m)에 grip site 배치
- **바퀴 서보**: kv 150, 토크 ±60 Nm. 원래 게인(kv 4000, 토크 무제한)에서는 출발할 때 차체가 튀어 올랐다.
- **캐스터 접촉**: 저마찰로 변경
- **중력 보상**: 상체 링크에 `gravcomp`를 넣었다. 상체를 숙였을 때 위치 서보가 처지는 문제를 막기 위해서다.

**시뮬레이터 정답(GT)의 사용 범위**:
- **쓰는 곳**: 합성 데이터 라벨링, 정량 평가(ATE 포함), SLAM 초기 자세(지도 원점), 비교용 Known-pose 모드, 파지 성공 판정용 물체 식별
- **쓰지 않는 곳**: 인식 모델 입력, 인식 결과 대체

## 7. 주요 측정 결과 (노트북 Step 10, `outputs/eval/summary_all.csv`)
| 영역 | 지표 | 측정값 |
|---|---|---|
| 인식 | YOLOE 파인튜닝 mask mAP50 / P / R | 0.841 / 0.822 / 0.881 |
| 인식 | YOLOE zero-shot(서술형) mask mAP50 / P / R | 0.175 / 0.279 / 0.140 |
| 인식 | SAM 2 평균 IoU / 3D 오차 중앙값 | 0.861 / 2.2 cm |
| 인식 | 추론 지연 YOLOE / SAM 2 (RTX 5090) | 7.2 ms / 97.6 ms |
| 지도 | 자유 공간 관측 비율 / 관측 셀 정확도 / 장애물 표면 재현율 | 0.902 / 0.9997 / 0.760 |
| 물체 기억 | 정밀도 / 재현율 / 위치 오차 중앙값 | 0.848 / 0.875 / 1.9 cm |
| SLAM | ATE RMSE SLAM / 오도메트리만 | 1.6 cm / 83.9 cm |
| 자율주행 | 목표 도달률 / 평균 최종 오차 (SLAM 자세 기반) | 100% (6/6) / 0.109 m |
| 파지 | 실행 성공 / 시도 (후보 없음 제외) | 3 / 8 |
| VLA | MolmoBot-RBY1 zero-shot 성공 / 시도 | 0 / 4 |
| VLA | SmolVLA 미세조정 성공 / 시도 (미학습 배치) | 0 / 10 |

- **인식 테스트셋**: 학습에 쓰지 않은 배치 3종 × 작업면 5곳(작업대 4개, 흄후드 1개) × 거리 3단계 × 가림 2단계 × 조명 3단계로, 270장과 정답 인스턴스 2,253개다. 매칭 기준은 같은 클래스이면서 마스크 IoU 0.5 이상이고, 동작점 신뢰도는 0.25다.
- **SLAM**: 자동 스캔 경로(약 28 m, 제자리 회전 다수)에서 정답 궤적 대비 ATE를 측정했다. 바퀴 오도메트리만 쓰면 수십 cm씩 누적 오차가 생긴다.
- **VLA**:
  - **MolmoBot**: 실제 주행으로 도킹한 뒤 집기 3회와 문 열기 1회를 실행했고, 정책은 거의 정지 행동만 출력했다.
  - **SmolVLA**: 학습에 쓰지 않은 배치 10회 모두 그리퍼를 열고 → 다가가 → 닫는 순서는 재현했다. 그러나 손끝과 병마개 사이 최소 거리 중앙값이 약 6 cm로, 정밀도가 부족해 실패했다.
- **통합 시나리오(Step 9)**: 로비 → 실험실 A(문 감지·개방) → 검출 → 도킹 → 파지 후보 생성까지 연결된다. 최종 장면 실행에서는 파지에 실패해(3.8 cm 들었다 놓침) 운반·배치는 실행하지 않았다. 같은 파이프라인의 파지 성공률은 시험 3/8이다. 정위치에서는 성공하는 병도 주행·도킹 후에는 몇 cm 위치 차이로 실패할 만큼 결과가 민감하다.
- 노트북을 다시 실행하면 값이 갱신된다. 보고서에는 노트북 출력값을 쓴다.

**저장소에 포함한 가중치**:
- `weights/yoloe_lab_best.pt`: 합성 데이터로 파인튜닝한 YOLOE(53 MB). 노트북 기본 실행에 필요하다.

**저장소에 포함하지 않은 파일**(용량 또는 GitHub 파일당 100 MB 제한, 다시 받거나 만들 수 있음, `.gitignore` 참고):
- 사전학습 가중치: YOLOE, MobileCLIP, SAM 2는 처음 실행할 때 자동으로 내려받는다.
- `smolvla_base`, MolmoBot 체크포인트(20 GB): 4절의 명령으로 받는다.
- SmolVLA 미세조정 가중치(865 MB): 5절의 시연 수집·학습 명령으로 다시 만든다. 학습 전에 `runs/smolvla_rby1/` 폴더가 있으면 지운다(lerobot은 출력 폴더가 이미 있으면 멈춘다). Step 8의 `RUN_SMOLVLA_EVAL`과 실시간 시연의 `vla`에 필요하며, 없으면 노트북은 저장된 평가 결과를 불러오고 `vla` 시연은 건너뛴다.
  - SmolVLA는 내부 VLM(`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`)을 Hugging Face에서 가져오므로 처음 실행할 때 인터넷이 필요하다(약 1~2 GB, `~/.cache/huggingface`에 저장).
- 데이터: `datasets/lab_seg`, `datasets/vla_demos`의 이미지·parquet은 5절의 스크립트로 다시 만든다.
- 학습 체크포인트와 학습 재개용 상태(`runs/yoloe_lab/weights/`, `runs/smolvla_rby1/checkpoints/`)

## 8. 알려진 한계
- **SLAM**: 루프 클로저가 없는 front-end SLAM이며, 초기 자세는 알려진 것으로 가정한다.
- **도메인 한계**: 파인튜닝 효과는 같은 렌더링 도메인 안에서의 일반화이며, 실제 영상 성능은 검증하지 않았다.
- **조명·가림·클래스**: 학습 분포 밖의 어두운 조명과 상자 가림에서 성능이 떨어진다. 형태가 비슷한 용기(시약병·플라스틱병·분무기) 사이의 오분류가 있고, 가는 구조물(시험관대 AP 0.32, 분젠버너 0.54)의 성능이 낮다.
- **그리퍼**: 손가락 구형 패드 사이 유효 개방 폭이 7.2 cm여서, 지름 8 cm 이상인 비커·병은 몸통을 잡을 수 없다. 병목이나 마개를 집는 핀치 파지만 가능하며, 운반 중 흔들리면 떨어진다.
- **문 열기**: 자동문을 가정했다. 문 열기를 맡기로 한 VLA가 다음 이유로 적용되지 못했다.
  - **모델 성능**: MolmoBot zero-shot은 문 각도 0°로 실패했다.
  - **학습 시간**: 본 장면에 맞춰 적응시키려면 문 열기 시연 수백 개와 긴 학습이 필요했다. 4B 모델의 공개 학습 레시피는 H100 8~64장 규모다.
  - **로봇이 직접 열게 하려면**: 다음이 필요하다.
    - MolmoBot 학습 분포에 맞춘 관절형 문(레버·걸쇠)과 카메라 구성
    - 손잡이 인식 → 레버 파지·회전 → 원호를 따라 미는 시연 데이터
    - MolmoBot-RBY1DoorOpening LoRA 미세조정, 또는 SmolVLA 장시간 학습
    - 문 각도와 통과 성공률로 평가
- **VLA**: MolmoBot은 zero-shot으로 이 장면에서 동작하지 않았다. SmolVLA는 스크립트 전문가를 행동복제한 것이라 단일 과제·단일 작업대에서만 평가했다.
