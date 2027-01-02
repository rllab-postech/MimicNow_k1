# 한국어 사용법

사람이 나오는 영상 하나로 K1을 학습시키고 결과 영상까지 얻는 과정입니다. RLLAB에서 실제로 했던 순서 그대로 적었습니다.

> **시뮬레이션에서만 확인했습니다.** 실제 K1에 올리는 방법과 주의할 점은 [ROBOT_ko.md](ROBOT_ko.md)에 있습니다.

## 1. 설치 (처음 한 번)

준비물: Linux, NVIDIA GPU(학습에 약 18GB 사용. RTX A6000 48GB에서만 시험), [uv](https://docs.astral.sh/uv/), ffmpeg, C 컴파일러, Python 3.12 헤더.

```bash
sudo apt install ffmpeg build-essential python3.12-dev
git clone --depth 1 https://github.com/rllab-postech/MimicNow_k1.git && cd MimicNow_k1
tools/setup_env.sh
python3 k1.py setup --video     # 영상 도구까지 설치 (약 16GB, 회원가입 필요 없음). 춤만 돌려볼 거면 --video 빼기
python3 k1.py check             # 빠진 것이 있으면 고치는 방법을 알려줍니다
```

잘 되는지 확인하려면 이미 학습된 춤을 돌려보세요. 영상은 `runs/k1_demo/`에 생깁니다.

```bash
python3 k1.py demo
```

## 2. 영상 고르기

| 잘 되는 영상 | 잘 안 되는 영상 |
|---|---|
| 카메라가 고정됨 | 카메라가 움직이거나 장면이 바뀜 |
| 머리부터 발끝까지 계속 보임 | 발이 잘리거나 다른 사람에게 가려짐 |
| 한 사람, 또는 서로 겹치지 않음 | 여러 명이 계속 교차함 |
| 평평한 바닥에서 서서 하는 동작 | 눕기, 계단, 물건 들기, 공중제비 |

영상 파일을 이 폴더에 두세요. 쓸 권리가 있는 영상이어야 합니다.

## 3. 영상에서 K1 모션 뽑기

```bash
python3 k1.py video clip.mp4 --name my_dance --start 5 --duration 30
```

`--start`와 `--duration`은 쓸 구간(초)입니다. 빼면 전체를 씁니다. 자주 쓰는 옵션:

| 상황 | 옵션 |
|---|---|
| 위아래나 양옆에 검은 띠가 있음 | `--crop 폭:높이:x:y` (띠를 잘라낸 화면) |
| 여러 명 중 한 사람을 고름 | `--person 640` (시작할 때 그 사람의 가로 위치, 픽셀) |
| 카메라가 천천히 움직임 | `--camera-mode background` |
| 무릎을 꿇거나 쪼그려 앉음 | `--lowest 0.6` (두 발로 버티는 런지로 바꿈. K1은 무릎을 바닥에 찧음) |
| 잠깐 가려져서 목표가 이상하게 움직임 | `--bridge 135.4:136.2` (그 구간(초)을 부드럽게 이음) |
| 점프가 없는 춤 | `--no-hops` (스텝을 점프로 착각하지 않게 함) |
| 사람이 많고 서로 지나감 | `tools/video/track_person.py`로 먼저 한 사람을 추적 ([설명](../tools/video/README.md)) |

검은 띠의 위치는 이렇게 찾습니다: `ffmpeg -ss 10 -i clip.mp4 -t 10 -vf cropdetect -f null -`

## 4. 미리보기 확인 (가장 중요)

`data/k1_motions/my_dance/my_dance_preview.mp4`를 보세요. 왼쪽이 원본, 오른쪽이 K1이 따라 할 목표입니다. **목표가 이상하면 학습해도 이상합니다.**

- 차렷 자세에서 팔이 곧게 펴지나요?
- 무릎이 원본보다 지나치게 굽지 않나요?
- 발이 바닥을 뚫거나 떠 있지 않나요?
- 갑자기 몸이 휙 돌거나 다른 사람으로 바뀌지 않나요?

이상한 부분이 있으면 그 구간을 빼고 새 이름으로 다시 뽑으세요.

## 5. 학습

```bash
python3 k1.py train my_dance --minutes 15   # 먼저 확인용
python3 k1.py train my_dance                # 45분. 로봇에 올릴 정책
```

모션이 괜찮은지는 15분이면 알 수 있습니다. 4분 41초짜리 체조는 15분만 학습해도 MuJoCo에서 4번 모두 완주했고 관절 오차도 45분과 같았습니다. 다만 제자리에서는 더 벗어났습니다.

끝나면 점수가 나오고 `runs/k1_my_dance/videos/`에 비교 영상이 생깁니다. 왼쪽부터 원본, 목표, **학습된 K1**입니다. 점수는 1이 만점입니다. 우리 결과는 짧은 춤이 0.98, 몇 분짜리 영상 동작이 0.90~0.91이었습니다(위치를 아는 정책은 0.95~0.96).

ROBOTIS의 춤 두 개를 직접 학습하려면 `python3 k1.py train dance` (30분).

기본 학습은 **실제 로봇용**입니다. 로봇에 있는 센서(관절, IMU)만 입력으로 쓰므로 바로 내보낼 수 있습니다. 다음 단계는 [ROBOT_ko.md](ROBOT_ko.md)에 있습니다.

```bash
python3 k1.py export my_dance                                    # 로봇용 파일 만들기 + MuJoCo 시험
python3 k1.py deploy my_dance --host root@k1-SERIAL.local        # 로봇에 설치 (로봇은 움직이지 않음)
```

## 6. 시뮬레이션에서 제자리 지키기 (선택)

기본 정책은 자기 위치를 모르기 때문에 긴 동작에서는 조금씩 제자리를 벗어납니다. 4분 41초짜리 체조에서 55 cm였고, ROBOTIS의 시뮬레이션에서는 조건에 따라 0.4~1.3 m였습니다. `--know-position`은 위치를 입력으로 받는 정책을 학습해 이것을 3 cm로 줄입니다.
**이렇게 학습한 정책은 실제 로봇에 올릴 수 없습니다.** ROBOTIS의 로봇 소프트웨어에 위치 입력이 없기 때문입니다.

```bash
python3 k1.py train my_dance --know-position
python3 k1.py odometer my_dance            # 정확한 위치 대신 관절 센서와 IMU로 위치를 추정하고, 밀림을 잽니다
python3 k1.py play my_dance --odometer     # 추정한 위치로 움직이는 영상
```

## 7. 영상 없이: 달리다가 구르기

구르기는 몸이 가려져서 영상으로는 잘 뽑히지 않습니다. 대신 CMU의 공개 모션 캡처로 만듭니다. 회원가입도 영상 도구도 필요 없습니다.

```bash
python3 k1.py mocap roll     # 약 1분. 미리보기: data/k1_motions/roll/*_preview.mp4
python3 k1.py train roll     # 45분
python3 k1.py export roll    # MuJoCo 시험
.venv/bin/python scripts/measure_impacts.py runs/k1_roll/robot/mimic/rllab_roll   # 부위별 충격
.venv/bin/python scripts/measure_impacts.py --falls 400                           # 아무 자세로나 400번 넘어질 때의 충격
```

바닥에 덜 세게 부딪히게 하려면 `configs/k1_roll.yaml`에 `reward_impact: 20`을 넣고 학습하세요. 골반, 고관절, 몸통, 머리가 초속 0.5 m보다 빠르게 바닥에 닿으면 벌점을 줍니다.

**설정을 바꾼 뒤에는 처음부터 말고 이어서 학습하세요.** `--continue`는 그 동작의 가장 최근 정책에서 시작합니다. 다른 정책에서 시작하려면 `--continue 파일.pt`로 씁니다.

```bash
python3 k1.py train roll --continue     # 25분
```

정책에 나쁜 버릇이 있으면 설정 파일에 벌점을 넣고 이어서 학습할 수 있습니다. 기본값은 모두 꺼짐입니다.

| 설정 | 벌점을 주는 경우 | 써 본 값 |
|---|---|---|
| `reward_torque` | 모터 토크 한계의 90%를 넘는 명령 | 4 |
| `reward_symmetry` | 목표 동작은 좌우 대칭인데 다리·허리·골반이 비틀린 자세 | 4 |
| `reward_impact_guard` | 보호대 표면이 초속 0.5 m보다 빠르게 바닥에 닿을 때 (보호대를 단 K1만) | 20 |
| `reward_impact_feet` | 발바닥이 초속 1.2 m보다 빠르게 바닥에 닿을 때 | 20 |
| `reward_impact_hands` | 손이 초속 0.8 m보다 빠르게 바닥에 닿을 때 | 20 |

기울어진 바닥에서도 버티게 하려면 `floor_tilt: 6`을 넣으세요. 학습하는 로봇마다 바닥이 0~6도 기울어집니다. 달리다가 바로 동작으로 넘어가게 하는 학습(`entry_states`)은
[tools/mocap/README.md](../tools/mocap/README.md)에 있습니다.

모두 앞구르기에서만 확인했습니다. 다른 동작에서는 학습 뒤 영상과 점수를 꼭 확인하세요.

> **실제 K1에서는 하지 마세요.** 시뮬레이션에서 골반이 몸무게의 10배가 넘는 힘으로 바닥에 부딪힙니다. 모터와 감속기가 상할 수 있습니다.

다른 모션 캡처로 만드는 방법과 보호대를 단 K1은 [tools/mocap/README.md](../tools/mocap/README.md)에 있습니다.

## 8. 결과를 저장소에 올리기

모션, 영상, 학습 결과(`data/k1_motions/`, `runs/`)는 git에 올라가지 않게 되어 있습니다. 저작권이 있는 영상에서 나온 것은 올리지 마세요. 코드를 고쳤다면:

```bash
gh auth login                               # GitHub 로그인 (처음 한 번)
git switch -c my-change
git add -p && git commit -m "무엇을 바꿨는지"
gh pr create
```

## 문제가 생기면

| 증상 | 해결 |
|---|---|
| `nvidia-smi`가 안 됨, `Key was rejected by service` | Secure Boot가 드라이버를 막은 것입니다. Ubuntu가 서명한 모듈로 바꾸세요. 예: `sudo apt install linux-modules-nvidia-580-open-generic-hwe-24.04` (버전은 설치된 드라이버에 맞추기) |
| GPU 메모리 부족 (영상 추출) | `--jobs 1` 추가 (작업 하나에 약 10GB) |
| GPU 메모리 부족 (학습) | 설정 파일의 `num_envs`, `wm_batch`를 줄이세요. 이 경우의 성능은 확인하지 않았습니다 |
| `already holds a motion` | 같은 이름이 있습니다. 다른 `--name`을 쓰세요 |
| `export`가 `No policy ... runs on the robot`이라고 함 | 위치를 입력으로 받는 정책(`root_feedback` 0.3)입니다. 2026년 12월 29일까지 받은 저장소는 영상 동작을 기본으로 이렇게 학습했습니다. 저장소를 새로 받아 `train`을 다시 실행하세요. 모션은 다시 뽑지 않아도 됩니다 |
| 첫 학습이 느리게 시작함 | 처음에는 코드를 컴파일합니다. 이 시간도 `--minutes`에 포함되니 첫 학습은 넉넉히 주세요 |
| 점프가 안 살아남 | 카메라가 고정된 영상만 점프 높이를 잴 수 있습니다. `data/k1_motions/이름/log.txt`의 hops를 확인하세요 |
| 점프가 없는 춤인데 발이 떠 있음 | 스텝을 점프로 잘못 읽은 것입니다. `--no-hops`를 붙여 새 이름으로 다시 뽑으세요 |

## Claude Code로 하기

이 프로젝트는 [Claude Code](https://claude.com/claude-code)로 만들었습니다. 저장소 폴더에서 이렇게 부탁하면 위 과정을 대신 진행합니다.

- "`docs/GUIDE_ko.md`를 읽고 clip.mp4의 10초부터 40초까지를 my_dance로 학습시켜줘. 미리보기를 확인한 다음 학습해줘."
- "차렷 자세에서 팔이 안 펴지는데 사람과 관절 각도를 비교해서 고쳐줘."
- "학습된 영상을 보여주고, 밀림과 점프 높이를 숫자로 재줘."
