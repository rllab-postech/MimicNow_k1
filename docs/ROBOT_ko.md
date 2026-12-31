# 실제 K1에 올리기

학습한 정책을 ROBOTIS의 로봇 소프트웨어 [`ai_sapiens_sim2real`](https://github.com/ROBOTIS-GIT/ai_sapiens)이 읽는 파일로 내보내고, 갠트리에서 시험하기까지의 순서입니다.

> **주의.** 이 저장소의 정책은 **실제 K1에서 아직 시험하지 않았습니다.** MuJoCo 시험을 통과해도 실제 로봇에서 안전하다는 뜻은 아닙니다. 처음에는 반드시 갠트리에 매달고,
> 비상정지를 맡은 사람을 따로 두세요. ROBOTIS의 [Sim2Real 문서](https://docs.robotis.com/docs/systems/aisapiens/development_guide/sim2real/)와
> [조작 가이드](https://docs.robotis.com/docs/systems/aisapiens/quick_start_guide/operation_guide/)를 먼저 읽으세요. 두 문서가 이 글보다 우선합니다.

**dance1·dance2만 올려보려면** 학습이나 내보내기 없이 바로 [3-1. 미리 만든 춤 묶음](#3-1-미리-만든-춤-묶음)부터 하면 됩니다.

## 1. 로봇용으로 학습하기

기본 학습이 로봇용입니다. 로봇에 있는 센서(관절, IMU)만 입력으로 씁니다.

```bash
python3 k1.py train my_dance
grep root_feedback runs/k1_my_dance/args.json     # 0.0이면 로봇용, 0.3이면 로봇에 올릴 수 없음
```

**2026년 12월 29일까지 받은 저장소로 학습했다면 꼭 확인하세요.** 그때는 `--robot`을 붙이지 않으면 위치를 입력으로 받는 정책(0.3)이 학습되었습니다. 로봇에는 그 값이 없어서 올릴 수 없습니다.
0.3이면 저장소를 새로 받아 다시 학습하세요. 모션은 다시 뽑지 않아도 됩니다. 지금도 `--know-position`을 붙이면 0.3이 됩니다.

자기 위치를 모르므로 긴 동작에서는 조금씩 제자리를 벗어납니다. 주변 공간을 넉넉히 두세요. `dance`의 두 춤은 처음부터 로봇용이라 바로 다음 단계로 가면 됩니다.

## 2. 내보내고 MuJoCo에서 시험하기

```bash
python3 k1.py export my_dance
```

내보낸 파일만으로, 학습 때와 다른 시뮬레이터에서 다음을 시험합니다.

| 시험 | 내용 |
|---|---|
| 기본 자세에서 시작 | 동작의 첫 자세가 아니라 서 있는 자세에서 시작 |
| 명령 지연 | 10, 20, 30 ms |
| 센서 잡음, 모터 세기, 무게, 미끄러운 바닥 | 로봇마다 다르게 |
| 밀기 | 3초마다 초속 0.5 m |
| 전부 한꺼번에 | 위의 것을 조금씩 모두 |
| 로봇의 한계 | 모터의 토크와 속도 한계, 소프트웨어가 멈추는 조건 |

**명령이 늦을 때 넘어지면** 설정 파일에 `command_delay_ms: 20`을 넣고 다시 학습하세요. 학습하는 로봇마다 명령이 0~20 ms 사이에서 정해진 만큼 늦게 들어갑니다. 넣을 수 있는 가장 큰
값은 20이고, 기본은 꺼져 있습니다. 앞구르기 한 동작에서만 확인했습니다. 30 ms 지연에 여러 방해를 겹쳤을 때 24번 중 6번이던 완주가 24번으로 늘었습니다. 이때 관절 속도 벌점도 함께
키웠고, 바닥 충격은 조금 늘었습니다.

춤처럼 30초보다 짧은 동작은 로봇 146대, 2분이 넘는 동작은 37대로 시험합니다. CPU 코어를 나눠 쓰며, 32스레드 PC에서 춤은 10초 남짓, 4분 41초짜리 체조는 3분쯤 걸립니다(영상 제작 제외).

**`All robots finished.`가 나오지 않으면 로봇에 올리지 마세요.** 결과는 내보낸 폴더의 `test_*.json`과 `test_*.mp4`에 남습니다. 화면에 나오는 다음 값도 확인하세요.

- `CAUTION, SPEED`: 관절이 모터 최고 속도의 90%를 넘는 순간이 있습니다. 실제 모터는 그보다 빨리 돌 수 없어 동작을 못 따라가고 넘어질 수 있습니다. 설치를 막지는 않지만 로봇에 올리지 않는 것이 좋습니다. 아래 "속도 제한"을 보세요.
- `CAUTION, torque`: 힘이 한계의 90%를 넘는 순간이 있습니다. 짧으면 문제가 적지만 모터 온도를 살펴보세요.
- `starts with ... deg away from the robot's ready pose`: 크면 시작할 때 갑자기 움직입니다. 똑바로 선 자세로 시작하고 끝나는 구간을 쓰는 것이 안전합니다.

### 속도 제한

사람이나 원본 동작의 가장 빠른 순간은 K1의 모터보다 빠를 수 있습니다. ROBOTIS의 dance1도 무릎이 모터 최고 속도의 139%를 요구합니다. 그래서 동작을 만들 때 **한계의 80%를 넘는 순간만 늦추고**, 느린
부분에서 다시 따라잡습니다. 학습에서도 80%를 넘으면 점수가 깎입니다. 모터의 한계 자체는 설정으로 없앨 수 없습니다.

2026년 12월 29일 이전에 만든 동작에는 이 제한이 없습니다. 저장소를 새로 받고 `python3 k1.py train my_dance`를 다시 실행하면 자동으로 적용됩니다. 모션을 다시 뽑을 필요는 없습니다. 더 여유를 두려면
`tools/prepare_k1.py --speed-limit 0.7`처럼 값을 낮추세요.

### 팔 간격

사람은 허리에 손을 얹거나 팔을 허벅지에 스치지만, K1은 손이 커서 그대로 따라 하면 손이 몸에 부딪힙니다. 그래서 영상에서 만드는 동작은 손과 팔뚝을 몸에서 약 2.5 cm 떨어뜨리고, 학습에서도 2 cm보다
가까워지면 점수가 깎입니다. 4분 41초짜리 체조에서 팔이 몸에 닿는 시간이 7.6%에서 0%가 되었습니다. 이전에 만든 동작에도 다음 학습 때 자동으로 적용됩니다.

## 3. 로봇에 설치하기

`ai_sapiens` 0.5.0 이상이 필요합니다(BlinkMimic 정책 지원). 이 문서는 0.8.1을 기준으로 확인했습니다.

**먼저 K1을 갠트리에 매달고 로봇 프로그램을 멈추세요.** 프로그램이 로봇을 세워 두고 있을 수 있어서, 켜져 있으면 `deploy`는 아무것도 하지 않고 끝납니다. 로봇에서:

```bash
cycloctl service stop --container ai_sapiens --name ai_sapiens_sim2real
```

그다음 이 컴퓨터에서 실행합니다. `SERIAL`은 로봇 뒷면에 적힌 시리얼 번호입니다. 접속 방법은 ROBOTIS의 [SSH 문서](https://docs.robotis.com/docs/systems/aisapiens/development_guide/ssh)에 있습니다.

```bash
python3 k1.py deploy my_dance --host root@k1-SERIAL.local --check    # 준비됐는지 보기만 함
python3 k1.py deploy my_dance --host root@k1-SERIAL.local            # 설치
```

`deploy`가 하는 일은 다음과 같습니다. **로봇의 관절은 움직이지 않습니다.**

1. 내보낸 파일이 없거나 오래됐으면 `export`부터 합니다. MuJoCo 시험에서 한 대라도 넘어졌으면 보내지 않습니다.
2. 파일을 컨테이너로 복사하고 설정에 동작을 추가한 뒤 다시 빌드합니다. ROBOTIS의 `dance1`, `dance2`는 건드리지 않습니다.
3. 실제 로봇 프로그램으로 모든 정책을 읽어 봅니다. 이때 관절 명령은 꺼져 있고, 로봇의 통신과도 분리되어 있습니다.
4. 하나라도 실패하면 설정과 정책을 이전 상태로 되돌립니다.
5. 조종기에서 고를 `Mode` 번호를 보여줍니다. 번호(06부터)가 이미 쓰이고 있으면 다음 빈 번호를 씁니다.

| 하고 싶은 일 | 방법 |
|---|---|
| 새로 학습한 정책으로 바꾸기 | `deploy`를 다시 실행 |
| 로봇에서 빼기 | `--remove` 추가 |
| 로봇이 다른 컴퓨터에만 연결되어 있음 | `runs/k1_my_dance/robot` 폴더를 그 컴퓨터(맥도 됨)로 복사하고 폴더 안에서 `python3 deploy.py --host root@k1-SERIAL.local` |
| 시뮬레이션 PC의 컨테이너에 설치 | `--host local` |
| ROBOTIS 소프트웨어 업데이트 | 먼저 `--remove`로 빼고, 업데이트한 뒤 다시 `deploy` |

<details>
<summary>명령 없이 손으로 설치하기</summary>

내보낸 폴더(`runs/k1_my_dance/robot/`)를 로봇으로 복사한 뒤 그 안에서 실행합니다. `/data/ai_sapiens`는 ROBOTIS 문서에 나온 K1 안의 경로입니다. 설정 파일은 백업되고, 되돌리려면 `--remove`를 붙입니다.

```bash
python3 install.py /data/ai_sapiens
```

그다음 **컨테이너 안에서** 다시 빌드합니다.

```bash
cd ~/ros2_ws && colcon build --symlink-install --packages-select ai_sapiens_sim2real --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
```

`mimic/` 안의 `policy.onnx`, `sim2real.yaml`, `.csv`는 한 벌입니다. 다른 학습의 파일과 섞지 마세요.
</details>

### 3-1. 미리 만든 춤 묶음

dance1·dance2는 바로 설치할 수 있게 묶어 [Releases](https://github.com/rllab-postech/MimicNow_k1/releases)에 올려 두었습니다. 이 저장소가 없어도 됩니다. 로봇과 연결된 컴퓨터(맥도 됨)에서:

```bash
curl -LO https://github.com/rllab-postech/MimicNow_k1/releases/download/k1-robot-dance-v0.2/k1_robot_dance.tar.gz
tar xzf k1_robot_dance.tar.gz
python3 k1_robot_dance/deploy.py --host root@k1-SERIAL.local --check    # 준비됐는지 보기만 함
python3 k1_robot_dance/deploy.py --host root@k1-SERIAL.local            # 설치
```

위에서 설명한 `deploy`와 같습니다. 저장소에서 `python3 k1.py export dance`로 만드는 것과 같은 정책입니다. 이전 묶음 v0.1을 설치했다면 새것이 대신합니다.

**처음 시험할 때는 dance2가 가장 여유 있습니다** (무릎 속도가 모터 한계의 70%, dance1은 80%).

## 4. 움직이지 않고 확인하기

먼저 ROBOTIS의 MuJoCo 환경에서 조종기까지 포함해 연습하세요 (`./run_k1_tmux.sh --sim --keyboard`). 로봇에서는 명령을 내보내지 않는 상태로 켜 봅니다.

```bash
ros2 launch ai_sapiens_sim2real ai_sapiens_sim2real.launch.py robot:=k1 command_publisher_enabled:=false
```

오류 없이 `Damping` 상태로 시작하고, 조종기로 고른 동작 이름이 로그에 나오는지 확인합니다. 파일이 빠졌거나 크기가 맞지 않으면 여기서 멈춥니다.

### 조종기에서 동작 고르기 (RadioMaster Pocket)

번호는 설치할 때 마지막에 나온 `Mode` 번호입니다. 다른 동작을 설치하지 않았다면 dance1이 06, dance2가 07입니다.

1. MDL 옆 휠을 누르고, `EDIT`가 깜박일 때 돌려 번호를 고른 뒤 다시 누릅니다.
2. 스위치로 상태를 바꿉니다.

| SC | SB | 상태 |
|---|---|---|
| 위 | | `Damping` |
| 가운데 | | `ReadyPose` |
| 아래 | 위 | `Velocity` (걷기, 혼자 서 있기) |
| 아래 | 아래 | 고른 동작 시작 |

동작을 멈추려면 SB를 맨 위로 올립니다. 화면의 동작 이름은 조종기 안에 저장된 목록이라 새 번호의 이름은 비어 있거나 다를 수 있습니다. 로봇이 보는 것은 번호이니,
**로봇 프로그램의 로그에 나온 이름으로 확인하세요.** 다른 조종기의 버튼은 `ai_sapiens_sim2real/config/teleop/`에 있습니다.

## 5. 갠트리에서 시험하기

1. 갠트리에 매단 채 시작하고, 비상정지가 되는지 먼저 확인합니다.
2. [조종기](#조종기에서-동작-고르기-radiomaster-pocket)로 `Damping` → `ReadyPose` → 두 발을 바닥에 → `Velocity` 순서로 K1이 혼자 서게 합니다. `ReadyPose`는 자세만 잡을 뿐 균형을 잡지 않습니다.
3. 짧고 느린 동작부터, 갠트리를 연결한 채 끝까지 실행합니다.
4. 소리, 떨림, 모터 온도를 봅니다. 멈추려면 `Velocity`로 돌리고(SB를 맨 위로), 위험하면 비상정지를 쓰세요. **갠트리 없이 `Damping`(SC 위)으로 바꾸면 힘이 빠져 넘어집니다.** 시뮬레이션에서도 그랬습니다.
5. 여러 번 안정적으로 끝난 뒤에만 갠트리를 풉니다.

동작이 끝나면 로봇은 걷기 정책(`Velocity`)으로 넘어갑니다. 마지막 자세가 서 있는 자세와 많이 다르면 이때 흔들릴 수 있습니다.

## 확인한 것과 확인하지 못한 것

| | |
|---|---|
| 입력을 만드는 방식이 ROBOTIS의 공식 시험 데이터와 같음 | 확인. 코드를 올릴 때마다 GitHub에서 자동으로 다시 검사 |
| ROBOTIS의 C++ 코드가 파일을 읽고 같은 입력을 만듦 | dance1·dance2로 확인 |
| 내보낸 ONNX가 원래 정책과 같은 출력을 냄 | 확인 |
| MuJoCo에서 지연, 잡음, 밀기, 로봇 편차를 견딤 | 동작마다 시험 |
| ROBOTIS의 ROS 2 프로그램(0.8.1)이 설정과 정책을 읽음 | dance1·dance2로 확인 (x86 PC, CPU) |
| `deploy`의 설치, 업데이트, 제거, 실패 시 되돌리기 | PC에서 빌드한 0.8.1로 확인. 실제 K1의 SSH와 컨테이너에서는 하지 않음 |
| ROBOTIS의 ROS 2 프로그램으로 동작 실행 | ROBOTIS의 시뮬레이션에서 확인 (아래) |
| 실제 K1에서 실행 | 하지 않음 |

### ROBOTIS 프로그램 전체로 한 시뮬레이션

ROBOTIS의 `ai_sapiens` 0.8.1을 PC에서 빌드해 로봇 프로그램, 관절 제어기, 안전 제어기, 갠트리가 있는 MuJoCo 시뮬레이션을 실제 시간으로 함께 돌렸습니다. RadioMaster와 같은 메시지로
`Damping` → `ReadyPose` → 바닥에 내리기 → `Velocity` → 갠트리 풀기 → 춤 → `Velocity` 순서를 그대로 거쳤습니다.

| | 넘어지지 않고 완주 | 끝날 때 벗어난 거리 |
|---|---|---|
| dance1, 저장소의 정책 (속도 제한) | 4/4 | 4~8 cm |
| dance2, 저장소의 정책 (속도 제한) | 4/4 | 2~6 cm |
| dance1, 묶음 v0.1 | 6/6 | 1~4 cm |
| dance2, 묶음 v0.1 | 6/6 | 1~7 cm |

기본 조건(v0.1은 3번, 저장소의 정책은 1번), 마찰 0.4, 무게 +10%, 무게 -10%입니다. 춤이 끝난 뒤 SB를 내려 둔 채로 있어도 춤이 다시 시작되지 않았습니다.
춤 도중에 SB를 맨 위로 올려 멈추기는 5번 모두 넘어지지 않고 섰습니다. SC를 위로 올려 `Damping`으로 바꾸면 넘어졌습니다(1번).
센서 잡음, 밀기, 실제 모터와 통신의 지연은 이 시험에 없습니다. 정책 계산은 로봇의 GPU가 아니라 PC의 CPU로 했습니다.
