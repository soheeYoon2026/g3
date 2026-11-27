# G3 DoMINO 서비스: 업로드 그림 검사 (2026-11-27)

G3_TEST 의 `~/g3-v2/scripts/domino_stl_service.py` 는 서버에만 있으므로, 변경은
`20261127_g3_domino_service_image_gate.patch` (서버 원본 → 배포본 diff) 로 남긴다.
적용: 2026-11-27 08:45 UTC, `g3-domino-inference` (포트 8005) 재시작.

## 무엇을 하나

규칙 문(`aox_g3/upload_gate.py`) 옆에서 업로드가 "흐름 방향에 맞게 놓인 완성차"인지 본다. 판정만 붙이고 추론은 막지 않는다.

- 그림 검사: 모델 좌표(`flow_axis`, `orient()` 와 같은 회전)로 돌린 법선 그림 10장 → DINOv3 ViT-L/16 (고정) →
  차처럼 보이는지 점수, 상류·위에서 본 그림이 앞·지붕인지(방향).
- 기하 검사: 바닥판·풍동 바닥, 대칭 반쪽 모델, 거친 메쉬.
- `combine()`: 규칙 문이 `full_car` 인데 위 검사 중 하나가 걸리면 `unsure` + 이유. 규칙 경고를 `full_car` 로 올리지 않는다.
- 응답 `upload_gate.image_check` 에 점수·방향·기하 값, `timings` 에 `upload_gate_seconds`(약 3.7 초, CPU, 잠금 밖),
  `image_gate_seconds`(약 0.14 초, GPU, `INFERENCE_LOCK` 안).

## 서버에서 바뀐 것

| 위치 | 내용 |
|---|---|
| `scripts/domino_stl_service.py` | 이 패치. 원본 백업 `domino_stl_service.py.bak_20261127_imagegate` |
| `aox_g3/image_gate.py`, `aox_g3/dinov3_lite.py` | 이 저장소의 같은 파일 (sha256 일치 확인) |
| `var/image-gate/model.npz`, `pose_model.npz` | 학습된 검사 모델 (`var/` 는 git 밖) |
| `/mnt/instance-store/models/dinov3-vitl16-pretrain-lvd1689m/` | DINOv3 가중치 (config.json, model.safetensors) |

- 서비스 venv 에는 아무것도 설치하지 않았다. `dinov3_lite.py` 는 transformers 의 DINOv3 모델 코드를 torch 만으로
  옮긴 것 (Apache 2.0, 출처 표기) 이고, transformers 판과 출력이 비트 단위로 같다 (265건 확인).
  transformers 를 깔면 huggingface_hub 가 1.22 → 2.5 로 올라가 DoMINO 쪽이 깨질 위험이 있었다.
- 가중치는 DINOv3 License (Meta) — 상업 사용 허용, 서버 안에서만 쓰고 배포하지 않는다.
- 인스턴스 스토어가 지워지면 그림 검사만 `unknown` 이 되고 기하 검사·규칙 문·추론은 그대로다.
- 환경변수: `G3_IMAGE_GATE=0` 끄기, `G3_GATE_SLOTS`(기본 2) 동시 검사 수, `IMAGE_GATE_DINO_DIR`, `IMAGE_GATE_DATA`.

## 확인

- 적용 전: 서버 venv(Python 3.12, numpy 2.4, torch 2.11)에서 5건이 로컬과 점수·방향·기하 값 모두 일치.
- 적용 후 실제 `/v1/infer`: 차(+x) → `full_car`; 기둥 위 Ahmed 몸체 → `unsure`("does not look like a complete car");
  같은 차를 `-x` 로 → `unsure`("from upstream (-x) it looks like the rear").
- 시험·성능·한계 전체: 작성자 PC `~/2026/software/acoustic/dino_g3/image_gate/README.md` (265 서버 사례로 학습·평가,
  독립 검증 5갈래). 주요 한계: 포뮬러·오픈휠 차와 밴은 "차 같지 않음" 경고, 차 바닥보다 작은 판·롤링로드 벨트는 못 잡음.

## 되돌리기

```
cd ~/g3-v2 && cp scripts/domino_stl_service.py.bak_20261127_imagegate scripts/domino_stl_service.py \
  && sudo systemctl restart g3-domino-inference
```
