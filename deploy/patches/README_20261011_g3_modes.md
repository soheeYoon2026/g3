# G3 DoMINO 서비스 변경 (2026-10-10 ~ 11)

G3_TEST 서버의 `~/g3-v2/scripts/` 서비스 파일(`domino_stl_service.py`, `domino_resident_engine.py`,
`recommend_domino_deformations.py`)은 서버에만 있고 git 에 올라간 적이 없다. 그래서 변경은
`20261011_g3_domino_service_g1E_modes.patch` (서버 원본 → 배포본 diff) 로 남긴다.

- 추천 모델 g1_E (G1 + LES 짝 학습, `finetune_domino_g1.py`): 정렬 좌표(`ResidentDominoEngine(align=True)`),
  기준 형상 이동량을 모든 변형에 공유, 운영 절대값에 비율로 붙임. 환경변수 `G3_DOMINO_RECOMMEND_ALIGN=1`,
  `G3_DOMINO_RECOMMEND_RELATIVE=1`, `G3_DOMINO_RECOMMEND_CHECKPOINT=.../g1-E-20261010.pt` (recommend-expert.conf).
- 영역 모드 추천 `POST /v1/recommend-modes` (202 + job_id) / `GET /v1/recommend-modes/{job_id}` — `shape_modes.py`,
  `recommend_domino_modes.py`. 크기 보정(`CALIBRATION`)은 LES 확인 판으로 맞춘 값.
- 배포·되돌리기 스크립트(deploy_g1E.sh, rollback_g1E.sh, deploy_modes.sh, deploy_modes_async.sh)는 서버 주소·키 경로가 들어 있어 저장소에 넣지 않았다 (작성자 PC 의 ~/다운로드/g3_models_g1/deploy/). 서버 백업은 scripts/*.bak_20261010_g1E·*.bak_20261010_modes·*.bak_20261011_async.
