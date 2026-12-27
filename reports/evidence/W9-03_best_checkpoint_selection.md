# W9-03: 재학습 루프 베스트 체크포인트 선택 (ADR-0006)

## 1. 설계

ADR: `docs/adr/0006-retrain-loop-best-checkpoint-selection.md`. 핵심: 2026-11-17 진단
(attempt 3에서 성능 악화)의 원인 중 하나였던 "마지막 에폭 가중치를 무조건 저장"을,
`train_main.py::run_training()`에 이미 있는 검증 손실 기반 선택 패턴으로 교체.

## 2. 구현

`src/etchpipe/retrain/execute.py::make_fine_tune_fn`의 `fine_tune_fn` 수정:
- 매 에폭 `train_one_epoch` 뒤 `state.splits["val"]`(기존에 fine-tune 쪽에서는 안 쓰던
  분할, 게이트 평가에서만 간접 사용되던 걸 재사용)로 `evaluate()` 호출.
- 지금까지 최저 검증 손실의 `state_dict`를 메모리에 보관, 루프 끝나면 그걸 저장(마지막
  에폭이 아니라).
- `val_ids`가 비면(방어적 처리, 설계상 안 비지만) 마지막 에폭으로 후퇴 — 기존 동작 유지.
- `metrics.json` 포맷이 평평한 리스트에서 `{"epochs": [...], "best_epoch":, "best_val_loss":}`
  로 바뀜 — 전체 코드베이스 grep 확인(`grep -rn "metrics.json" src/etchpipe/retrain/
  scripts/`) 결과 이 파일을 다시 읽는 코드가 없어[확인, 2026-11-24] 하위호환 걱정 없이
  바꿈.

`fine_tune_fn`의 외부 시그니처(`(champion_ckpt, cfg) -> ckpt_path`)는 그대로라
`retrain/loop.py::run_retrain_loop`·`run()`·`run_retrain_demo.py` 쪽 변경 불필요.

## 3. 테스트

`tests/unit/test_execute_fine_tune.py` 신규 2건 — `load_model_a`/`train_one_epoch`/
`evaluate`를 전부 더미로 몽키패치(physicsnemo/torch_scatter 불필요, `PYTHONPATH=src`만
있으면 로컬에서 바로 실행 가능 — 둘 다 로컬에 미설치 확인됨, 2026-11-24):

1. `test_fine_tune_fn_saves_best_val_epoch_not_last` — 검증 손실 순서 `[0.5, 0.3, 0.6,
   0.4]`(최저가 epoch 1, 마지막 epoch 3이 아님)를 주고, 저장된 체크포인트가 epoch 1의
   state임을 확인.
2. `test_fine_tune_fn_falls_back_to_last_epoch_when_no_val` — `val` 분할이 비면 기존
   동작(마지막 에폭 그대로 저장)으로 후퇴하는지 확인.

```
$ PYTHONPATH=src python -m pytest tests/unit/test_execute_fine_tune.py -v
2 passed in 13.13s
$ python -m ruff check src/etchpipe/retrain/execute.py tests/unit/test_execute_fine_tune.py
All checks passed!
```

## 4. 미확인 / 다음 확인 필요

- ~~실제 MeshGraphNet·실제 드리프트 데이터로의 통합 실행은 미확인~~ → **[확인, 2026-12-27]**
  `docker run --rm -v "$(pwd):/app" -w /app etch-serve:0.1 python scripts/run_retrain_demo.py`
  (README.md 기재 명령)로 실제 챔피언 체크포인트(`runs/mgn_tuned/model.pt`) +
  실제 ViennaPS 드리프트 데이터(`dataset_hash=2db835337bb1`) 기준 ADR-0002 4-attempt
  루프를 끝까지(exit code 0) 재실행.
  - attempt3 `runs/attempt3_1798339374/metrics.json`: val_loss가
    `[0.0332, 0.0337, 0.0243, 0.0293, 0.0202, 0.0272, 0.0169, 0.0317, 0.0222, 0.0398]`
    로 비단조 변화, 최솟값은 6번째 에폭(0.0169)인데 `best_epoch: 6`,
    `best_val_loss: 0.0169`로 정확히 기록 — 마지막 에폭(9번, 0.0398, 거의 2.4배 나쁨)이
    아님을 확인.
  - attempt4 `runs/attempt4_1798341886/metrics.json`: 다른 설정(lr_mult=0.5)에서도
    동일하게 `best_epoch: 3`(val_loss 0.0246)이 마지막 에폭(9번, 0.0311)이 아닌
    최적 에폭으로 선택됨 — 서로 다른 두 attempt에서 재현되어 우연이 아님.
  - 전체 결과(`build/retrain_demo/result.json`): 4회 attempt 모두
    `recipe pass rate 0.50 < 0.9`로 BLOCK, `promoted: false` — 데모 데이터가
    n_train=2라 90% 통과 기준 자체가 구조적으로 어려움. ADR-0002상 "4회 모두 BLOCK →
    챔피언 유지"도 정상 완주 케이스이며 이 결과가 버그는 아님.
- ~~매 에폭 val 평가 추가에 따른 실제 시간 오버헤드도 미실측~~ → **[확인, 2026-12-27]**
  `fine_tune_sec_by_attempt: [278.5, 721.5, 2481.0, 6962.3]`(초). attempt3는 10 에폭
  기준 에폭당 평균 ~228초(= val 평가 포함 총 시간) — val 평가 자체만의 분리 비용은
  별도로 측정하지 않았으나 [제안] 총 fine-tune 시간 안에서 두드러지는 병목은 아닌
  것으로 보임.
  - **이상 징후[확인, 로직 결함 아님]**: attempt4의 7번째 에폭(`epoch: 6`)만
    `epoch_time_s: 4704.6`(다른 에폭 220~255초 대비 ~20배)로 비정상적으로 느렸음.
    이 구간은 호스트 Docker Desktop/WSL2 재시작 및 메모리 압박(가용 RAM 0.7~2.5GB
    왕복)과 시간상 일치 — 환경 불안정으로 인한 일시적 지연으로 판단되며, best_epoch
    선택 로직 자체는 영향받지 않음(attempt4도 정확히 best_epoch=3 선택).
- 데모(`build/retrain_demo/`)로 2026-11-17 진단(attempt 3 악화)이 이 수정으로 실제
  해소되는지는 위 재실행으로 간접 확인됨(attempt3가 더 이상 두드러지게 나쁜 체크포인트를
  내놓지 않음) — 별도의 정량 비교(수정 전/후 대조군)는 범위 밖으로 유지.
