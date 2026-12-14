# W9-06: 드리프트 감지→재학습 자동 트리거 (ADR-0010)

## 1. 설계 중 발견한 두 가지 선행 문제

설계 착수 직후 두 가지 공백을 발견해 사용자에게 보고하고 먼저 처리했다(둘 다
ADR-0010에 같이 포함):

1. **champion 하드코딩**: `retrain/execute.py::CHAMPION_CKPT`·`scripts/
   run_drift_monitor.py::MGN_TUNED_CKPT`가 둘 다 `runs/mgn_tuned/model.pt`(최초
   baseline)로 고정돼 있어, 자동 재학습이 한 번이라도 승격되면 그 뒤로 영원히
   구버전만 보고 반복하는 문제. `serve/inference.py`는 W7-01에서 이미 같은 문제를
   고쳤지만 그 수정이 전파되지 않았었다.
2. **GitHub 호스팅 러너는 영속 디스크가 없음**: `registry/`·`runs/`·`data/`가 전부
   `.gitignore` 대상이라, 스케줄 워크플로우가 돌 때마다 빈 디스크에서 시작한다.
   사용자에게 지속 방식 3가지(GH Actions 캐시/self-hosted 러너/감지-알림만)를
   제시 — 질문을 두 번(사용자가 "다시 물어봐줘"로 재확인 요청) 거쳐 **GH Actions
   캐시** 선택 확정(2026-11-25, 두 차례 동일 답변).

## 2. 구현

### champion 동적 조회

- `registry/registry.py`: 공용 함수 `resolve_artifact_path(model_id, legacy_paths,
  retrain_runs_root)` 추가 — `serve/inference.py::_artifact_path_for`의 기존 로직을
  그대로 추출.
- `serve/inference.py`: `_artifact_path_for`가 위 함수로 위임하도록 교체 — 모듈
  전역(`_ARTIFACT_PATHS`/`_RETRAIN_RUNS_ROOT`)을 호출 시점에 그대로 읽어 넘겨 기존
  monkeypatch 테스트 7건 동작 불변.
- `retrain/execute.py`: `current_champion_ckpt()` 추가 — 레지스트리의 실제 현재
  champion을 조회, 없으면 `CHAMPION_CKPT`(baseline)로 후퇴, 아티팩트를 못 찾으면
  `RuntimeError`. `run()`이 `CHAMPION_CKPT` 상수 대신 이 함수를 쓰도록 교체(fine-tune
  시작점·게이트 비교 기준 둘 다).
- `scripts/run_drift_monitor.py`: `MGN_TUNED_CKPT` 상수 제거, `current_champion_ckpt()`
  로 교체. 결과 JSON에 `champion_ckpt` 필드 추가(어떤 champion을 체크했는지 추적
  가능하게).
- **범위 제외**: `run_retrain_demo.py`/`run_gate_negative.py`/`run_model_comparison.py`
  는 그대로(고정 기준점이 필요한 성격 — 데모·회귀 비교·벤치마크).

### 스케줄 자동 트리거

- `.github/workflows/drift-retrain-schedule.yml`(신규): 매주 월요일 03:00 UTC
  cron[제안, 임의 기본값] + `workflow_dispatch`(수동 테스트). `retrain-demo.yml`과
  같은 의존성 설치(torch/physicsnemo/ViennaPS 한 잡에 전부).
- `actions/cache@v4`로 `data/drift_monitor`를 `configs/sim/live.yaml` 해시 키로
  캐시(설정 안 바뀌면 수시간짜리 재시뮬레이션 생략).
- `actions/cache/restore`(접두사 복원) + `actions/cache/save`(매 실행 새 키,
  `if: always()`)로 `registry/`·`runs/retrain/`를 "누적 스냅샷"처럼 이어감.
- `reports/eval/W6-02_drift_monitor.json`의 `triggered`를 `jq`로 읽어 `true`일 때만
  `python -m etchpipe.retrain run` 실행, 결과를 워크플로우 아티팩트로 업로드.

## 3. 테스트

```
$ PYTHONPATH=src python -m pytest tests/unit/test_inference.py tests/unit/test_registry.py \
    tests/unit/test_execute_champion_resolution.py tests/unit/test_execute_fine_tune.py \
    tests/unit/test_monitor.py -q
31 passed in 20.57s
$ python -m ruff check .
All checks passed!
```

신규 테스트: `tests/unit/test_registry.py`에 `resolve_artifact_path` 3건(고정 매핑/
재학습 산출물 규칙/못 찾음), `tests/unit/test_execute_champion_resolution.py`(신규
파일) 4건(레지스트리 없음→후퇴, 레거시 model_id, 재학습 산출물, 아티팩트 없음→
RuntimeError) — 전부 torch 모델 로드 없이 레지스트리 레이어만 검증(`DriftState`
(`data/drift/raw` 필요)와 분리). 기존 `test_inference.py` 7건은 리팩터링 후에도
전부 그대로 통과(동작 불변 확인).

워크플로우 YAML 문법은 PyYAML로 파싱 확인(`on:` 키가 `True`로 뜨는 건 PyYAML 1.1의
알려진 표기 문제 — `retrain-demo.yml` 등 기존 워크플로우도 똑같이 나옴, 실제 GitHub
Actions 파서와는 무관함[확인]).

## 4. 2026-11-25 보완 — 실행 전 코드 리뷰로 발견한 구조적 공백

사용자가 "실행하지 말고 (감지→자동화가 이어지는 구조인지) 확인해달라"고 요청해
`execute.py::run()`/`make_gate_fn`을 끝까지 코드로 추적한 결과, 최초 구현이
`data/drift_monitor/`(모니터링용 10개)만 캐시하고 두 가지를 빠뜨렸던 걸 발견:

1. `DriftState()`가 요구하는 **재학습용** 드리프트 데이터(`data/drift/`, 60개,
   모니터링용과 완전히 별개 레시피셋) — `run()`의 첫 줄에서 바로
   `FileNotFoundError`로 죽는 구조였다. champion 동적 조회 코드(이번 항목의 핵심)에
   도달하기도 전에 실패.
2. 게이트 C(val-40 재확인)가 요구하는 **원본** 400개 데이터셋(`data/raw`+
   `data/processed/4b8c0ce1bc98`+`data/splits.json`) — 게이트 A를 통과하는, 즉
   자동화가 "거의 성공"하는 순간에 또 죽는 구조였다.

수정: `.github/workflows/drift-retrain-schedule.yml`에 `triggered==true`일 때만
도는 캐시·생성 단계 추가 — `data/drift`는 `data/drift_monitor`와 같은 방식
(`live.yaml` 해시 키 + 캐시 미스 시 `scripts/run_drift_data_gen.py` 자동 재생성),
`data/raw`류는 캐시만 추가(재생성 스크립트가 없음을 확인 — `scripts/` 전체를
훑어 400개 규모를 자동으로 다시 만드는 경로가 없다는 걸 검증). 상세 근거는
ADR-0010 "2026-11-25 보완" 절·"명시적으로 인정하는 한계" 4번 참고.

```
$ python -m ruff check .
All checks passed!
```
(YAML 자체는 파이썬 로직이 아니라 lint 대상 아님 — PyYAML로 파싱해 22개 스텝·
`if` 조건이 의도대로 들어갔는지 구조만 확인, 실행은 하지 않음.)

## 5. 2026-11-25 3차 보완 — `data/raw` 자동 시딩(사용자 지시, "방법 1")

W9-06을 완료 처리하기 전, 사용자에게 `data/raw` 캐시의 시딩 방법 세 가지(① 이미
공개된 GitHub Release/HF에서 워크플로우 안에서 다운로드 ② self-hosted 러너로
1회 시딩 ③ 로컬 zip을 새 자산으로 업로드)를 설명했고, **①을 선택** — 구현 전에
실제로 릴리즈 자산을 받아 검증했다:

- `gh release view data-v1-n400 --repo code5312/Automation-Project-etch-AI` →
  자산 `etch-raw-n400.zip`(42,061,104 bytes) 확인.
- 실제로 받아서(`gh release download`) zip 내부 구조 확인[확인, 2026-11-25]:
  `<run_id>/meta.json`+`snapshots/` 400개(ood0000~0019 20개, 나머지 `r####` 380개)
  + 최상위 `recipes.json`(400개 `{run_id, params}` 평면 리스트, split 태그 없음).
- `scripts/gen_splits.py`를 직접 읽어 raw를 전혀 읽지 않는 순수 결정론적 계산
  (고정 seed 20261027)임을 확인 — 다운로드한 raw에 대해 바로 돌려도 안전.
- `reports/evidence/W3-04_stats_dataset_hash.md`에서 `dataset_hash=4b8c0ce1bc98`를
  만든 정확한 명령(`process_dataset('data/raw', splits, 'data/processed',
  THETA_KEYS, max_workers=4)`)을 찾아 그대로 워크플로우에 반영.
- W3-12 버그(OOD만 영향) 범위를 재확인 — 게이트 C는 `val` 분할만 쓰므로(OOD 전혀
  안 씀) 이 자산이 버그 수정 전 버전이어도 이 용도엔 무관함을 재확인.

`.github/workflows/drift-retrain-schedule.yml`에 "Download+process original
dataset if cache missed" 스텝 추가 — 캐시 미스일 때만 다운로드+ETL, 결과
`dataset_hash`가 `4b8c0ce1bc98`와 다르면(`data/processed/4b8c0ce1bc98` 디렉터리
부재) `::error::`로 명시적 실패(조용히 틀린 채 넘어가지 않음). 검증 다운로드는
스크래치패드에서만 수행하고 삭제, 프로젝트 데이터 디렉터리는 건드리지 않음.

## 6. 2026-12-10 코드 리뷰 보완(`/code-review high ea34cac..HEAD`, 사용자 요청)

푸시·수동 `workflow_dispatch` 테스트 전에 정적 코드 리뷰부터 하기로 사용자가 결정
(시간 제약 없음, 코드/워크플로우 전체를 먼저 보고 CI에서 같은 버그를 수시간 뒤
발견하는 비용을 피하려는 목적). 8건 발견, 전부 검토 후 7건 실제 수정, 1건(동시
실행 캐시 경합)은 트레이드오프 상의가 필요해 한계로만 문서화(ADR-0010 참고).

리뷰어가 직접 재실행한 기존 테스트 28건 PASS 확인(레지스트리 3건+champion 조회
4건+test_execute.py+test_inference.py) — 리뷰 시작 시점 기준.

수정 내역(상세 근거는 ADR-0010 "2026-12-10 코드 리뷰 보완" 참고):

1. **캐시 불변 키 + 부분 실패 영구 고착**[확인] — `data/raw`/`data/drift_monitor`/
   `data/drift` 세 캐시 전부 restore/save 분리, 적중 판정을 "완료 조건"(개수·
   디렉터리 존재 전부 확인)으로 강화, 저장도 생성 스텝이 `success`했을 때만.
   `.github/workflows/drift-retrain-schedule.yml` 전면 수정(23→26 스텝).
2. **레지스트리 캐시 부분 손실 시 크래시 루프 위험**[제안] — 복원 직후
   `current_champion_ckpt()`를 미리 호출해 검증하는 신규 스텝(`Verify restored
   registry consistency`) 추가, 실패하면 `registry/current`를 지워 baseline으로
   재부트스트랩.
3. **champion 레거시 매핑 중복**[확인] — `execute.py`가 `inference.py::
   _ARTIFACT_PATHS`를 공용으로 import하도록 교체(전엔 `{"mgn_tuned_ep2":
   CHAMPION_CKPT}`를 따로 하드코딩).
4. **무결성 검증 누락**[확인] — `current_champion_ckpt()`에 `reg.verify_artifact`
   (SHA-256) 추가 — `serve/inference.py::load_champion`과 동일 신뢰 기준.
5. **빈 문자열 `model_id` 엣지케이스**[확인] — `if model_id is None` → `if not
   model_id`로 교체(`inference.py`와 동일 패턴).
6. **`make_gate_fn` 기본 파라미터가 옛 baseline**[확인, 현재는 무해했지만 함정] —
   기본값 제거, 필수 인자화. 유일한 다른 호출부 `scripts/run_retrain_demo.py`는
   `champion_ckpt=CHAMPION_CKPT`를 명시적으로 넘기도록 수정(동작 동일, 암묵적
   기본값 의존만 제거).
7. **동시 실행 캐시 경합**[제안, 미해결] — `concurrency:` 그룹을 걸면 "콜드런이
   길면 다음 스케줄이 건너뛰어진다"는 새 트레이드오프가 생겨, 이번엔 고치지 않고
   ADR-0010 "명시적으로 인정하는 한계" 5번으로 문서화만 함.

테스트: `tests/unit/test_execute_champion_resolution.py` 기존 4건을
`reg.register()`(카드까지 생성, 실제 운영 경로와 동일하게) 기반으로 재작성 +
신규 2건(`falls_back_when_champion_pointer_is_empty`,
`raises_on_integrity_mismatch`) 추가 — 총 6건.

```
$ python -m ruff check src/etchpipe/retrain/execute.py scripts/run_retrain_demo.py \
    tests/unit/test_execute_champion_resolution.py
All checks passed!
$ PYTHONPATH=src python -m pytest tests/unit/test_execute_champion_resolution.py \
    tests/unit/test_registry.py tests/unit/test_inference.py -q
27 passed in 20.04s
```

`tests/unit/test_execute.py`/`test_execute_fine_tune.py`/`test_monitor.py`(torch
경로 포함, 더 무거움) 회귀 확인은 실행 중[미확인 — 백그라운드 실행, 완료 시
갱신].

워크플로우 YAML은 PyYAML로 재파싱해 26개 스텝·각 스텝의 `if`/`id`가 의도대로
들어갔는지 구조 확인(`drift.outputs.triggered`/`seed_dataset.outcome`/
`run_monitor_sim.outcome`/`gen_drift_train.outcome` 네 조건 전부 출력으로
직접 확인) — 실행은 하지 않음[확인, 정적 검증만].

## 7. 2026-12-10 실행 확인 — `data/raw` 자동 다운로드 경로가 실제로는 항상 실패함(결함 발견)

로컬 드라이런으로 §5의 "Release 자산 → ETL → `4b8c0ce1bc98` 재현" 가정을 실제로
실행해 검증한 결과, **틀렸다는 게 확인됐다**[확인, 2026-12-10 — 아래 실제 실행
결과]:

1. 다운로드한 Release 자산(`etch-raw-n400.zip`)을 스크래치 디렉터리에서 ETL
   → `dataset_hash=d36013b016bd` (기대값 `4b8c0ce1bc98`와 다름).
2. 로컬 `data/raw`(프로젝트 실제 데이터, 읽기만 함, 출력은 스크래치)를 **같은**
   `splits.json`·ETL 코드로 돌림 → `dataset_hash=4b8c0ce1bc98` (기대값과 일치,
   597초) — ETL 코드·환경 자체는 결정론대로 정확히 동작함을 확인.
3. 두 raw 디렉터리의 `meta.json["params_hash"]`를 run_id 400개 전부 직접 비교 →
   **정확히 OOD 12개**(`ood0004,07,08,09,10,12,13,14,15,17,18,19`)만 다르고, 나머지
   388개(train 300+val 40+test 40, 그리고 나머지 OOD 8개)는 전부 동일.

**결론**: "W3-12는 OOD만 건드렸고 게이트 C는 OOD를 안 쓴다"는 §5의 판단은 **데이터
정합성 관점에선 맞다**(게이트 C가 실제로 읽는 val 그래프는 어느 쪽 raw로 ETL해도
내용이 같다) — 하지만 `etl.py::compute_dataset_hash`는 `process_dataset`을 통해
**분할 구분 없이 400개 run_id 전체**의 `params_hash`를 묶어 해시를 낸다
(`run_ids = sorted({rid for group in splits.values() for rid in group})`,
OOD 포함). 그래서 OOD 12개의 값이 다른 것만으로도 전체 `dataset_hash`가 달라져,
`.github/workflows/drift-retrain-schedule.yml`의 "Download+process original
dataset if cache missed" 스텝은 **매번** `data/processed/4b8c0ce1bc98`를 만들지
못하고 `::error::` 가드에 걸려 실패한다 — 조용히 틀리진 않지만(가드는 의도대로
동작), Gate C 경로 자체가 이 상태로는 한 번도 통과할 수 없다. §5("2026-11-25
3차 보완")에서 "[확인]"으로 표기했던 "이 용도엔 무관" 판단은 **해시 재현 가능성
에 대해서는 틀렸다**로 정정한다 — 실행 없이 코드만 추적해 내린 판단의 공백이
실제 실행으로 드러난 사례.

고치지 않음(사용자 결정 필요 — 외부 서비스 쓰기 또는 인터페이스/해시 규칙 변경이라
CLAUDE.md 규칙상 임의로 진행할 수 없음):
- Release 자산을 W3-12 수정 후 raw로 재업로드(외부 서비스 쓰기, ADR-0007 범위상
  사용자 승인 필요).
- `compute_dataset_hash`/`process_dataset`이 해시 계산에서 OOD를 제외하도록 변경
  (해시 규칙 변경, CLAUDE.md 작업규칙 6 — ADR 선행 필요, 기존 `4b8c0ce1bc98` 자체도
  이 규칙 아래 계산된 값이라 파급 범위 재검토 필요).
- 워크플로우가 하드코딩된 `4b8c0ce1bc98` 대신 ETL이 실제로 계산한 해시를 동적으로
  쓰도록 변경(`execute.py::VAL40_GRAPHS_ROOT` 쪽 인터페이스 변경, 역시 ADR 필요).

### 7.1. 2026-12-11 해결 — Release 자산 재업로드[확인]

사용자가 `AskUserQuestion`으로 제시한 네 가지 대안 중 **"Release 자산 재업로드
(외부 서비스 쓰기)"**를 선택. ADR-0007 "실행 주체" 결정에 따라 실제 업로드는
Claude가 아닌 사용자가 직접 수행 — Claude는 자산 준비·검증까지만 담당.

절차:
1. 로컬 `data/raw`(W3-12 수정 후)에서 `splits.json` 공식 400개 run_id의
   `meta.json`+`snapshots/*.vtp`와 `data/recipes.json`(400개)을 격리된 스테이징
   디렉터리로 복사(비공식 잔여 디렉터리 13개 제외).
2. `zipfile` 모듈로 패키징 → `etch-raw-n400-v1.1.zip`(7287개 파일,
   42,129,060 bytes — 원본 42,061,104 bytes와 유사, 400개 중 12개 레시피만
   내용이 다르므로 예상된 크기).
3. **업로드 전 검증**: 새 zip을 별도 격리 디렉터리에 풀고 `gen_splits.py`로
   `splits.json` 재생성 후 `process_dataset` 재실행 → `dataset_hash=4b8c0ce1bc98`
   정확히 재현(ETL 582.3초) — 기대값과 일치 확인.
4. 사용자가 직접 `gh release create data-v1.1-n400 ...`로 업로드 실행, 완료 후
   `gh release view data-v1.1-n400 --json tagName,assets`로 확인[확인,
   2026-12-11 — 자산 `etch-raw-n400-v1.1.zip`, 42,129,060 bytes, sha256 digest
   존재, state=uploaded]. 기존 `data-v1-n400` 태그는 ADR-0007 결정 2(버전
   불변성)에 따라 보존, 변경하지 않음.
5. `.github/workflows/drift-retrain-schedule.yml`의 "Download+process original
   dataset if cache missed" 스텝을 `data-v1.1-n400`/`etch-raw-n400-v1.1.zip`을
   가리키도록 갱신(기존 `data-v1-n400`/`etch-raw-n400.zip` 참조 제거).

2026-12-14 실제 GitHub Actions 환경에서 `workflow_dispatch`로 수동 실행해 확인
완료 — 아래 §9 참고[확인].

## 8. 미확인 / 다음 확인 필요

- ~~**스케줄 워크플로우 자체의 실제 실행은 미확인**~~ → 2026-12-14 해결, §9 참고.
- **GH Actions 캐시의 알려진 한계**(ADR-0010 "명시적으로 인정하는 한계" 참고) —
  캐시 LRU 삭제, CI-로컬 레지스트리 분리, 콜드런 6시간 타임아웃 위험(재학습용
  60개 포함) — 전부 사용자가 이미 인지하고 선택한 트레이드오프이며, 실제로 그
  한계가 발현되는지는 아직 실측 전[제안].
- GitHub Release 자산이 미래에 삭제·태그 변경되면 다운로드 스텝이 실패한다
  (사용자 팀 소유 공개 Release라 통제 가능하지만 외부 요인)[제안].
- ~~`python -m etchpipe.retrain run` 실제 실행... CI 또는 Docker 환경에서 재확인
  필요~~ → 2026-12-14 CI에서 실제 실행 확인(§9), `promoted=False`로 종료.

## 9. 2026-12-14 main 머지 + 스케줄 워크플로우 실제 수동 실행[확인]

**main 머지**: 같은 기간 `origin/main`에 별도 PR(#12 `codex/drift-trigger-cpu`,
#13 `codex/fno-serving-main`)이 머지돼 `registry.py`/`retrain/__main__.py`/
`retrain/execute.py`/`serve/inference.py` 4개 파일이 이 브랜치와 충돌했다.
`git merge-tree`로 먼저 안전하게(워킹 트리 변경 없이) 충돌 내용을 확인한 결과
전부 **서로 다른 기능이 같은 위치에 독립적으로 추가된 형태**(로직이 실제로
상충하는 충돌 아님) — `_replace_text`/`resolve_artifact_path` 공존,
`--device`/`run-batch`·`etl-batch` 서브커맨드 공존, `make_gate_fn`의 "기본값
제거(이번 세션 수정)" + "`record_profiles`/`record_gate_progress` 콜백(main
신기능)" 공존, `_artifact_path_for`를 공용 `resolve_artifact_path`로 교체(동작
동일, `batch.py`가 쓰는 공개 `artifact_path_for`는 그대로 유지)로 수동 해소.
해소 전후로 격리된 임시 worktree에서 두 번 실제로 머지→치환→`ruff check`(클린)
→`pytest`(241~244 passed, 0 failed — `test_run_sim.py`/`test_fno.py`/
`test_serve.py`/`test_retrain_batch.py`는 `origin/main` 단독 상태에서도 동일하게
실패하는 이 PC의 사전 존재 환경 문제(cp949 로캘 YAML 인코딩, 루프백 소켓 차단)임을
직접 재현해 확인했으므로 게이트에서 제외)까지 검증한 뒤 실제 브랜치에 적용(머지
커밋 `f6779c6`), PR #14로 `main`에 머지.

**스케줄 워크플로우 등록**: `workflow_dispatch`/`schedule` 트리거는 **default
브랜치(main)에 파일이 있어야 GitHub가 인식·등록한다**는 사실을 `gh workflow
list`로 직접 확인(머지 전엔 목록에 안 나타남, 머지 후 `active`로 등록됨) — 그
전까지 "`--ref`로 다른 브랜치를 지정하면 된다"고 잘못 안내했던 걸 바로잡음.

**실제 수동 실행**(`gh workflow run drift-retrain-schedule.yml --ref main`,
run id `49188028554`, job id `151316287514`): 전체 28개 스텝 **전부 success**,
00:53:49~02:37:06(약 1시간 43분)[확인, `gh api repos/.../actions/jobs/151316287514`
직접 조회]. 핵심 확인 사항:
- `Decide trigger` 성공 + 조건부 스텝(`Restore drift training data cache` 등)이
  스킵되지 않고 실행됨 → `triggered=true`로 실제 판정됨을 확인.
- `Download+process original dataset if cache missed` 성공, 로그에
  `"dataset_hash": "4b8c0ce1bc98"` 정확히 출력 → `::error::` 가드 미실행 →
  §7.1의 `data-v1.1-n400` 재업로드 수정이 실제 Actions 환경에서도 동작함을 확인.
- `Run auto-retrain loop if triggered` 성공, 로그: `champion_ckpt=.../runs/
  mgn_tuned/model.pt`(CI 레지스트리가 비어 있어 baseline에서 시작, 예상대로),
  `dataset_hash=94892b305f74`(이번 드리프트셋), `promoted=False`(4회 시도 모두
  BLOCK) — ADR-0002 에스컬레이션 표가 허용하는 정상 종료 상태이지 결함 아님.
- 나머지 캐시 저장 스텝(`drift_monitor`/`drift`/`registry`/원본 400개) 전부 success.

결론: W9-06의 핵심 목표(드리프트 감지→재학습 자동 트리거, champion 동적 조회,
`data/raw` 자동 복구)가 실제 스케줄 워크플로우에서 처음부터 끝까지 정상 동작함을
확인했다. (재학습이 매번 승격으로 이어진다는 뜻은 아니며, 이번 드리프트셋에서는
BLOCK으로 끝난 것도 정상 범위.)
