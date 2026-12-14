# ADR-0010: 드리프트 감지→재학습 자동 트리거 + champion 동적 조회

- 날짜: 2026-11-25
- 상태: **승인(사용자 결정 2026-11-25, W9-06 진행 지시 — GitHub Actions 캐시 방식
  명시적 선택, 두 차례 재확인 후 동일 답변)**
- 영향 파일: `src/etchpipe/registry/registry.py`(신규 `resolve_artifact_path`),
  `src/etchpipe/serve/inference.py`(기존 로직을 공용 함수로 교체, 동작 불변),
  `src/etchpipe/retrain/execute.py`(신규 `current_champion_ckpt`, `run()` 수정),
  `scripts/run_drift_monitor.py`(champion 동적 조회로 교체),
  `.github/workflows/drift-retrain-schedule.yml`(신규),
  `docs/project-checklist.md` W9-06.
- CLAUDE.md 작업규칙 6: `run()`의 기본 champion 소스가 바뀌는 행동 변경(새 선택 인자가
  아니라 기존 동작 자체가 바뀜)이라 ADR 선행.

## 배경 — 두 개의 독립적인 문제

W9-06("드리프트 감지→재학습 자동 트리거") 설계 중 그 전제 자체에 있던 두 가지 공백을
발견했다. 둘 다 고치지 않으면 자동 트리거를 쌓아도 의미가 없다고 판단해 이 ADR
하나로 같이 묶는다.

### 문제 1: champion이 고정 baseline에 박혀 있었다

`retrain/execute.py::CHAMPION_CKPT`와 `scripts/run_drift_monitor.py::MGN_TUNED_CKPT`가
둘 다 `runs/mgn_tuned/model.pt`(최초 수동 등록 baseline, `mgn_tuned_ep2`)로
하드코딩돼 있었다. 레지스트리가 이미 다른 모델(예: 실존하는
`mgn_retrain_20261112T212130`)을 champion으로 가리키고 있어도 이 둘은 그걸 몰랐다.
서빙 쪽(`serve/inference.py::load_champion`)은 이미 W7-01(2026-11-13)에서 같은 문제를
겪고 고쳤었다("champion이 재학습 산출물로 바뀌며 `/predict`가 503을 내던 버그") — 그
수정이 재학습 루프·모니터로는 전파되지 않았던 것.

**영향**: 자동 재학습이 한 번이라도 승격되면, 그 뒤로 `python -m etchpipe.retrain run`과
드리프트 모니터는 영원히 그 이전(구버전) baseline만 보고 반복한다 — 승격 자체가
무의미해진다. 자동 트리거를 추가하면 이 괴리가 사람 눈에 안 보이게 매주 조용히
반복된다.

### 문제 2: GitHub 호스팅 러너는 영속 디스크가 없다

`data/`·`runs/`·`registry/`는 전부 `.gitignore` 대상이다(`runs/mgn_tuned/model.pt`
등 몇 개 예외 제외). 기존 `retrain-demo.yml`은 "registry에 쓰지 않는다"로 설계해 이
문제를 원천적으로 피했다 — 진짜 자동 트리거(`retrain.execute.run()`을 실제로
호출해 실제 registry를 갱신)는 이 회피를 쓸 수 없다. GitHub 호스팅 러너
(`ubuntu-latest`)는 매 실행마다 완전히 새 디스크에서 시작해, 스케줄 워크플로우가
돌 때마다 지금까지 쌓인 champion/registry 상태가 없는 빈 디스크를 보게 된다.

## 결정

### 결정 1 — champion 동적 조회로 교체

`registry/registry.py`에 공용 함수 `resolve_artifact_path(model_id, legacy_paths,
retrain_runs_root)` 추가 — `serve/inference.py::_artifact_path_for`가 이미 하던 로직
(최초 등록분은 고정 매핑, 그 외는 `<retrain_runs_root>/<model_id>/model.pt` 규칙)을
그대로 추출해 공용화. `serve/inference.py`는 이 함수로 위임하도록 교체(기존
monkeypatch 테스트 7건 전부 그대로 통과 확인 — 동작 불변).

`retrain/execute.py`에 `current_champion_ckpt()` 추가 — `Registry(REPO_ROOT /
"registry").current_champion()`로 model_id를 얻고 `resolve_artifact_path`로 실제
경로를 찾는다. 레지스트리에 champion이 전혀 없으면(최초 부트스트랩 전)
`CHAMPION_CKPT`(baseline, git에 커밋된 파일이라 항상 존재)로 후퇴. `run()`이 이제
`CHAMPION_CKPT` 상수 대신 이 함수를 호출 — fine-tune 시작점과 게이트 비교 기준
(`make_gate_fn(state, champion_ckpt=champion_ckpt)`) 둘 다 실제 현재 champion을
쓴다. `scripts/run_drift_monitor.py`도 동일하게 교체, 어떤 champion을 체크했는지
결과 JSON에 `champion_ckpt` 필드로 기록(추적 가능하게).

**범위 제외**: `scripts/run_retrain_demo.py`/`run_gate_negative.py`/
`run_model_comparison.py`는 바꾸지 않는다 — 데모·회귀 비교·벤치마크는 "고정된 알려진
기준점"이 필요한 성격이라(실제 운영 champion과 무관하게 재현 가능해야 함), 동적
조회로 바꾸면 오히려 재현성을 해친다.

### 결정 2 — GitHub Actions 캐시로 상태 지속(사용자 선택, 명시적 한계 인정)

사용자에게 세 가지 선택지(①GH Actions 캐시 ②self-hosted 러너 전제 ③자동 실행 없이
감지·알림만)를 제시했고, **①GH Actions 캐시**를 선택(2026-11-25, 재확인 질문에도
동일 답변). 설계:

- `.github/workflows/drift-retrain-schedule.yml`(신규): `schedule`(매주 월요일 03:00
  UTC[제안, 임의 기본값]) + `workflow_dispatch`(수동 테스트용).
- 드리프트 모니터링 raw 시뮬레이션(ViennaPS, 레시피당 8~47분 — 10개면 수시간
  [확인, `run_drift_sim.py` 독스트링])은 `configs/sim/live.yaml` 해시로 캐시
  (`actions/cache@v4`) — 설정이 안 바뀌면 재시뮬레이션 생략.
- `registry/`·`runs/retrain/`는 `actions/cache/restore`(접두사 `restore-keys`로 가장
  최근 저장분 복원) + `actions/cache/save`(매 실행마다 새 키로 저장, `if: always()`)
  조합으로 "누적 스냅샷"처럼 이어간다.
- `check_drift` 결과(`reports/eval/W6-02_drift_monitor.json`)의 `triggered` 필드를
  `jq`로 읽어 `true`일 때만 `python -m etchpipe.retrain run` 실행.
- 결과(드리프트 모니터 JSON + 재학습 증거 JSON)는 워크플로우 아티팩트로 업로드.

**2026-11-25 보완(실행 전 코드 리뷰로 발견, 사용자 요청으로 수정)**: 최초 설계는
`data/drift_monitor/`(모니터링용 10개)만 캐시했는데, `retrain.execute.run()`의
`DriftState()`가 요구하는 **재학습용** 드리프트 데이터(`data/drift/`, train 40/
val 10/golden_drift 10 = 60개, 모니터링용과 완전히 별개 레시피셋)와, 게이트 C
(val-40 재확인)가 요구하는 **원본** 400개 데이터셋(`data/raw`+
`data/processed/4b8c0ce1bc98`+`data/splits.json`)을 빠뜨려, `triggered=true`가
뜨는 순간(또는 게이트 A를 통과하는 순간) `FileNotFoundError`로 죽는 구조였다 —
champion 동적 조회(결정 1) 코드에 도달하기도 전에 실패. 보완:

- `data/drift`: `data/drift_monitor`와 같은 방식(`configs/sim/live.yaml` 해시 키
  캐시)으로 추가, 캐시 미스 시 `scripts/run_drift_data_gen.py`로 자동 재생성(2~6시간
  — `triggered`일 때만 돌게 조건을 걸어 평소엔 불필요한 재시뮬레이션을 피함).
- `data/raw`+`data/processed`+`data/splits.json`: **2026-11-25 2차 보완(사용자
  지시, 방법 1 채택)** — 캐시 미스 시 ViennaPS 재시뮬레이션(400개, 불가능) 대신
  이미 공개된 GitHub Release를 `gh release download`로 받아 자동 복구한다[확인,
  2026-11-25 — 자산을 실제로 받아 구조 확인: `<run_id>/meta.json` 400개
  (ood0000~19, 나머지 r####) + `recipes.json`]. 받은 뒤 `scripts/gen_splits.py`
  (raw 불필요, 고정 seed 순수 계산 — [확인, 코드 직접 읽음])로 `data/splits.json`
  생성, W3-04 당시와 동일한 명령(`process_dataset(..., max_workers=4)`)으로
  ETL. 결과 `dataset_hash`가 `execute.py::VAL40_GRAPHS_ROOT`가 하드코딩한
  `4b8c0ce1bc98`와 다르면(`data/processed/4b8c0ce1bc98` 디렉터리 부재)
  워크플로우가 `::error::`로 명시적 실패 — 조용히 틀린 채 넘어가지 않게.

  최초(2026-11-25) 사용한 자산은 `data-v1-n400` 태그/`etch-raw-n400.zip`였고,
  "W3-12 버그 수정 전 버전이지만 OOD 레시피만 건드렸고 게이트 C는 val 분할만
  써서(`_val40_run_ids`) 무관하다"고 판단했다. 이 판단은 **평가 결과 정합성**
  관점에선 맞지만 **해시 재현** 관점에선 틀렸음이 2026-12-10 실제 실행으로
  드러났다(`compute_dataset_hash`가 분할 구분 없이 400개 전부를 해시) — 상세
  경위와 해결(2026-12-11, `data-v1.1-n400` 태그로 재업로드)은 아래 "명시적으로
  인정하는 한계" 4번 참고. 현재 워크플로우는 `data-v1.1-n400` 태그/
  `etch-raw-n400-v1.1.zip` 자산을 사용한다.

**명시적으로 인정하는 한계**[제안, 전부 실제 스케줄 실행으로 재확인 전]:

1. **진짜 영속 저장소가 아니다** — GitHub의 캐시 LRU 정책(저장소당 10GB, 7일 미접근
   시 삭제)에 그대로 종속된다. 캐시가 지워지면 이 워크플로우는 아무 경고 없이
   "최초 실행"처럼 재부트스트랩한다(champion이 baseline으로 후퇴).
2. **CI의 registry와 사용자 로컬 PC의 registry가 분리된, 서로 다른 레지스트리가
   될 수 있다** — 이 워크플로우가 자동으로 승격한 모델은 사용자의 로컬 디스크에는
   나타나지 않는다(반대도 마찬가지). 통합(단일 진짜 champion)은 이 ADR의 범위가
   아니다 — 그러려면 실제 영속 스토리지(self-hosted 러너 또는 외부 저장소)가
   필요하고, 사용자가 명시적으로 이 비용을 피하는 쪽을 선택했다.
3. **콜드 캐시(`live.yaml` 변경 직후) 시뮬레이션이 GitHub Actions 기본 작업 시간
   한도(6시간)를 넘길 수 있다** — 모니터링 10개(최대 7.8시간)뿐 아니라 보완된
   재학습용 60개(`data/drift`, 최대 수배)도 같은 위험을 가진다. 이 경우 워크플로우가
   중간에 강제 종료되고(`if: always()` 저장 단계가 못 돌 수 있음) 데이터가 일부만
   남을 수 있다 — 재시도(다음 스케줄 또는 수동 `workflow_dispatch`)가 필요하다.
   이번 ADR에서 해결하지 않음(시간 상자를 쪼개 여러 실행에 나누는 설계는 범위 밖,
   필요해지면 별도 ADR).
4. ~~**`data/raw`(원본 400개) GitHub Release 다운로드 경로는 현재 상태로는 항상
   실패한다**~~ → **2026-12-11 해결됨**[확인]. 발견 당시(2026-12-10) 경위:
   당초(2026-11-25) 예상했던 한계는 (a) Release 자산 삭제·태그 변경 시 다운로드
   실패, (b) ETL 비결정론 — 였는데, 실제로 실행해보니 (b)가 아니라 **W3-12
   범위 판단 자체의 공백**이 원인이었다: `etl.py::compute_dataset_hash`는 OOD를
   포함한 400개 run_id 전체의 `params_hash`로 해시를 낸다(분할별로 구분하지
   않음) — 당시 Release 자산(`data-v1-n400`/`etch-raw-n400.zip`)의 OOD 12개
   (`ood0004,07,08,09,10,12,13,14,15,17,18,19`)는 W3-12 수정 전 값이라, 로컬
   raw(수정 후)와 다른 `dataset_hash`가 나왔다(실측: 구 Release로는
   `d36013b016bd`, 로컬 raw로는 기대대로 `4b8c0ce1bc98` — 같은 ETL 코드·같은
   splits.json으로 직접 재현해 교차검증함). "게이트 C는 val 분할만 써서 OOD는
   무관하다"는 **평가 결과 정합성** 관점에선 맞지만(두 raw 어느 쪽으로 ETL해도
   val 그래프 자체는 동일), **해시 재현** 관점에선 틀렸음이 드러났다 — 이 때문에
   당시 다운로드 경로는 매번 `::error::` 가드에 걸려 Gate C를 한 번도 통과시키지
   못했다(조용히 틀리진 않지만, 자동화 자체가 기능하지 않는 상태).

   **해결**: 사용자가 네 가지 대안(Release 재업로드/해시 규칙에서 OOD 제외/동적
   해시/현 상태 유지) 중 **Release 자산 재업로드**를 선택(ADR-0007 "실행 주체"
   원칙에 따라 실제 업로드는 사용자가 직접 수행, Claude는 자산 준비·검증만).
   로컬 `data/raw`(W3-12 수정 후, 400개 전부)를 그대로 패키징해 새 불변 태그
   `data-v1.1-n400`(자산 `etch-raw-n400-v1.1.zip`, 기존 `data-v1-n400`은
   ADR-0007 결정 2에 따라 보존·미변경)으로 업로드[확인, 2026-12-11 — 격리된
   디렉터리에서 다운로드→`gen_splits.py`→`process_dataset` 재실행해
   `dataset_hash=4b8c0ce1bc98` 정확히 재현 검증 완료, ETL 582.3초]. 워크플로우의
   `gh release download` 대상을 `data-v1.1-n400`/`etch-raw-n400-v1.1.zip`으로
   갱신. 2026-12-14 실제 GitHub Actions `workflow_dispatch`(run id
   `49188028554`)에서도 `dataset_hash=4b8c0ce1bc98`가 정확히 재현돼
   `::error::` 가드 없이 통과함을 확인[확인] — 로컬 드라이런뿐 아니라 실제
   환경에서도 해결 완료. 상세 근거: `reports/evidence/W9-06_drift_retrain_auto_trigger.md` §7, §9.
5. **동시 실행 시 레지스트리 캐시 경합**[제안, 2026-12-10 코드 리뷰 지적, 미해결]:
   `concurrency:` 그룹을 안 걸어서, 스케줄과 수동 `workflow_dispatch`가 겹치면
   각자 자기 `run_id` 키로 따로 저장하고 다음 실행은 그중 "가장 최근 것" 하나만
   복원한다 — 둘 중 하나의 champion 승격이 조용히 무시될 수 있다. 고치려면
   `concurrency:` 그룹으로 동시 실행 자체를 막아야 하는데, 그러면 "콜드런이
   길면 다음 스케줄이 건너뛰어진다"는 새 트레이드오프가 생겨 별도 사용자 결정이
   필요 — 이번 보완에서는 미해결로 남김.

**2026-12-10 코드 리뷰 보완(`/code-review high`, 사용자 요청 — 푸시 전, 수동
`workflow_dispatch` 테스트 전에 먼저 정적 리뷰)**: 8건 발견, 실제 수정한 것:

1. **캐시 불변 키 + "부분 실패"를 "완료"로 영구 저장**[확인, 코드 리뷰]: `data/raw`
   캐시 저장이 `if: always()`인데 적중 판정은 `data/raw`가 비어있지 않음만 봤다 —
   ETL이 중간에 실패해도 `data/raw`만 저장되면, 캐시 키(`original-dataset-v1`)가
   불변이라 다음 실행부터 영원히 `data/processed`/`splits.json` 없는 상태로
   고착된다. 같은 문제가 `data/drift_monitor`·`data/drift`(모니터링/재학습용
   drift raw)에도 있었다 — 둘 다 `actions/cache@v4`(복원+자동저장 결합형)를 써서,
   시뮬레이션이 중간에 죽어도(잡 타임아웃 등) GitHub가 그 부분 상태를 그대로
   저장해버리는 구조였다. **수정**: 세 캐시 전부 restore/save로 분리하고, 적중
   판정을 "완료 조건"(data/raw: processed+splits+raw 셋 다 존재, drift_monitor/
   drift: `find ... -name meta.json | wc -l`로 완료 레시피 수를 직접 세어 10개/
   60개와 비교)으로 강화, 저장도 해당 생성 스텝이 실제로 `success`했을 때만 하도록
   조건을 걸었다.
2. **레지스트리 캐시 부분 손실 시 무한 크래시 루프 위험**[제안, 정확한 발생 경로는
   코드 리뷰 지적, 실제 재현은 못함]: `restore-keys` 접두사 복원이 `registry/
   current`는 가리키는데 대응하는 `runs/retrain/<ts>/model.pt`가 없는 손상 상태를
   들고 오면 `current_champion_ckpt()`가 `RuntimeError`로 죽고, 그 죽은 상태가
   다음 `if: always()` 저장에 그대로 다시 저장돼 "baseline으로 우아하게
   재부트스트랩"이라던 원래 주장과 달리 복구가 안 될 수 있었다. **수정**: 레지스트리
   복원 직후 `current_champion_ckpt()`를 미리 호출해 검증하는 스텝을 추가 —
   실패하면 손상으로 간주해 `registry/current`를 지우고 다음 스텝부터 baseline
   경로로 흐르게 한다.
3. **레거시 champion 경로 매핑이 `execute.py`에 또 하드코딩돼 있었다**[확인, 코드
   리뷰 — `inference.py`의 `_ARTIFACT_PATHS`와 별개로 `{"mgn_tuned_ep2":
   CHAMPION_CKPT}`를 인라인으로 썼다, W7-01이 고치려던 바로 그 "경로가 두 곳에
   따로 있다가 벌어지는 불일치" 패턴 재발 위험]. **수정**: `execute.py`가
   `inference.py`의 `_ARTIFACT_PATHS`를 그대로 import해서 쓰도록 교체(단일 소스).
4. **champion 무결성 검증 누락**[확인, 코드 리뷰]: `serve/inference.py::
   load_champion`은 SHA-256 무결성 검증(`reg.verify_artifact`)을 하는데
   `current_champion_ckpt()`는 안 했다 — 서빙과 재학습이 같은 champion에 다른
   신뢰 기준을 적용하는 셈이었다. **수정**: 같은 검증을 추가.
5. **`model_id`가 빈 문자열인 엣지케이스**[확인, 코드 리뷰]: `if model_id is None`
   만 체크해 포인터 파일이 존재하지만 내용이 빈 문자열인 경우(강제 종료로 끊긴
   쓰기 등)를 못 잡았다 — `pathlib`이 빈 문자열 세그먼트를 접어버려 의도치 않은
   경로를 보게 될 수 있었다. **수정**: `if not model_id`로 교체(`inference.py`와
   동일 패턴).
6. **`make_gate_fn`의 기본 파라미터가 옛 baseline으로 고정**[확인, 코드 리뷰 —
   지금은 `run()`이 항상 명시적으로 넘겨서 실제 버그는 아니었지만, 이 ADR 전체의
   요점(champion은 더 이상 보통 baseline이 아님)과 모순되는 함정이었다]. **수정**:
   기본값 제거, 필수 인자로 변경 — 유일한 다른 호출부(`run_retrain_demo.py`, 의도
   적으로 baseline 고정을 씀)는 그 값을 명시적으로 넘기도록 수정.
7. 동시 실행(스케줄+수동) 시 레지스트리 캐시 키 충돌로 한쪽의 champion 승격이
   조용히 사라질 수 있다는 지적[제안, 코드 리뷰 — 실제 동시 실행 설정(동시성 제한
   없음)에서는 발생 가능하나, 실제로 두 실행이 겹친 사례는 없어 재현 못함]은 이번에
   고치지 않았다 — 해결하려면 `concurrency:` 그룹으로 동시 실행 자체를 막아야
   하는데, 그러면 "콜드런이 길어지면 다음 스케줄이 건너뛰어진다"는 새 트레이드오프가
   생겨 사용자 판단이 필요하다. 아래 "명시적으로 인정하는 한계"에 추가.
8. 단위테스트(`tests/unit/test_execute_champion_resolution.py`): 기존 4건을
   `reg.register()`(카드까지 생성, 실제 운영 경로와 동일) 기반으로 재작성 + 신규
   2건(빈 문자열 포인터 후퇴, 무결성 불일치 시 RuntimeError) 추가 — 총 6건, 전부
   PASS[확인].

## 비용·트레이드오프

- 결정 1(champion 동적 조회)은 위험이 작다 — 기존 `serve/inference.py` 패턴을 그대로
  재사용, 단위테스트로 세 경로(baseline/재학습 산출물/찾을 수 없음) 모두 확인.
- 결정 2(스케줄+캐시)는 "자동화는 됐지만 신뢰도는 낮다" — 위 한계 3가지를 사용자가
  이미 알고 선택했다. 실제 스케줄 실행으로 캐시 적중률·콜드런 소요 시간을 재확인한
  적은 없음[미확인] — 다음 실제 스케줄 실행(또는 `workflow_dispatch` 수동 테스트) 때
  재확인 필요.

## 대안 (기각)

- **self-hosted 러너 전제**: 사용자가 유지비(전력 설정 켜둔 PC)를 감당하지 않는 쪽을
  선택(두 번째 재확인에서도 동일 선택) — 기각.
- **자동 실행 없이 감지·알림만(GitHub Issue 등)**: 체크리스트 원문이 요구한
  "`retrain.execute.run()` 호출에 연결"에 못 미침 — 기각(사용자가 캐시 방식으로
  실제 자동 실행을 선택).
- **champion 조회를 손대지 않고 트리거만 추가**: 문제 1을 그대로 둔 채 자동화를
  쌓으면 자동화가 매주 조용히 틀린 걸 반복하게 됨 — 기각, 이번 ADR에 같이 포함.
