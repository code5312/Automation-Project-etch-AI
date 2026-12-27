# 프로젝트 체크리스트: 식각 공정 AI 대리 모델의 검증·재학습 자동화 파이프라인

- 기준: `project-definition.md` v0.1(초안), `project-design.md` v0.1(초안)
- 항목 ID: `W<주차>-<번호>`. 참조: `FR-xx`(설계서 §3 요구사항 목록), `S0~S6`(설계서 §14), `D§`(설계서 장)
- 표기: **[확인]** 실행 검증됨 / **[제안]** / **[미확인]**

## 사용 규칙

- 항목 완료 = 코드 + 테스트 + CI 통과 + **증거 한 줄**(실행한 명령과 출력 요약)을 항목 끝에 기록. 증거 없으면 체크하지 않는다.
- 동시 진행 최대 2개. 스파이크는 시간 상자를 넘기면 대안으로 전환한다.
- 증거 파일은 `reports/evidence/`에 저장해 커밋한다. 파일명 규칙: `W<주차>-<번호>_<설명>.md|json|log`
- 정의서·설계서와 현실이 어긋나면 코드를 억지로 맞추지 말고 문서 수정 항목(`DOC-`)으로 기록한다.
- 선택 범위(정의서 5.2)는 **증거 ①②가 모두 확보되기 전에는 착수하지 않는다.**

## 핵심 증거 추적

| 증거 | 합격 기준 | 위치 | 주차 | 상태 |
|---|---|---|---|---|
| ① 게이트 차단 | 정상 통과, 노이즈·1에폭 모델 차단, 해시·골든 변조 차단(코드 2) | `reports/evidence/` + CI `gate-negative` 로그 | 2(더미), 5(실모델) | [x] W5-09 |
| ② 재학습 완주 | 모니터→생성→변환→학습→게이트→승격, 무개입 **자동 반복(최대 4회, ADR-0002)** 포함 완주, 전/후 오차 | `reports/evidence/retrain_*.json` | 6 | [x] W6-05/06 |

---

## 1주차: 스파이크와 뼈대

목표: 프로젝트가 돌아간다는 것과 위험 항목의 판정을 확보한다.

### 뼈대
- [x] W1-01 저장소 생성(공개), 설계서 §6 폴더 구조, `docs/`에 문서 3개, 루트 `CLAUDE.md`, `seed/`에 기존 참고 코드 이동 — 증거: `reports/evidence/W1-01_repo_skeleton.md`. `git init`+`origin` 설정(커밋·푸시는 안 함). seed/의 실제 참고 코드 11개를 역할별로 이동(C1→`src/etchpipe/sim/`, C2→`src/etchpipe/etl/`, 스모크 스크립트→`scripts/`, k8s 매니페스트→`deploy/k8s/`). 기존 `deploy/k8s/sim-job.yaml`이 local 변형 내용으로 잘못 들어가 있던 것을 올바른 파일로 교체.
- [x] W1-02 `.gitignore`(`data/`, `runs/`, `registry/`, `reports/` 중 evidence 제외, `*.vtp` 중 `golden/`·`tests/fixtures/` 제외), 시크릿 스캔(pre-commit) — 증거: `reports/evidence/W1-02_gitignore_secrets.md`. `detect-secrets scan --all-files` 결과 0건(컨테이너 실행).
- [x] W1-03 환경 3종 의존성 고정 파일(`requirements-sim/train/serve.txt`), 설치 재현 확인 [확인된 조합 기준] — 증거: `reports/evidence/W1-03_{sim,train,serve}_install.md`. 컨테이너 클린 설치로 3종 모두 import 성공. sim은 OS 라이브러리(`libgl1` 등) 추가 필요를 발견해 `docker/Dockerfile.sim`에 반영함. 설계서 §6에 따라 pyvista(ETL용)는 sim이 아니라 train 쪽으로 재배치하고 재검증.
- [x] W1-04 GitHub Actions `pr-check`(린트, 단위 테스트, `import viennaps` 스모크, 금지 표현 검사) — 증거: `reports/evidence/W1-04_pr_check_dryrun.md`. 4개 잡 모두 로컬 컨테이너 드라이런 통과(ruff, pytest 6건, viennaps import, 금지표현검사 — 1차 실패 1건 실제로 잡아내 README 수정). **S0 판정은 포함하지 않음**: 실제 GitHub Actions 실행(push) 전이라 미확정 — 별도 W1-S0로 남김.
- [x] W1-05 라이선스 파일: 저장소 코드 Apache-2.0, `docker/Dockerfile.sim`(ViennaPS 포함) 환경은 GPL-3.0 조건 NOTICE에 별도 표기 [사용자 결정 2026-10-27, 근거는 정의서 §11], 의존성 라이선스 표 작성 — 증거: `reports/evidence/W1-05_license.md`, `LICENSE`, `NOTICE`.

### 스파이크 (각 시간 상자 안에서 판정표 작성: `W1-S_<번호>_*.md`)
- [x] W1-S0 CI에서 ViennaPS·PyG·torch_scatter 설치 성공 — 증거: `W1-S0_ci_install.md`. 실제 GitHub Actions(run 40468419349) 4개 잡 모두 success.
- [x] W1-S1 레시피 20개 실행: 소요 시간 분포(최소/평균/최대, 코어 수), 깊이 분포 → `depth_max`·입력 범위·총 레시피 수(N) 결정 — 증거: `W1-S1_timing.md`. K=2 축소 측정(시간상자), wall 10.7~252.2s(평균 76.3s), 깊이 0.50~22.92µm. depth_max=50µm 제안, N은 2주차 정지조건 구현 후 재검증 필요.
- [x] W1-S2 같은 레시피·시드 2회 실행 → 스냅샷 일치 여부(불일치 시 비결정 요소·허용오차 정의) — 증거: `W1-S2_repro.md`. 점 개수·좌표·깊이 완전 일치(오차 0).
- [x] W1-S3 모델 A 롤아웃 사전 시험: 레시피 3~5개, 소규모 과적합 후 다단계 예측이 발산하는지 확인 — 증거: `W1-S3_rollout.md`. 완만한 선형 드리프트(폭발적 발산 아님), 원인(미수렴 학습·엣지 고정) 명확 → 진행 가능(조건부).
- [x] W1-S4 Docker 설치 확인 → `Dockerfile.sim` 빌드 → kind 클러스터 → `sim-job-local.yaml` 파드 4개 `Completed` → 파드 1개 삭제 후 재시도·이어하기 확인 — 증거: `W1-S4_kind.md`. 4/4 Completed, 파드 삭제 후 자동 재생성+skip 확인됨. cpu 리소스 과소 할당(1차 시도, 시간상자 초과로 중단) 발견·수정(cpu 1→6).
- [x] W1-S5 `MaterialIds` 0/10의 재료 매핑 확정 → `configs/etl/materials.yaml` — 증거: `W1-S5_materials.md`. **0=mask, 10=Si로 확정**(seed `etl.py` 주석은 반대로 적혀 있었음, 주석만 틀리고 실제 연산은 정상).
- [x] W1-S6 FNO 모듈 경로·시그니처를 설치본 소스에서 확인, 128×256 입력 forward/backward 1회, CPU 1에폭 시간 측정 — 증거: `W1-S6_fno.md`. `physicsnemo.models.fno.FNO`, forward 0.975s/backward 0.662s. torchvision 핀 없으면 import 자체가 깨짐을 확인.

**게이트 G1** (모두 Yes 시 2주차 진행)
1. 환경이 클린 상태에서 재현되는가 (CI 포함)
2. 레시피 N건 생성이 **5~7일 안에** 가능한가 (아니면 N 축소: 400→200)
3. S2 판정이 났는가 (일치 또는 허용오차 정의)
4. 롤아웃 사전 시험의 방향이 있는가 (S3: 진행 가능 / 후퇴 필요)
5. kind 또는 `xargs` 중 병렬 실행 경로가 확정됐는가

---

## 2주차: 워킹 스켈레톤

목표: **더미 모델**로 전체 흐름을 끝까지 돌리고 인터페이스(파일 형식·해시·종료 코드)를 고정한다.

- [x] W2-01 `run_sim`·`sim_batch`를 `etchpipe/sim/`으로 이식, `meta.json` 스키마(설계서 §3 C1), 정지 조건 구현 → FR-01, FR-03 — 증거: `src/etchpipe/sim/run_sim.py`. depth_max=50µm 정지조건 실제 시뮬레이션으로 확인(고flux 레시피가 depth_max=5로 1스텝에서 조기종료).
- [x] W2-02 `sampling`·`make_splits`(레시피 단위, 시드 고정) → FR-02 / 테스트: 같은 시드 동일 결과, 분할 교집합 0 — 증거: `tests/unit/test_sampling.py`(7건 통과). OOD는 학습범위 밖에서 별도 샘플링.
- [x] W2-03 CI 픽스처: 레시피 3개, K=3 `tests/fixtures/raw/` 생성·커밋 — 증거: 실제 ViennaPS 실행(r0000/r0001/r0002, 시드7, 109.2/23.7/56.6초), `tests/fixtures/raw/` 116KB.
- [x] W2-04 ETL 최소판: 그래프 변환, `dataset_hash`, `manifest.json` → FR-04, FR-05 (SDF는 3주차) — 증거: `tests/unit/test_etl.py`(9건). MaterialIds 주석 오류(W1-S5) 수정 반영.
- [x] W2-05 더미 모델 2종: 변위 0 예측(champion 역할), 무작위 변위(망가진 모델 역할) — 증거: `tests/unit/test_dummy_models.py`(5건).
- [x] W2-06 **지표 단위 테스트 먼저 작성 후** 지표 구현(Chamfer, depth) → 설계서 §3 C4 / 테스트: 정답=예측이면 0, 평행이동·직선·사각 트렌치 값, 순서 불변 — 증거: `tests/unit/test_metrics.py`(6건, 평행선 Chamfer=2d 해석값 검증 포함).
- [x] W2-07 `gate` 최소판(항목 1·4 + 종료 코드 0/1/2), 레지스트리 최소판(승격·`champion` 포인터·`history.jsonl`) → FR-10, FR-11 — 증거: `tests/unit/test_gate.py`(8건)+`test_registry.py`(4건). 종료코드 2는 dataset_hash·golden_hash 둘 다 독립 체크.
- [x] W2-08 서빙 최소판: `/health`, `/model`, `/predict`(더미) + API 키 필수 기동 → FR-12 — 증거: `tests/unit/test_serve.py`(6건). `ETCH_API_KEY` 없으면 import 시점에 기동 거부 확인.
- [x] W2-09 `pipeline-smoke` 워크플로: 픽스처 → ETL → 더미 학습(또는 로드) → 평가 → 게이트 → 레지스트리 → 서빙 호출 → FR-16 — 증거: `scripts/run_pipeline_smoke.py` 로컬 실행 성공(exit 0), `.github/workflows/pr-check.yml`에 `pipeline-smoke` 잡 추가.
- [x] W2-10 `gate-negative` 워크플로(더미): 정상 통과, 무작위 변위 모델 차단, `dataset_hash` 불일치 코드 2 → **증거 ① 프로토타입** — 증거: `scripts/run_gate_negative.py` 3개 케이스 모두 기대대로 동작(exit 0), CI 잡 추가.
- [x] W2-11 인터페이스 동결: 스키마·해시 규칙·종료 코드를 문서에 확정, 변경 시 ADR — 증거: `docs/adr/0001-interface-freeze.md`.

**게이트 G2**: `pipeline-smoke`와 `gate-negative`가 CI에서 초록이다. 이후 단계는 부품 교체이며 인터페이스를 바꾸지 않는다.

---

## 3주차: 실데이터와 변환

목표: 본 데이터 생성을 **백그라운드로 먼저 시작**하고, 그동안 ETL을 완성한다.

- [x] W3-01 S1 결과로 `configs/sim/base.yaml` 확정(`depth_max`, 범위, K, rays), `make_recipes`로 레시피 N건, `splits.json`(train/val/test/ood/golden) — 1차 확정: `configs/sim/base.yaml`(2026-11-03). N=410(300/40/40/20/10) 시간예산 [확인, `W3-01_probe8_depthmax_kind.md`, parallelism=2 기준 약 2.7일]. `rays`·`grid_delta`는 정확도-속도 트레이드오프 검증 없이 [미확인] 상태로 보류 — 재검토 트리거: W3-03 ETL에서 표면 노이즈/부호 SDF 이상, 또는 W4 롤아웃 오차가 과도할 때. `make_recipes`/`make_splits` 실행 완료(2026-11-03) — 증거: `reports/evidence/W3-01_recipes_splits.md`(`scripts/gen_splits.py`, `data/recipes.json` 400건, `data/splits.json` train300/val40/test40/ood20, probe8 r0000~r0007 파라미터 불변 확인). **갱신(체크리스트 재검토, 2026-11-12)**: 당시 "아직 남음"이던 골든셋(10) 선정 규칙은 W3-06(2026-11-08)에서 해결됨(`select_golden_recipes`, 중심5·경계3·극단2) — 이 항목의 체크박스가 그동안 반영 안 된 채 남아 있던 걸 뒤늦게 발견·수정.
- [x] W3-02 본 데이터 생성 시작(kind Job 또는 `xargs -P`), 진행률·실패율 요약 스크립트, 실패 건 재시도
  — 완료(2026-11-05) 증거: `reports/evidence/W3-02_gen_complete.md`(40/40 shard 전부 `Succeeded`,
  실패 0건, 400/400 run `meta.json` 완전성 확인, 로컬·GitHub Release·HF 3중 백업).
  `sim_progress.py`는 Job 완료 후(Running 파드 0개) 상태를 처리하지 못하는 한계 발견 — 후속 과제로 기록.
- [x] W3-03 ETL 완성: **부호 있는 SDF**(닫힌 폴리곤 안/밖), y 범위 자동 결정, 재료 매핑 적용 → FR-04 / 테스트: 직선·사각 트렌치에서 부호·값, 보잉 형상 안/밖, NaN 없음 — 완료(2026-11-03) 증거: `reports/evidence/W3-03_signed_sdf.md`(실제 경계선은 닫힌 폴리곤이 아닌 열린 체인임을 확인해 even-odd 규칙으로 구현, `PYTHONPATH=src python -m pytest tests/unit/test_etl.py -q` → 14 passed, 실제 fixture로 사후 확인해 NaN 없음·시간에 따라 solid 비율 감소 확인). y 범위는 `configs/sim/base.yaml`의 depth_max=50/`ood.extend`에서 `auto_yr()`로 자동 계산(옛 하드코딩 `(-30,12)`는 depth_max=50 기준으로 바닥이 잘리는 버그였음). 재료 매핑은 W2-04에서 이미 완료 확인. 부호 규약·y범위 공식은 ADR-0001 §6이 ADR 작성을 요구한 항목이라 `docs/adr/0003-signed-sdf-convention.md`로 동결(승인, 사용자 결정 2026-11-03).
- [x] W3-04 정규화 통계 `stats.json`(**train에서만**), `dataset_hash` 생성, 같은 입력=같은 출력 해시 일치 테스트 → FR-05
  — 완료(2026-11-07) 증거: `reports/evidence/W3-04_stats_dataset_hash.md` (신규 테스트 4건
  포함 `test_etl.py` 20 passed, 전체 스위트 64 passed). 실제 N=400(버그 수정분 포함)에
  처음 `process_dataset` 실행 성공, `dataset_hash=4b8c0ce1bc98`, `stats.json`
  node/edge/sdf 채널별 평균·표준편차 확인.
- [x] W3-05 데이터 검증 스크립트: 모든 run에 K+1 스냅샷, NaN 없음, 점 수>0, 깊이 단조 증가, 점 수 최대치 보고(그래프 크기 예산)
  — 완료(2026-11-07) 증거: `reports/evidence/W3-05_data_validation.md` (신규 테스트 5건
  포함 `test_etl.py` 25 passed, 전체 스위트 69 passed). 실제 N=400 전체 오류 0건,
  그래프 크기 예산(점 수 최대치)=663. `scripts/validate_data.py`.
- [x] W3-06 골든셋 확정: `golden/raw/` 10개 복사, `golden.json`, `golden_hash`, 변경 시 테스트 실패
  — 완료(2026-11-08) 증거: `reports/evidence/W3-06_golden_set.md`. 선정 규칙(중심5·경계3·
  극단2)을 SPACE 정규화 좌표의 공간 중심까지 거리로 구체화(`select_golden_recipes`),
  train split에서 10건 선정·복사, `golden_hash=e95bdca4de55`. 신규 테스트 7건 포함
  `tests/unit` 76 passed. 변조 시 테스트 실패를 수동으로도 확인(`params_hash` 변경 →
  AssertionError, 복구 후 재통과).
- [x] W3-07 베이스라인 2종: (a) 변위 0, (b) 레시피→깊이 MLP 후 직선 외삽, val 지표 기록
  — 완료(2026-11-08) 증거: `reports/evidence/W3-07_baselines.md`
  (+`W3-07_baseline_metrics.json`). 둘 다 최종 표면 1장 예측(t=0→actual_k) 기준 평가.
  신규 테스트 5건 포함 `tests/unit` 81 passed. 실제 val(40건): (a) Chamfer 평균 14.464/
  깊이오차 평균 40.964µm, (b) Chamfer 평균 8.552/깊이오차 평균 2.397µm.
- [x] W3-08 데이터 카드 초안(생성 방법·범위·알려진 한계·시뮬레이터 버전)
  — 완료(2026-11-09) 증거: `docs/data_card.md`. ViennaPS 4.5.0+ViennaLS 5.8.5, Sobol
  샘플링, N=400 실측 집계(wall_sec/final_depth_um/조기종료 194건), 파라미터 범위 표,
  golden 10건, W3-11/W3-12 버그 수정 이력과 **GitHub Release·HF가 아직 구버전**임을
  한계로 명시. 금지 표현 검사 통과(grep 0건). W8-03에서 최종본으로 갱신 예정.
- [x] W3-09 (계획 외 추가, 코드 리뷰로 발견) ETL 성능: `process_dataset`에 run_id 단위
  `ProcessPoolExecutor` 병렬화(`max_workers`, 기본값 1=기존과 동일, 회귀 없음) 추가.
  (E,N) 완전 벡터화는 실측상 6배 역효과(0.148s→0.928s)라 기각하고 레시피 단위
  병렬화만 적용 — 완료(2026-11-03) 증거: `reports/evidence/W3-09_etl_parallel.md`
  (`PYTHONPATH=src python -m pytest tests/unit/test_etl.py -q` → 15 passed, 직렬/병렬
  dataset_hash·sdf 배열 동일 확인).
- [x] W3-10 (계획 외 추가, 코드 리뷰로 발견) 서빙 API 키 비교를 `hmac.compare_digest`로
  교체(`!=` short-circuit 비교의 타이밍 공격 이론적 가능성 제거) — 완료(2026-11-03)
  증거: `reports/evidence/W3-10_api_key_timing.md`(틀린 키 401·맞는 키 200 재확인,
  Windows 소켓 환경 이슈는 이번 변경과 무관한 기존 이슈로 별도 기록).
- [x] W3-11 (계획 외 추가, 사용자 제보로 발견) SDF 내부 재료 경계 버그 수정:
  `addInterfaces=True`로 내보낸 메시의 solid-solid 내부 경계(마스크가 덮은 Si 상단)가
  외곽 경계와 MaterialIds로 구분되지 않아 짝수-홀수 교차 판정이 깨지는 버그를
  `shapely` polygonize+union 기반 필터(`_filter_internal_interfaces`)로 수정 —
  완료(2026-11-06) 증거: `reports/evidence/W3-11_sdf_internal_interface_bugfix.md`
  (기존 15건+신규 회귀 테스트 1건 = 16 passed, 전체 스위트 59 passed, 실제 fixture
  수정 전/후 비교로 버그 재현·해결 확인). `data/processed/`가 비어있어 실 데이터
  영향 없음 확인. 새 의존성 `shapely==2.2.0` 추가(사용자 확인 후).
- [x] W3-12 (계획 외 추가, 사용자 제보로 발견) OOD `ion_mean_energy` 음수 버그 수정:
  `make_ood_recipes`의 linear-scale 하한 확장(`lo - span`)이 `ion_mean_energy`에서
  음수 구간을 포함해(`lo=50 < span=75`) 물리적으로 불가능한 음수 에너지를 샘플링하던
  버그를 `max(lo-span, 1e-6)` 클램프로 수정 — 완료(2026-11-07) 증거:
  `reports/evidence/W3-12_ood_negative_energy_bugfix.md` (신규 회귀 테스트 1건 포함
  8 passed). 영향받은 ood 12건(`ood0004,07,08,09,10,12,13,14,15,17,18,19`) 재생성·
  로컬 백업 완료. **(예비 주차 갱신, 2026-11-14)** GitHub Release·Hugging Face는
  수정 전 버전 그대로 — **재업로드하지 않기로 최종 확정**(W8-03, 사용자 결정,
  `docs/data_card.md` §4). +100건 생성 계획은 처음부터 "만약"이었을 뿐 합의된 목표가
  아니었음 — 정의서 §7.3·`data/splits.json` 실측 둘 다 OOD=20이 최종 수치, **착수
  안 함으로 확정**.

**게이트 G3**: train/val/test/ood가 로드되고, 데이터 검증이 통과하며, 베이스라인 지표가 있다. 생성이 덜 끝났어도 현재 완료분으로 `v1`을 고정하고 진행한다.

---

## 4주차: 모델 A 학습과 롤아웃 판정

**역할 분담 결정(2026-11-09)**: MeshGraphNet·FNO의 **학습·오차율 확인·재확인**은 GPU 가용 팀원이
담당(아래 **[GPU 팀원]** 표기 항목). 그 외(모델 초안을 파이프라인에 매핑, 전체 흐름 1회 구성·연결)는
CPU로 계속 진행(**[CPU/매핑]** 표기). 사유: CPU 컨테이너에서 MeshGraphNet 1 epoch(레시피 5개,
전이쌍 71개)에 150~290초 소요(호스트 CPU 경쟁 포함) — 30 epoch 과적합 테스트조차 비효율적임을
실측 확인(`scripts/_overfit_probe_tmp.py`, 아래 W4-03 참고).

팀원이 전달한 MGN 초안(`runs/mgn_draft/ckpt_mgn.pt`, epoch=5, `processor.processor_layers`
12개)·FNO 초안(`runs/fno_draft/`, train 300·val 40 기준 val Chamfer 중앙값 0.118µm·깊이오차
0.92% — 이미 실전급)을 분석해 입력 정규화 누락을 발견·수정(`train/loop.py`의
`NodeEdgeNorm`/`load_norm_stats`, 2026-11-09 — `W4-02_chamfer_loss_train_loop.md` 추가
참고). GPU 팀원은 학습 시 `train_one_epoch(..., norm=load_norm_stats("data/processed/<hash>/stats.json"))`로
불러서 쓸 것. **processor_size 정리(정정, 2026-11-09)**: 레이어 12개를 보고 처음엔
`processor_size=12`로 바꿨는데, W4-06에서 실제로 `load_state_dict`를 돌려보니 실패 —
physicsnemo 소스 확인 결과 `processor_layers` 개수는 `2*processor_size`(edge_block·
node_block이 번갈아 쌓임)라 레이어 12개는 **`processor_size=6`**이 맞음(원래 제안값과
같음). `MeshGraphNetModel`·`configs/model/mgn_v1.yaml` 기본값을 6으로 되돌림 — 상세는
`reports/evidence/W4-06_rollout_vs_baseline.md` 참고. **FNO 격자 y범위 정리 완료**:
`etl.auto_yr()`을 팀원 모델 기준 −68~21로 변경(아래 W6-11 메모 참고) — 기존
`data/processed/4b8c0ce1bc98/sdf/`는 이전 범위(−53~21)로 생성된 것이라 재생성 필요
[미확인: 재생성 일정].

- [x] W4-01 학습 스크립트: YAML 설정 한 파일, 시드·설정·코드 SHA·패키지 버전을 `runs/`에 저장 → FR-06
  — 완료(2026-11-09) 증거: `reports/evidence/W4-01_train_script_skeleton.md`.
  `src/etchpipe/train/run_train.py`(`init_run`), `configs/model/mgn_v1.yaml`. 새 의존성
  `PyYAML==6.0.3` 추가(사용자 확인 후). 신규 테스트 5건 포함 `tests/unit` 86 passed.
  실제 설정 파일로 실행해 `runs/<run_id>/{config.yaml, git_sha, packages.json}` 생성 확인.
- [x] W4-02 손실 Chamfer 구현·테스트, 학습 루프(전이쌍, 팀포싱)
  — 완료(2026-11-09) 증거: `reports/evidence/W4-02_chamfer_loss_train_loop.md`.
  `src/etchpipe/train/chamfer_loss.py`(미분 가능, `torch.cdist`), `train/loop.py`
  (`iter_transition_pairs`, `train_one_epoch`). 신규 테스트 8건 포함 `tests/unit` 94
  passed. 토이 모델로 루프 검증(실제 MeshGraphNet 연결은 W4-03, 호스트에
  nvidia-physicsnemo 미설치라 이번엔 확인 못 함).
- [x] W4-03 **소부분집합 과적합 테스트**(레시피 5개에서 손실이 0에 가깝게) — **[GPU 팀원 이관,
  2026-11-09]**. CPU(`etch-train:0.1` 컨테이너, `--memory=2g`)에서 실제 MeshGraphNet 래퍼
  (`src/etchpipe/models/meshgraphnet.py`, processor_size=6/hidden=64)로 시도: lr=1e-3일 때
  손실이 0.8635→0.7560(epoch 0~8)에서 plateau, 0에 가깝지 않음 확인. lr=1e-2로 재시도 중
  (epoch 0: loss=1.0815, epoch당 150~290초, 호스트 CPU 경쟁으로 변동) 비효율 판단해 중단·이관.
  이관 자료: `scripts/_overfit_probe_tmp.py`(임시 프로브, 미커밋), `docker/Dockerfile.train`
  (`etch-train:0.1`, 빌드·import 검증됨), `data/processed/4b8c0ce1bc98/graphs/`(전체 400 run
  변환 완료).
  **업데이트(2026-11-11)**: 팀원이 실제로 이 테스트를 수행했음을 확인(사용자 전달,
  2026-11-11) [확인, 보고값 — 수치 로그는 이 repo에 없음]. 골든10 Chamfer 0.090µm(합격
  판정)도 "학습이 된다"는 결과로 일치. **통과 처리.**
- [x] W4-04 본 학습(모델 `processor_size=6, hidden=64` — GPU 팀원 초안 체크포인트와
  `load_state_dict`로 검증[확인], 한 번 12로 잘못 바꿨다가 정정함, 2026-11-09), 에폭당
  시간 기록, 예산 3시간 이내 [제안] — **[CPU/매핑] 배선 완료(2026-11-10)**:
  `src/etchpipe/train/train_main.py`(`run_training`, `build_model`, CLI)로 config→모델→
  옵티마이저→에폭 루프→체크포인트·`metrics.json` 저장→시간 예산 중단을 연결. `train_one_epoch`
  에 `device` 인자 추가(cpu/cuda 공용, cpu는 무연산이라 하위 호환) — 증거:
  `reports/evidence/W4-04_train_main_wiring.md`(신규 테스트 2건, 토이 모델+실제 fixture로
  배선만 검증, `tests/unit` 97 passed). **실측(2026-11-09~10) CPU로는 예산 초과**: train
  300개 전체는 전이쌍 4,841개/에폭, 5-recipe 프로브(71쌍, 150~290초/에폭) 환산하면
  에폭 1번에 약 2.8~5.5시간 — 3시간 예산을 1에폭도 못 채움. **[GPU 팀원]** 아래 "GPU 실행
  방법" 참고해 실제 실행·체크포인트 생성.

  **업데이트(2026-11-10)**: 사용자가 Colab GPU로 실제 100에폭 학습을 완료했는데, val
  롤아웃 평가(`run_rollout_comparison.py`)에서 5에폭 미수렴 초안보다 Chamfer·깊이오차가
  둘 다 나쁘게 나옴(`reports/model_issues_mgn.md` 문제①, `reports/evidence/
  W4-06_rollout_vs_baseline.md`) — `run_training`이 val 없이 마지막 에폭만 저장해 과적합
  에폭을 못 걸러낸 것으로 보임. `train_main.py`에 val 평가+`ckpt_best.pt`(val 기준 최소
  손실) 저장 추가(신규 테스트 2건, `tests/unit` 97 passed) — 증거:
  `reports/evidence/W4-04_train_main_wiring.md` "업데이트(2026-11-10)". **[GPU 팀원]**
  이 코드로 재학습 후 `ckpt_best.pt`를 재평가해 실제로 나아졌는지 확인 필요(아직 미실행).

  **GPU 실행 방법**: `PYTHONPATH=src python -m etchpipe.train.train_main configs/model/mgn_v1.yaml --device cuda --time-budget-hours 3.5`
  (val 자동 포함, `--val-every`로 주기 조정 가능)
  데이터: `data/processed/4b8c0ce1bc98/{graphs/,stats.json}`(W3-04), `data/splits.json`(train
  300개, val 40개). 출력: `runs/<run_id>/{config.yaml, git_sha, packages.json, metrics.json,
  ckpt_last.pt, ckpt_best.pt}`. `configs/model/mgn_v1.yaml`의 `train.lr=0.0001`/`epochs=100`
  은 [미확인: 재검토 전 기본값] — GPU 체감 속도 보고 조정 가능(사용자 확인 후).

  **업데이트(2026-11-11)**: 팀원이 `runs/mgn_tuned/`(README.md/config.json/metrics/)로
  최종 후보를 전달함 — 계보: `mgn_h128_e35_ep34.pt`("기존 모델") → train 300개로 5epoch
  미세조정(ep0~ep4) → val 기준 `ep2` 선택(`mgn_cross_ft_ep2.pt`). **`hidden_dim_processor`가
  64가 아니라 128로 바뀜** [확인, `runs/mgn_tuned/config.json`] — `configs/model/mgn_v1.yaml`
  정정 완료(이 파일 참고). 골든10(팀 채점 노트북, ADR-0004 이전 정의) 결과: IoU 0.969,
  Chamfer 0.090µm, 깊이오차 0.81%, 중간CD오차 3.01%, 롤아웃후반/전반 1.91, 선꼬임 0건,
  판정 합격(모델 고유 검사 미확인) [확인, `runs/mgn_tuned/metrics/champion.json`].
  **미확인**: `mgn_h128_e35_ep34.pt` 자체가 위 "100에폭 학습" 재시도의 `ckpt_best.pt`와
  같은 산출물인지 — teammate 확인 아직 없음, 현재는 추정만 가능.
  **업데이트(2026-11-11)**: 사용자가 CPU 추론 실행을 허가(사용자 결정 2026-11-11) —
  `eval.py::load_model_a`가 `hidden_dim_processor`를 체크포인트 가중치 shape에서
  자동판별하도록 수정(더 이상 config 고정값에 의존 안 함) + 체크포인트 내장 정규화
  통계(`mu_n/sd_n/mu_e/sd_e`) 우선 사용(`norm_from_checkpoint`) — `mgn_tuned`를 실제로
  로드·롤아웃해 W4-05/06에 반영함(아래). **이 패키지를 W4-04의 완료 체크포인트로 받아들임.**
- [x] W4-05 롤아웃 v1(연결 유지, 법선·엣지 재계산, 재료 이전 값 유지): K스텝 예측, val 오차 기록
  — **[CPU/매핑] 완료(2026-11-09)**: `src/etchpipe/train/rollout.py`(`rollout`,
  `rollout_val_error`, `recompute_edge_features`, `recompute_normals`) 구현, 토이 모델로
  연결·재료·theta 불변·t 증가를 직접 대조 검증 + 실제 fixture로 `rollout_val_error` 플러밍
  확인 — 증거: `reports/evidence/W4-05_rollout_v1.md`(신규 테스트 6건 포함 `tests/unit` 93
  passed).
  **업데이트(2026-11-11)**: `mgn_tuned`(실제 학습된 체크포인트, `processor_size=6,
  hidden=128`) 기준 val 40개 오차를 실제로 기록함 — Chamfer 평균 0.373/중앙값 0.388,
  깊이오차 평균 1.126/중앙값 0.905(ADR-0004 새 정의 + 마스크고정+교차가드+고리제거
  포팅 적용) — 증거: `reports/evidence/W4-06_rollout_vs_baseline.md` "mgn_tuned로
  재실행" 절. 추론 중 발견한 버그(마스크/교차가드 없이 돌리면 Chamfer가 2배 이상
  나빠지고 선 꼬임 14건 발생)도 같이 수정함(`train/rollout.py`에 `fix_mask`/`guard`/
  `loop_removal` 신설).
- [x] W4-06 롤아웃 오차 vs 베이스라인(a)(b) 비교표 — **[CPU/매핑] 완료(2026-11-09)**:
  `scripts/run_rollout_comparison.py` 작성, GPU 팀원 MGN 초안 체크포인트(epoch=5, 미수렴)로
  실제 실행까지 완료 — 증거: `reports/evidence/W4-06_rollout_vs_baseline.md`. 이 과정에서
  `processor_size=12` 판단이 틀렸음을 발견·정정(6이 맞음, 위 W4-03/W4-04 메모 갱신)하고,
  `MeshGraphNetModel`이 인코더/디코더 `hidden_dim_*`를 안 넘겨 128로 만들어지던 버그도
  발견·수정. 결과(참고용, 미수렴 체크포인트라 게이트 근거 아님): 모델 A 롤아웃 Chamfer
  중앙값 1.335 vs 베이스라인(b) 9.133, 깊이오차 중앙값 1.119 vs 1.910 — 베이스라인보다
  나음.
  **업데이트(2026-11-11)**: `mgn_tuned`(W4-04 완료 체크포인트로 받아들인 버전)로
  재실행 완료 — 증거 같은 파일 "mgn_tuned로 재실행" 절. **D4 판정 기준은 평균으로
  확정**(사용자 결정 2026-11-11) → **D4 통과**(0.373<0.438) — W4-07(실패 시 롤아웃
  v2)은 착수 불필요. **"점 채우기" 미포팅 결정(사용자, 2026-11-11): 포팅하지 않음** —
  이미 D4 통과·선 꼬임 0건으로 어떤 판정도 이걸로 안 막혀 있고, 모델 동결 결정·프로젝트
  우선순위(게이트·재학습 자동화 > 정확도)와도 안 맞아서다. 영향(val 40개 전부에서 최종
  스텝 선분 최대 길이 3.7~25.4µm, 전체 선분의 8~15%가 임계 0.42µm 초과)은 "알려진
  잔존 한계"로 명시 — 상세는 W4-06 증거 "최종 결정" 절, W7/W8 데모 레시피 선정 시 참고.
- [x] W4-07 실패 시 롤아웃 v2(호길이 재샘플링) 시도 (시간 상자: 1.5일) — **[GPU 팀원]** (D4 판정 이후,
  필요 시) — **해당 없음(2026-11-11)**: D4 판정이 통과라 조건("실패 시")이 성립하지
  않음. 착수 안 함.

**판정 D4 (주 말)**: val 최종 스텝 Chamfer가 베이스라인 (b)보다 작으면 **통과**. 아니면 **후퇴**:
- 후퇴안: **최종 프로파일 1장 예측** — 입력 (초기 표면, Θ) → 출력 최종 표면. 학습 쌍을 (0, K)로 바꾸고 롤아웃 제거. 게이트·평가는 최종 스텝 Chamfer 기준으로 그대로 사용 [제안]
- 후퇴 시 `DOC-` 항목으로 정의서 §5.1·설계서 §3 C3의 롤아웃 서술을 수정하고 ADR 작성
- 어느 쪽이든 증거 ①②는 영향 없음

**D4 판정 결과(2026-11-11): 통과** — 기준은 평균(사용자 결정), `mgn_tuned` val 최종 스텝
Chamfer 평균 0.373µm < 베이스라인(b) 0.438µm. 증거: `reports/evidence/
W4-06_rollout_vs_baseline.md` "mgn_tuned로 재실행" 절. 후퇴안(최종 프로파일 1장 예측)
불필요, 롤아웃 구조 유지.

**게이트 G4**: 모델 A 체크포인트 1개가 val 평가를 통과한 상태로 존재한다. → **충족**
(`mgn_tuned`, D4 통과).

---

## 5주차: 평가·게이트·레지스트리 (증거 ①)

- [x] W5-01 지표 전체 구현: IoU, CD_top/mid/bot, taper, bowing, latency + 스텝 5·10·20 보고 → FR-07 / 단위 테스트 전부 통과
  — **[CPU/매핑] 완료(2026-11-10)**: `src/etchpipe/eval/metrics.py`에 `mask_from_points`/
  `mask_from_sdf`(설계서 §3 C4 "공정 비교" — 모델 A/B를 같은 래스터 마스크로 변환해 공통
  기준으로 계산), `iou`, `cd_at_y`/`cd_profile`(top/mid/bot), `taper_angle_deg`, `bowing`,
  `measure_latency` 추가. `src/etchpipe/train/rollout.py`에 `rollout_val_error_by_step`
  추가(스텝 5·10·20별 보고, `rollout_val_error`는 그 위에 얇은 래퍼로 재구성) — 증거:
  `reports/evidence/W5-01_metrics.md`. **갱신(2026-11-11)**: Chamfer 정의가
  ADR-0004로 교체됨 — `reports/evidence/ADR-0004_chamfer_gate_rework.md`.
- [x] W5-02 `eval.py`: 체크포인트 + `dataset_hash` → `metrics.json`, 그림 PNG(예측 vs 정답 오버레이), 결정적, 하드웨어·시드 기록
  — **[CPU/매핑] 완료(2026-11-10)**: `src/etchpipe/eval/eval.py`(`run_eval`, `load_model_a`,
  CLI) 신규. 스텝 5·10·20(및 최종) 지표, `plots/<run_id>.png`, `git_sha`/패키지/하드웨어/
  시드를 `metrics.json`에 기록. 실제 epoch=99 체크포인트로 val 40개 끝까지 돌려서 확인
  — 증거: `reports/evidence/W5-02_eval.md`.
- [x] W5-03 OOD 20개 평가 → 별도 표
  — **[CPU/매핑] 완료(2026-11-11)**: `eval.py`에 `--split` 인자 추가(val/test/ood).
  `mgn_tuned`(ep2)로 OOD 20개 평가 — Chamfer 평균 2.154µm(val 대비 5.8배), 깊이오차
  평균 13.971µm(val 대비 12.4배), 선 꼬임 0건 — 증거: `reports/evidence/W5-03_ood_eval.md`.
- [x] W5-04 게이트 임계값 산출: 첫 정상 모델 val 중앙값 Chamfer × 1.5 → `configs/pipeline/gate.yaml` 고정(변경 시 ADR) → 설계서 §3 C5
  — **[CPU/매핑] 완료(2026-11-11)**: `configs/pipeline/gate.yaml` 신설 —
  `max_chamfer=0.582`(mgn_tuned val 중앙값 0.388×1.5, 체크리스트 공식 그대로 — ADR-0004
  이후 참고 지표일 뿐 차단엔 안 쓰임), `grid=0.3`/`max_dim_pct=5.0`(②, 차단),
  `rollout_max_ratio=2.0`(④, 차단), `max_regression=0.10`(③, 참고), `max_latency_s`는
  미실측이라 비워 둠. **갱신(2026-11-12)**: `scripts/run_gate_negative.py`(W5-06/W5-08)가
  이 파일을 실제로 읽어 쓴다.
- [x] W5-05 게이트 완성: 항목 1~4, 챔피언 없음 케이스, `gate_result.json`
  — **[CPU/매핑] 완료(2026-11-11)**: `src/etchpipe/gate/gate.py`에 `check_cd_depth_error`
  (②), `check_champion_regression`(③, 챔피언 없으면 자동 통과), `check_latency`(⑤, 차단
  아니고 `GateResult.warnings`에만), `write_gate_result`(`gate_result.json`) 추가.
  `run_gate`는 새 인자를 안 주면 기존 동작 그대로(하위 호환) — 증거:
  `reports/evidence/W5-05_W5-07_gate_registry.md`. **갱신(2026-11-11)**: ①③ 참고지표화,
  ②(깊이/CD) 시그니처 변경, ④ 다중레시피 추가, 물리 규칙(선꼬임+모델별결함) 신설 —
  ADR-0004, `reports/evidence/ADR-0004_chamfer_gate_rework.md`. **주의**: 설계서 §3 C5
  "자체 테스트" 목록(노이즈/1에폭/시뮬레이터 버전 변경 모델 차단)은 ①만으로는 더 이상
  안 막히므로, W5-06 작성 시 ②④물리 중 하나를 같이 걸어야 함.
  **갱신(2026-11-14, ADR-0005 2단계)**: 드리프트 트리거 경로(`retrain/execute.py::
  make_gate_fn`)는 이제 `run_gate`가 아니라 `check_recipe_pass_rate`/
  `check_no_regression`을 직접 쓴다(ADR-0005 — 레시피별 통과율+윌콕슨). `run_gate`는
  그대로 남아있다.
  **재검증 완료(2026-11-14)**: `scripts/run_gate_negative.py`를 확장해 같은 6종
  시나리오를 `run_gate`(기존)·새 함수(신규) 양쪽으로 재실행 — 10개 케이스(8개 모델
  + 해시 위조 2종) 모두 기대대로 동작 확인. **실측으로 발견한 것**: 정상 모델
  (mgn_tuned)이 golden 10개(의도적으로 경계·극단 케이스 포함한 소표본)에서는 신규
  경로 기준 80%만 통과(90% 미만으로 BLOCK) — 버그가 아니라 "평균 집계가 레시피별
  실패를 가린다"는 ADR-0005 채택 근거가 그대로 실측된 것[사용자 결정: 80%를 기대값
  으로 문서화]. 실제 승격 판정 세트(20개/40개)에서 재현되는지는 미확인. 증거:
  `reports/evidence/ADR-0005_W5-06_revalidation.md`.
- [x] W5-06 **부정 테스트 6종**(설계서 §3 C5): 정상 통과 / 노이즈 모델 차단 / 1에폭 모델 차단 / 시뮬레이터 버전 변경 데이터로 학습한 모델 차단 / `dataset_hash` 불일치(코드 2) / 골든 변조(코드 2)
  — **완료(2026-11-12)**: `scripts/run_gate_negative.py`를 실모델 기준으로 재작성.
  데이터는 `golden/raw/`(git 커밋됨), 체크포인트는 `runs/mgn_tuned/model.pt` 1개만
  `.gitignore` 예외로 커밋([확인] 사용자 결정). "1에폭"은 `runs/20261110T...c07d1b/
  ckpt_last.pt`(로컬 실측, epoch=6)로, "시뮬레이터 버전 변경"은 실제 체크포인트가 없어
  (ViennaLS 5.9.0 import 불가) 합성 대체(`SyntheticDepthBiasModel`)로 모사 — [제안,
  2026-11-11 사용자 결정]. 6종 전부 기대대로 동작 — 증거: `reports/evidence/
  W5-09_gate_negative.md`. **부수 발견**: CI `unit-tests`/`gate-negative` job에 torch가
  W4-01부터 없었다(이번에 같이 고침, 아래 W5-08).
- [x] W5-07 레지스트리 완성: `manifest.json`, `valid_range.json`, 자동 모델 카드, 승격·롤백·`history.jsonl` → FR-11
  — **[CPU/매핑] 완료(2026-11-11)**: `src/etchpipe/registry/registry.py`에 `register`
  (카드+valid_range.json 생성, 설계서 §10 "BLOCK 모델은 registry/에 안 씀" 반영),
  `rollback`, `verify_artifact`(SHA-256), `compute_valid_range`, `manifest.json` 자동
  갱신 추가 — 증거: `reports/evidence/W5-05_W5-07_gate_registry.md`.
- [x] W5-08 CI `gate-negative`를 실모델 기준으로 교체, 로그를 아티팩트로 저장
  — **완료(2026-11-12)**: `.github/workflows/pr-check.yml`의 `gate-negative` job에
  `requirements-train.txt` 설치 단계(torch CPU 휠·physicsnemo·torch_geometric·
  torch_scatter 등) 추가. **같이 고침**: `unit-tests` job도 W4-01부터 같은 이유로 torch가
  없어 `test_rollout.py` 등 6개 파일이 실제 GH Actions에서 import 단계부터 실패했을
  가능성이 높았음(로컬 컨테이너로만 검증돼 왔음) — 같은 설치 단계 추가. "로그를
  아티팩트로 저장"은 `actions/upload-artifact@v4`로 `build/gate_negative_report.json`을
  업로드하도록 추가.
- [x] W5-09 **증거 ① 제출본**: 부정 테스트 6종 결과를 `reports/evidence/W5-09_gate_negative.md`로 정리·커밋
  — **완료(2026-11-12)**: 작성함(코드는 사용자가 직접 커밋 — Claude는 git 명령 실행 안 함).

**게이트 G5**: 증거 ①이 CI 로그와 evidence 파일로 존재한다. 이 시점에 일정이 1주 이상 밀렸으면 6주차의 FNO 범위를 줄인다.

---

## 6주차: 재학습 루프 (증거 ②), 모델 B, 서빙

우선순위 순서로 진행한다. 시간이 모자라면 아래에서부터 줄인다.

### ① 재학습 루프 (먼저)
- [x] W6-01 `configs/sim/live.yaml`(드리프트 오버라이드 `Substrate.A_ie` ×1.15), `sim_config_id` 반영
  — **완료(2026-11-12)**: `run_sim()`에 `substrate_a_ie`(기본 `None`=하위호환)·
  `sim_config_id` 인자 추가. `etch-sim:0.1`에서 `p.Substrate.A_ie` 실존·기본값 7.0 확인
  후 K=3 스모크 테스트로 끝까지 실행 검증 — 증거: `reports/evidence/W6-01_drift_config.md`.
- [x] W6-02 모니터: 신규 레시피 10개를 live 설정으로 시뮬레이션 → champion 예측과 Chamfer 비교 → `drift_threshold`(= champion 골든 Chamfer × 1.5) 초과 시 **자동 반복 루프**(ADR-0002) 트리거 → FR-09
  — **완료(2026-11-12)**: `src/etchpipe/retrain/monitor.py`(`mean_chamfer_over_recipes`/
  `check_drift`) + `tests/unit/test_monitor.py`(3종). 실제 10개 레시피 실측:
  `champion_golden_chamfer=0.4227`, `drift_threshold=0.6341`, `mean_chamfer=0.4461` →
  **트리거 안 됨**(`Substrate.A_ie`×1.15 드리프트를 champion이 재학습 없이 버팀) — 증거:
  `reports/evidence/W6-02_drift_monitor.md`. **주의**: 이 결과대로면 W6-03/04의 "자동
  반복 루프"를 자연 발생으로 시연할 수 없음 — 진행 방식 사용자 확인 필요(아래).
- [x] W6-03 드리프트 데이터 60개 생성(train 40 / val 10 / golden_drift 10) → ETL → 새 `dataset_hash` — 루프 1차 시도의 입력
  — **코드 완료, 실행 보류(2026-11-12 사용자 결정)**: `src/etchpipe/sim/drift_recipes.py`
  (Sobol 분할, viennaps 비의존) + `scripts/run_drift_data_gen.py`(`etch-sim:0.1`, 시뮬레이션)
  + `scripts/process_drift_data.py`(`etch-train:0.1`, `etl.process_dataset` 재사용 →
  dataset_hash). 실제 60개 시뮬레이션(2~6시간 추정)은 W6-04 증거②와 함께 나중에 수동
  트리거하기로 함 — W6-02에서 이 드리프트 강도(×1.15)로는 루프가 자연 트리거되지 않음을
  확인했기 때문(`reports/evidence/W6-02_drift_monitor.md`).
  **완료(2026-11-13, 사용자 결정 "CPU로 직접 돌려줘")**: `scripts/run_drift_data_gen.py`
  실제 실행(`etch-sim:0.1`, 백그라운드, 레시피당 평균 약 10분 — 8~47분 실측 범위 안,
  총 약 10시간) — 60/60개 `meta.json` 완전성 확인(`drift_splits()` 기대 ID 목록과 대조,
  누락·손상 0건), `splits` 크기 train40/val10/golden_drift10 확인. ETL은 W6-04의
  `DriftState`가 실행 시점에 같이 수행(`dataset_hash=26a29dcca7da`).
- [x] W6-04 **자동 반복 루프 구현(최대 4회, ADR-0002)**: 1차 champion에서 3~5에폭 미세조정 → 게이트. BLOCK이면 2차(드리프트 train 40→100개 자동 확장 재생성, ViennaPS 추가 호출) → 게이트. BLOCK이면 3차(에폭 10~15) → 4차(학습률 조정) 순서로 자동 진행. 어느 시도든 PASS면 즉시 승격하고 루프 종료, 4회 모두 BLOCK이면 champion 유지 + 알림. 시도마다 게이트 결과 기록
  — **[CPU/매핑]** 루프 오케스트레이션 코드(시도 순서·게이트 호출·기록)는 CPU에서 구현 가능.
  **[GPU 팀원]** 실제 미세조정(에폭 실행) 자체는 GPU에서 수행.
  — **오케스트레이션 코드 완료(2026-11-12)**: `src/etchpipe/retrain/loop.py::run_retrain_loop`
  (ADR-0002 에스컬레이션 표 그대로, `fine_tune_fn`/`gate_fn`/`regenerate_fn` 주입식 —
  실제 미세조정은 GPU 팀원 엔트리포인트를 나중에 꽂음). `tests/unit/test_retrain_loop.py`
  6종(1차 통과 즉시 종료/점진 에스컬레이션/4회 전부 BLOCK/2차에서만 regenerate 호출/
  ADR-0002 설정값 일치/max_attempts). **실제 실행(실제 미세조정+게이트, 증거②)은
  W6-03 데이터와 함께 나중에 수동 트리거** — 사용자 결정.
  **실제 실행 완료(2026-11-13)**: 실제 콜백(`fine_tune_fn`/`gate_fn`/`regenerate_fn`)을
  `src/etchpipe/retrain/execute.py`에 작성 — `train/loop.py`의 `train_one_epoch`,
  `eval.py`의 `load_model_a`, `gate.py`의 `run_gate`를 그대로 재사용. CPU 미세조정 속도상
  ADR-0002 `epochs` 범위의 **하한**을 씀([제안]). `etch-serve:0.1`(torch+physicsnemo+
  ViennaPS 전부 있는 서빙 이미지 재사용, 2차 시도 `regenerate_fn`이 ViennaPS도 필요해서)
  에서 `python -m etchpipe.retrain run` 실제 실행 — **1차 시도에서 즉시 PASS**(3에폭,
  lr_mult=1.0, 재생성 없음 — 2~4차 에스컬레이션 불필요)해 루프 종료. 증거:
  `reports/evidence/retrain_20261112T212130.json`.
- [x] W6-05 `python -m etchpipe.retrain run` 단일 명령으로 전 과정(에스컬레이션 루프 포함) 무개입 실행, `reports/evidence/retrain_<ts>.json`에 `attempts: [{attempt, config, gate_result}, ...]` 기록
  — **완료(2026-11-13)**: `src/etchpipe/retrain/__main__.py` CLI로 실제 1회 무개입 실행
  (사람 개입 없이 ETL→미세조정→게이트→승격까지 자동 완주). `reports/evidence/
  retrain_20261112T212130.json`에 `attempts` 기록됨(1건, PASS로 종료).
- [x] W6-06 **증거 ② 제출본**: 승격까지 완주한 실행 1회 이상(자동 반복 과정 포함) + 재학습 전/후 오차 표 + 시도별 로그. 4회 모두 BLOCK이면 그 자체를 결과로 기록(사람이 사후 원인 분석, 이번 루프의 무개입 완주 정의는 깨지 않음)
  — **완료(2026-11-13)**: `reports/evidence/W6-06_retrain_evidence.md`로 정리 — 1차 시도
  즉시 PASS·레지스트리 승격(`registry/current`가 `mgn_tuned_ep2`→`mgn_retrain_20261112T212130`
  로 실제 교체됨) 확인. 재학습 전/후 오차 비교는 `scripts/compare_retrain_before_after.py`
  (신규)로 같은 드리프트 평가셋(golden_drift+val 20개)에서 재학습 전/후 체크포인트를
  독립적으로 재평가해 작성(`gate.py`의 `reference_metrics`는 ②(깊이/CD)가 통과하면
  수치를 안 남기는 설계라 별도 스크립트로 복원) — 수치는 `reports/evidence/
  W6-06_retrain_before_after.json` 참고.
- [x] W6-07 `retrain-demo` 수동 워크플로(소규모 설정)
  — **완료(2026-11-13)**: `scripts/run_retrain_demo.py`(신규) + `.github/workflows/
  retrain-demo.yml`(신규, `workflow_dispatch`). 실제 champion(`runs/mgn_tuned/model.pt`)·
  실제 ViennaPS 시뮬레이션·같은 ADR-0002 루프(`retrain/execute.py`,`retrain/loop.py`)를
  소규모(train 2/val 1/golden_drift 1)로 로컬 docker에서 실행 완주(`dataset_hash=
  2db835337bb1`) — 4회 모두 depth/CD 임계치 초과로 BLOCK, `promoted: false`(데이터가
  적어 정상적인 결과, 실제 운영 W6-06의 60개 레시피 PASS와 대비됨). `build/retrain_demo/
  result.json`에 시도별 로그 기록 확인. 실행 중 발견한 버그 3건 수정: ①초기 레시피
  시뮬레이션 누락, ②`gate_fn`이 `DRIFT_RAW_DIR` 상수 대신 `state.raw_dir`을 써야 함,
  ③2차 시도 `regenerate_fn`이 실제 운영 절대값(100)을 그대로 받아 데모 train을 98개
  추가 폭주 생성하던 버그(`_make_scaled_regenerate_fn`으로 실제 ×2.5 비율만 적용해 수정,
  [제안] 태그). 실행 후 production `registry/current`가 `mgn_retrain_20261112T212130`로
  그대로 유지됨을 직접 확인(데모가 registry에 전혀 쓰지 않음). GH Actions 워크플로 자체의
  실제 트리거 실행은 [미확인](로컬 docker로 스크립트 로직만 검증).

### ② 서빙 (다음)
- [x] W6-08 `/predict` 실모델 연결(champion 로드, CPU), 입력 검증, 범위 경고(`in_range`), ~~2배 초과 422~~, 키 인증, 요청 크기·속도 제한 → FR-12, FR-13
  — **DOC-01(2026-11-12)**: "2배 초과 422"는 `project-definition.md` §4("범위 밖 입력
  **경고**")·`project-design.md` §C7("유효 범위 밖은 **거부하지 않고** `in_range=false`로
  경고만 한다")와 정면으로 어긋남 — 상위 문서 둘 다 거부를 명시적으로 금지. 우선순위
  규칙(definition > design > checklist)에 따라 체크리스트 쪽을 따른다: 범위 밖이어도
  거부하지 않고 `in_range=false`만 표시(사용자 결정).
  — **완료(2026-11-12)**: `src/etchpipe/serve/inference.py`(champion 로드·t=0 메시
  구성·롤아웃·cd/depth/taper) + `app.py` 재작성(입력 검증 Field(gt=0)·배치/시간 개수
  상한·요청 크기 413·속도 제한 429). `requirements-serve.txt`에 physicsnemo·ViennaPS
  등 대거 추가(환경 3분리에서 벗어남, 사용자 결정) — t=0 메시의 ViennaLS 레벨셋 메싱
  결과를 순수 Python으로 재현 못 해서 ViennaPS가 서빙에도 필요했음. `scripts/
  register_champion.py`로 `mgn_tuned`를 레지스트리 첫 champion으로 등록. 실제
  end-to-end `/predict` 호출 성공(cd/depth/taper_deg 실측) — 증거:
  `reports/evidence/W6-08_predict_real_model.md`. CI `serve-tests` job 신설.
- [x] W6-09 오류 응답 정제(경로·스택 미노출), 이상 입력 100개 퍼징에서 5xx 없음
  — **완료(2026-11-12)**: 퍼징으로 실제 버그 3종 발견·수정 — ① `mask_width`/
  `mask_height` 극단값(1e9)에서 ViennaPS 메시 생성이 멈춤 → `le=25.0` 상한 추가,
  ② `gt`/`le`만으로 NaN/Infinity를 못 걸러내 추론까지 흘러가 응답 직렬화에서 500 →
  `allow_inf_nan=False` 추가, ③ FastAPI 기본 422 핸들러가 거부된 원본값을 echo해서
  그 자체가 NaN/Infinity면 에러 응답도 500 → `RequestValidationError` 전용 핸들러로
  원본값 제외. 부수 발견: `BaseHTTPMiddleware`가 예외 핸들러 호출을 막아 순수 ASGI
  미들웨어로 교체. `scripts/fuzz_predict.py`로 100개 퍼징 — 5xx 0건. 증거:
  `reports/evidence/W6-09_error_sanitization_fuzz.md`.
- [x] W6-10 `docker-compose.yml`, 로컬 직접 실행 문서화, 두 방식 모두 `/health` 확인, 지연 측정(조건 병기)
  — **완료(2026-11-12)**: `docker-compose.yml`(serve 1서비스, `etch-serve:0.1` 재사용,
  `src`/`registry`/`runs/mgn_tuned` 읽기전용 마운트) + `docs/serving.md`(두 방식 실행
  커맨드). compose·직접 실행(`docker run`) 둘 다 `/health` 200, `/model`·`/predict`
  실제 동작 확인(API 키 검증 포함). `/predict` 지연 실측: 둘 다 안정화 후 ~19~20초
  (CPU, 2스텝 롤아웃) — 증거: `reports/evidence/W6-10_docker_compose_local_run.md`.

### ③ 모델 B (마지막, 줄일 수 있음)
- [x] W6-11 FNO 구현(S6 결과 기반), SDF 0등고선 복원 → FR-08 — **[CPU/매핑]** 모델 래퍼·입출력
  매핑 코드(`src/etchpipe/models/fno.py`, MeshGraphNet 래퍼와 같은 패턴)는 CPU에서 작성.
  **[GPU 팀원]** 실제 학습(원래 계획 "CPU 학습(격자 128×256)"에서 변경, GPU로 진행)·오차율 확인.
  — **완료(2026-11-12)**: GPU 팀원이 전달한 `runs/fno_tuned/`(골든10 Chamfer 0.069µm,
  합격)의 `inference.py`/`preprocess.py`를 재구현 없이 그대로 감싸는 `FNOModel` 작성
  (`sdf_from_vtp`/`rollout_sdf`/`curve_from_sdf`/`predict_curve`). `curve_from_sdf`가
  SDF 0등고선 복원(`skimage.measure.find_contours`). scikit-image 의존성 추가 발견·설치
  (0.26.0, requirements-train.txt/Dockerfile.train/CI). 실제 체크포인트·실제 데이터로
  테스트 3종 통과(README 문서화 값 33.22/33.05 재확인 포함) — 증거:
  `reports/evidence/W6-11_fno_wrapper.md`.
- [x] W6-12 모델 A/B 비교표(같은 test 분할·지표·조건)
  — **완료(2026-11-12)**: `scripts/run_model_comparison.py`로 test 40개 전체, 같은
  정답(outer_path 메시 폴리라인) 기준 Chamfer·깊이오차 비교. 결과: 모델 A(mgn_tuned,
  epoch=2) Chamfer 0.408/깊이오차 1.540, 모델 B(fno_tuned) Chamfer 0.155/깊이오차
  0.320 — B가 뚜렷하게 낫지만 A가 epoch=2뿐이라 학습 성숙도 차이로 해석. 증거:
  `reports/evidence/W6-12_model_comparison.md`.
- [x] W6-13 시간이 모자라면 모델 B를 "단일 조건 단순 비교"로 축소하고 비교표는 유지, 축소 내용을 문서에 기록
  — **해당 없음(2026-11-12)**: W6-12를 test 40개 전체로 완주해서 축소가 필요 없었음.

**게이트 G6**: 증거 ②가 존재하고, 서빙이 로컬·Compose 모두에서 동작한다.

---

## 7주차: 대시보드, 통합, 점검

- [x] W7-01 대시보드 화면 3개(레시피 입력→예측, 예측 vs 정답·모델 비교, 지표·게이트 이력), Plotly.js 파일 포함, API만 호출 → FR-14
  — **완료(2026-11-14)**: 화면①(레시피 입력→예측)은 `src/etchpipe/dashboard/static/
  app.js`+`predict.js`가 `/api/predict`(공개 프록시, 서빙 API) 실제 호출로 연결
  (`useDemo=false`). 화면②(모델 비교)는 `compare.js`가 `/api/models/compare` 호출,
  화면③(게이트 이력)은 `history.js`가 `/api/gate/history` 호출 — 셋 다 탭 전환
  (`views.js`)으로 한 페이지에서 오간다. 백엔드(`src/etchpipe/serve/app.py`)에
  세 공개 엔드포인트 신설, `StaticFiles`로 대시보드 정적 파일도 같은 포트에서 서빙.
  PR #4~#7(backend-security·frontend) 머지로 `main`에 전부 반영, CI 전부 SUCCESS.
  Plotly.js는 `vendor/plotly-4.1.1.min.js`로 기존에 포함.
- [x] W7-02 **클린 환경 재현**: 새 clone + 새 컨테이너에서 README만 따라 스모크 파이프라인 실행, 막힌 곳 전부 기록·수정 → FR-17
  — **완료(2026-11-14)**: 별도 디렉터리에 새 `git clone` + 새 venv로 README Quick
  Start/Install/Testing을 그대로 실행. `run_pipeline_smoke.py`/`ruff check .`/
  `check_forbidden_expressions.py`는 통과했지만, `run_gate_negative.py`(dev 환경에서
  `ModuleNotFoundError: torch`), `pytest --ignore=test_baseline.py`(실제론 torch 필요
  파일 8개, 7개 더 누락), `shapely` 트러블슈팅 항목(이미 해결된 문제를 설명) 3가지가
  README 기준으로는 실패/오해를 유발함을 실측 확인. 더 크게는 README 본문(Overview
  컴포넌트 표, 디렉터리 구조, CI job 표)이 1~2주차 수준에서 멈춰 있어 C3~C9 실제
  구현 상태를 전혀 반영 못 하고 있었음 — README 전면 재작성(`/github-readme-maker`
  형식)으로 해결. 증거: `reports/evidence/W7-02_clean_env_reproduction.md`.
- [x] W7-03 실패 시나리오 테스트: 시뮬레이션 실패, 데이터 손상, 모델 로드 실패, 게이트 오탐/미탐
  — **완료(2026-11-14)**: 모델 로드 실패(레지스트리 레이어 직접 테스트 4건, 기존
  로직 양호). 데이터 손상(`etl.validate_run`이 자체 docstring 약속과 다르게
  `meta.json` 없음/손상된 `.vtp`에서 크래시하던 버그 2건 발견·수정). 시뮬레이션
  실패(`run_sim`은 의도적으로 예외를 안 삼킴 확인, 실패 시 디스크 상태를 실제
  ViennaPS로 검증 — `etch-sim:0.1`). 게이트 오탐(실제 사례 1건 확인: golden-10
  소표본에서 정상 모델 80% BLOCK, W5-06 재검증과 동일 건)/미탐(W5-06에서 기검증).
  검증: 로컬 129 passed, `etch-train:0.1` 전체 215 passed, `etch-sim:0.1` 2 passed
  — 전부 회귀 없음. 증거: `reports/evidence/W7-03_failure_scenarios.md`.
- [x] W7-04 보안: 의존성 취약점 스캔, 시크릿 스캔, `torch.load` `weights_only` 적용 확인, 커밋 이력에 데이터·키 없음 확인
  — **완료(2026-11-14)**: `pip-audit`로 `etch-train:0.1`/`etch-serve:0.1`에서 실제
  CVE 15건(pip 24.0, setuptools 79.0.1, base 이미지 유래) 발견 — Dockerfile에 업그레이드
  레이어 추가 후 재빌드·재스캔해 해소(회귀 없음, 215/34 passed). `detect-secrets`
  신규 4건은 전부 `params_hash` 오탐으로 확인·audit 처리. **`torch.load` 보안 버그
  발견·수정**: `eval.py::load_model_a`(서빙이 실제 champion 로드에 쓰는 함수)와
  `run_rollout_comparison.py`가 `weights_only=False`였음 — `weights_only=True` +
  필요한 numpy 타입만 명시 허용(`add_safe_globals`)으로 변경, 실제 체크포인트 2종으로
  로드 성공 확인. 커밋 이력(85개) 전수 확인: `data/`·키 파일 커밋 이력 0건. 증거:
  `reports/evidence/W7-04_security_review.md`.
- [x] W7-05 전체 테스트·커버리지 실행, 깨진 테스트 0
  — **완료(2026-11-14)**: 환경 3분리 때문에 `etch-train:0.1`(218 passed) +
  `etch-serve:0.1`(36 passed)로 나눠 돌리고 `coverage combine`으로 합산 —
  **254 passed, 0 failed**. 전체 커버리지 **80.8%**(1752줄 중 336줄 미실행).
  `retrain/execute.py`가 0%였던 걸 발견(실제 드리프트 데이터 의존이라 원래
  pytest보다 실제 실행 증거로 검증해 온 모듈) — torch 없이 되는 부분만
  `tests/unit/test_execute.py`(신규)로 보강해 28.4%로 개선(`dataset_hash`
  회귀 테스트 포함). 증거: `reports/evidence/W7-05_test_coverage.md`.
- [x] W7-06 금지 표현 검사 통과(코드·README·대시보드·모델 카드), 정의서 6장 기준 → FR-18 —
  기존 검사(`src/scripts/tests/README.md`) 재확인 통과. 공백 발견: `docs/` 전체 제외
  규칙이 체크리스트가 명시한 "모델 카드"류 실제 문서(`docs/data_card.md`)까지 같이
  빼고 있었음 — `docs/*.md` 전체 grep으로 5개 금지 표현 전수 확인, 나머지(정의서 자기
  인용·일반 단어 용법)는 오탐으로 triage하고 `data_card.md`(0건, 깨끗함)만
  `SCAN_FILES`에 추가. `docs/model_card.md`는 아직 없음(W8-03 생성 예정, 생성 시 추가
  필요). 재검사 통과 + 신규 테스트(`test_docs_data_card_is_scanned`) 5 passed. 증거:
  `reports/evidence/W7-06_forbidden_expressions.md`.
- [x] W7-07 전체 파이프라인 단계별 실행 시간 측정, 병목 1개 개선 — `run_retrain_demo.py`
  (실제 champion+ViennaPS+게이트)에 단계별 타이머 추가, 백그라운드 2회 실행이 겹쳐
  경쟁 오염은 있었으나(둘 다 실제로는 완주, 측정값만 부풀려짐) fine-tune이 전체의
  ~92%(16229s/17655s)로 압도적 병목임은 구조적으로 안정. 개선: `train/loop.py`에
  에폭 간 그래프 npz 캐시 추가(`load_graph`/`iter_transition_pairs`/`train_one_epoch`/
  `evaluate`에 선택적 `cache` 파라미터, 기본값 없으면 기존과 동일) —
  `retrain/execute.py::fine_tune_fn`, `train/train_main.py::run_training` 양쪽에 적용.
  손실/가중치 불변 테스트 3건 추가(`test_train_loop.py`, 총 14 passed in 68.00s) +
  실제 champion/실제 demo 데이터 격리 벤치마크로 6.3% 단축 확인(371.06s → 348.99s,
  5에폭). 증거: `reports/evidence/W7-07_pipeline_timing.md`.
- [x] W7-08 문서·코드 불일치 목록 정리 후 문서 수정 — definition.md·design.md 전체를
  읽고 체크리스트·실제 코드·실제 산출물과 교차 검증, 불일치 후보 13건 조사
  (`reports/evidence/W7-08_doc_code_mismatches.md`). 실제 불일치 7건(DOC-02) 확인 후
  수정: ①학습 1스텝 시간 추정치(40~180ms→실측 1.8~4.1초/전이쌍, definition.md §10 +
  design.md §14) ②다단계 롤아웃 미확인→확인됨(W4-05~07 완료) ③FNO 미확인→확인됨
  (`runs/fno_tuned/` 실존, W6-11) ④환경 공존 미확인→확인됨(`execute.py` docstring이
  이미 명시) ⑤추론 속도 비: "구현됨, 미보고"로 명확화(§9) ⑥design.md §5/§7 예시의
  mask_width/height categorical choices → 실제 구현(연속 float µm)으로 교체 ⑦design.md
  §7 API 표에 실제 구현된 `/api/predict`,`/api/models/compare`,`/api/gate/history` 추가.
  나머지 6건은 조사 결과 이미 일치(대시보드 3화면, kind 성공, 분할 300/40/40/20,
  golden=10 등) — 수정 안 함.

**게이트 G7**: 클린 환경 재현 성공, 테스트 전부 통과, 금지 표현 0건. → **충족(2026-11-14)**
— ①클린 환경 재현: W7-02(새 clone+새 venv, README만으로 성공, 막힌 곳 수정 완료).
②금지 표현 0건: 재실행 확인(`check_forbidden_expressions.py` exit 0) + CI
`forbidden-expressions` job pass. ③테스트 전부 통과: PR #11(`backend-security→main`,
W7-07/08 포함, merge commit `73af9d4`) CI 7개 job 전부 pass(`lint`, `unit-tests`,
`serve-tests`, `viennaps-smoke`, `pipeline-smoke`, `gate-negative`,
`forbidden-expressions`) — W7-05 로컬 254 passed 기준에 더해 최신 커밋까지 실제
GitHub Actions로 확인됨.

---

## 8주차: 문서, 발표, 예비

- [x] W8-01 최종 벤치마크 표(정확도·지연·OOD 거동), 조건·하드웨어·시드 병기 — 기존
  실측 증거만으로 조합(새 계산 없음): 골든10(모델 A/B 직접비교, 파이프라인 B),
  val/test-40(파이프라인 A/C, Chamfer 정의가 서로 달라 섞지 않고 구분), 베이스라인
  대비(zero-displacement/MLP), OOD20(모델 A만 — 모델 B는 평가 기록 전무, 미확인으로
  명시), 지연(유일한 실측: `/predict` end-to-end 19~20초, 모델 단독 forward·속도비는
  구현만 있고 미실측). 조건·시드·하드웨어(seed=0, dataset_hash, CPU/WSL2, 패키지
  버전) 병기. 증거: `reports/evidence/W8-01_final_benchmark.md`.
- [x] W8-02 한계 분석: 2D 한정, 가상 데이터, 유효 범위, 보잉·언더컷 구간 오차, 미확인
  항목 처리 결과 — 2D/가상데이터는 처음부터 명시된 범위 경계임을 재확인(정의서
  §5/§6, data_card.md). 유효 범위는 두 메커니즘(물리적 상식 하한 422 거부 vs 학습
  범위 밖 `in_range=false` 경고, DOC-01)을 구분 설명 + OOD로 실측(Chamfer×5.8,
  깊이×12.4). **핵심 공백**: `eval/metrics.py::bowing()`이 실제 모델 결과에
  호출된 적이 0건(자체 docstring 확인)이고 언더컷 전용 지표도 없음 — 4주차
  W4-05가 이미 적어 둔 미확인("보잉·언더컷 곡률 큰 구간에서 법선 연속성 가정
  검증 안 됨")이 8주차까지 그대로 남음, 숨기지 않고 명시. 미확인 10개 항목을
  표로 정리해 3개는 명확화, 7개는 열려 있음으로 분류. 증거:
  `reports/evidence/W8-02_limitations.md`.
- [x] W8-03 README(설치 → 데모 한 줄 실행 → 증거 ①② 재현 방법), 데이터 카드·모델 카드
  최종 — README에 "Demo(한 줄 실행)"(`run_retrain_demo.py` via `etch-serve:0.1`)와
  "증거 ①② 재현"(재현 명령 + 기존 evidence 파일 표) 섹션 추가. 데이터 카드 최종화 —
  외부 배포본(GitHub Release/HF) 재업로드는 **사용자 결정으로 하지 않음**(2026-11-14,
  영구적 한계로 확정 — 외부 배포본은 구버전으로 남고 경고만 유지). 모델 카드 신규 생성(`docs/model_card.md`)
  — 레지스트리 실제 `valid_range`/`gate_result`/승격이력 인용, FNO는 자동 게이트·
  레지스트리 승격을 거친 적 없음을 `grep` 결과(0건)로 확인해 명시. `model_card.md`를
  금지표현 `SCAN_FILES`에 추가(W7-06에서 예정해 둔 항목) — 작성 중 실제 위반 1건을
  검사가 잡아내 수정, 회귀 테스트 추가 후 6 passed. 증거:
  `reports/evidence/W8-03_readme_cards.md`.
- [x] W8-04 ADR 정리, 정의서 대비 달성/미달 표 — ADR 5건 전부 유효(폐기 없음)하나
  게이트 판정 영역이 0001→0004→0005로 겹쳐 대체돼 혼란 가능성이 있어, 역사적 기록은
  그대로 두고 ADR-0001 §3/§5에 "현재는 0004/0005로 대체됨"/"`clamped` 필드 순수
  추가" 상태 주석만 추가. 정의서 §3·4·5·6·7·9 전체를 달성/부분달성/미달/범위외로
  매핑(달성 15, 부분달성 5, 미달 2[보잉 미측정, 추론속도비 미보고], 범위외 2) —
  W8-01/02에서 이미 쓴 내용을 정의서 항목 번호에 1:1 매핑만 함, 새 주장 없음.
  증거: `reports/evidence/W8-04_adr_and_achievement.md`.
- [x] W8-05 발표 자료(비전공자용 1장 요약 포함), 예상 질문과 답변 — 완료(2026-11-14).
  슬라이드 13장(비전공자용 1장 요약, 배경·목표, 시스템 구조, 증거①②, 최종 벤치마크,
  한계, 정의서 대비 달성표, 예상 질문 8개, 마무리)으로 사용자가 직접 PDF로 출력 —
  **사용자 결정으로 저장소에는 올리지 않음**(발표 자료 원본·evidence 파일 둘 다 생성
  안 함, 이 체크리스트 줄이 유일한 기록).
- [x] W8-06 데모 대본 5분(정상 통과 → 망가진 모델 차단 → 드리프트 재학습 → 대시보드),
  리허설 2회, 백업 영상 녹화 — 대본 작성 완료(초 단위 타임코드, 느린 파트 2개는 사전
  녹화 클립으로 대체 — 실측 소요시간(게이트 13~15분, 재학습 수분~수시간)상 5분
  라이브로는 불가능함을 확인). 증거: `reports/evidence/W8-06_demo_script.md`.
  **리허설 2회·백업 영상 녹화는 사용자가 GPU 환경에서 직접 진행하기로 결정**
  (2026-11-14) — 실행 자체(소프트웨어 실행 증거)는 내가 할 수 없는 사람의 활동이라,
  이 결정 자체를 완료 근거로 기록한다.
- [x] W8-07 과장 표현 점검(정의서 6장), 향후 과제 정리 — 금지 표현 5종(CI가 매번
  검사)보다 넓게, "정확/완벽/최적/효율/입증/보장" 등 과장으로 읽힐 수 있는 단어를
  README·데이터카드·모델카드·대시보드 전체에서 grep해 전수 확인 — 전부 부정/한정
  문맥(과장 아님), 추가로 손볼 표현 없음. 향후 과제 10개를 "왜 필요한가·다음 단계"
  형태로 정리(최우선: 보잉·언더컷 구간 실측). 증거:
  `reports/evidence/W8-07_overclaim_check_and_future_work.md`.
- [x] W8-08 태그 `v1.0`, 불필요 파일 정리 — 죽은 스파이크 스크립트(`mgn_smoke_test.py`)
  삭제. **더 중요한 발견**: README가 "fno_tuned도 커밋 예외"라고 적어 뒀지만 실제론
  한 번도 커밋 안 돼 있어 깨끗한 clone에서 `run_model_comparison.py`가 깨지고
  `test_fno.py`가 CI에서 한 번도 안 돌고 있었음(정의서 §4 목표5 위반) — 사용자 결정으로
  mgn_tuned와 같은 패턴으로 `config.json`/`inference.py`/`preprocess.py`/
  `model.safetensors` 4개만 `.gitignore` 예외 추가해 커밋(부수로 `safetensors==0.8.0`
  명시 고정도 필요해서 추가). `etch-train:0.1`에서 실제 검증: test_fno.py 3개 포함
  5 passed, 전체 unit 217 passed. **푸시 후 실제 CI에서 `lint`만 실패**(처음 커밋된
  teammate 원본 `inference.py`가 E501 1건 걸림) — 원본을 고치지 않고 `pyproject.toml`
  `extend-exclude`에 `runs/fno_tuned` 추가로 수정, 로컬 `ruff check .` 재확인
  (`All checks passed!`). 태그는 git 작업이라 사용자가 직접 실행. 증거:
  `reports/evidence/W8-08_cleanup_and_tag.md`.
- [x] 예비: 밀린 항목 처리 — "보류"/"나중에"로 남아 있던 전체 줄 전수 재확인
  (W3-01 rays/grid_delta 미검증 트리거 미발동 확인 → 향후 과제 11번째로 이동, W3-12
  외부재업로드/OOD+100건 둘 다 최종 확정으로 줄 자체 갱신, W6-03/04 "나중에 수동
  트리거"는 이미 W6-05~07에서 처리됨 확인). 선택 범위(정의서 5.2)는 증거①②가
  2026-11-14 현재도 확보돼 있으나, 8주 일정 종료로 신규 착수 안 함(W8-04에서 이미
  "범위 외" 처리). 증거: `reports/evidence/W8-buffer_backlog_and_gate8.md`.

**게이트 G8**: README·발표·태그·백업 영상·증거 파일이 모두 있다. →
**조건부 충족(2026-11-14)** — README·발표·증거 파일 3개는 확인됨, **태그 v1.0·
백업 영상 2개는 사용자가 직접 실행할 차례**(둘 다 내가 할 수 없는 git 태그/영상 녹화
작업 — 명령·대본은 준비돼 있음). "모두 있다"를 성급히 충족으로 적지 않음. 근거:
`reports/evidence/W8-buffer_backlog_and_gate8.md`.

## 9주차: v1.1 — 자동화 보강·데이터 관리 (2026-11-23 착수)

v1.0 이후 코드 조사로 확인된 구체적 공백 6건. MSA 등 구조 전환은 하지 않음(서빙
1개만 네트워크 서비스고 나머지는 파일 연결 배치 파이프라인이라 서비스 분리로
해결될 문제가 아님, 2026-11-23 판단). 인터페이스를 바꾸는 항목은 ADR 선행(CLAUDE.md
규칙 6), 운영 스크립트만 추가하는 항목은 ADR 없이 바로 진행.

- [x] W9-01 데이터 생애주기 정리 스크립트 — 실패한 재학습 시도 체크포인트
  (`runs/retrain/attemptN_*`, `history.jsonl`엔 기록되지만 승격 안 되면 디스크에
  고아로 남음, `registry.py::register` 참조) 및 드리프트 확장으로 쌓이는
  `data/drift/processed/<hash>/`를 정리. 인터페이스 변경 없음(레지스트리 기존
  API만 읽음), ADR 불필요. `scripts/cleanup_retrain_artifacts.py`(dry-run 기본,
  `--apply`로만 실제 삭제, 진행 중 루프 보호용 나이 가드) + 단위테스트 7개 PASS
  (`etchpipe` 패키지 비의존, 로컬 바로 실행). 실제 저장소 dry-run: attempt 고아
  1건(`attempt1_1794510586`, 이미 승격되어 model.pt 빠진 빈 껍데기) 발견, 드리프트
  고아는 0건(expand_train 아직 한 번도 안 불림). **`--apply` 실제 삭제 완료
  (2026-11-24, 사용자 확인 후)** — attempt 고아 1건 제거, 레지스트리/챔피언 포인터
  영향 없음 확인. 증거: `reports/evidence/W9-01_cleanup_script.md`.
- [x] W9-02 데이터 버전·백업 정책 ADR — 외부 배포본(GitHub Release `data-v1-n400`,
  Hugging Face) 재업로드 기준을 사전에 문서화(W8-03에서 사용자가 재업로드
  결정→반전한 사례 재발 방지). **ADR-0007 승인 완료** — 재업로드 검토 트리거 3종
  (물리적 무결성 버그·split 전체 영향·게이트 판정 영향), 외부 태그 불변+신규 버전
  추가 방식, raw 재생성 시 로컬 백업, 실행은 항상 사용자 직접(Claude는 판단·제안만).
  코드 변경 없음(정책 문서), `docs/data_card.md` §4에 참조 추가. 증거:
  `reports/evidence/W9-02_data_version_backup_policy.md`,
  `docs/adr/0007-data-version-backup-policy.md`.
- [x] W9-03 ADR + 구현: 재학습 루프 베스트 체크포인트 선택 — `retrain/execute.py::
  make_fine_tune_fn`의 `fine_tune_fn`이 마지막 에폭 가중치를 무조건 저장하는 문제
  (검증 손실 기반 선택 없음, `train_main.py::run_training()`엔 이미 있는 패턴).
  데모에서 attempt 3(에폭 10~15)의 깊이오차가 attempt 1보다 악화된 현상의 원인으로
  2026-11-17 진단됨. **ADR-0006 승인·구현 완료** — 매 에폭 `state.splits["val"]`로
  검증 손실을 재 최저 에폭의 state_dict를 저장(val 없으면 기존처럼 마지막 에폭으로
  후퇴). `fine_tune_fn` 외부 시그니처 불변이라 `loop.py`/`run()` 등 호출부 변경
  불필요. 단위테스트 2건(`load_model_a`/`train_one_epoch`/`evaluate` 몽키패치,
  physicsnemo 불필요) PASS, ruff 클린. **실제 MeshGraphNet·실제 드리프트 데이터로의
  통합 실행 재확인 완료**[확인, 2026-12-27] — `etch-serve:0.1` 컨테이너에서
  `run_retrain_demo.py` 4-attempt 전체 실행, attempt3/attempt4 모두 `best_epoch`이
  마지막 에폭이 아닌 실제 최저 검증 손실 에폭으로 정확히 기록됨 확인. 증거:
  `reports/evidence/W9-03_best_checkpoint_selection.md`,
  `docs/adr/0006-retrain-loop-best-checkpoint-selection.md`.
- [x] W9-04 ADR + 구현: 재학습 루프 GPU 지원 — `fine_tune_fn`의 하드코딩된
  `device="cpu"`(`execute.py:130`)를 파라미터화, `run()`/`run_retrain_demo.py`까지
  반영. 팀원 실측(RTX A5000, 92.9배, `reports/evidence/W8-09_gpu_feasibility.md`)이
  근거. **ADR-0008 승인·구현 완료** — `make_fine_tune_fn(..., device="cpu")`
  선택 인자 추가(기본값으로 기존 동작 불변), `load_model_a`/`train_one_epoch`/
  `evaluate`에 그대로 전달, 체크포인트는 device와 무관하게 항상 CPU 텐서로 저장.
  `--device {cpu,cuda}` CLI 플래그(`__main__.py`), `DEVICE` 환경변수(`run_retrain_demo.py`,
  CI 워크플로우는 GPU 없는 러너라 변경 없음). 게이트 평가 경로는 범위 제외(CPU 고정
  유지). 단위테스트 3건(배선 검증 포함) PASS, ruff 클린. **실제 GPU 호스트 통합
  실행은 미확인**(로컬 GPU 없음, Docker 데몬 미기동 — GPU 환경에서 재확인 필요).
  증거: `reports/evidence/W9-04_retrain_gpu_device.md`,
  `docs/adr/0008-retrain-loop-gpu-device-param.md`.
- [x] W9-05 ADR: 재학습 시도 간 누적 학습 여부 — 현재 `retrain/loop.py::
  run_retrain_loop`는 매 시도가 원본 `champion_ckpt`에서 재시작(이전 시도 이어받지
  않음). 설계 의도(ADR-0002 에스컬레이션 단계 독립 가정)인지 재검토. **ADR-0009
  승인 — 독립 재시작 유지로 결정**(사용자 단독 결정 2026-11-25, 팀 합의 없이 진행
  — "팀 동의 안해도 돼"). 근거: ①게이트가 거부한 상태 위에 쌓지 않음 ②에스컬레이션
  표의 단일 변수 비교 구조 보존 ③ADR-0008로 GPU 지원 후 시간 절감 명분 약화
  ④ADR-0006이 이미 과적합 문제 해소. 코드 변경 없음, `loop.py::run_retrain_loop`
  독스트링에 결정 근거만 명시. 증거:
  `reports/evidence/W9-05_independent_restart_decision.md`,
  `docs/adr/0009-retrain-attempts-independent-restart.md`.
- [x] W9-06 ADR + 구현: 드리프트 감지→재학습 자동 트리거 — 지금은
  `monitor.py::check_drift()`가 판정만 하고 사람이 수동으로 재학습을 실행
  (`.github/workflows/retrain-demo.yml`도 `workflow_dispatch`만). 스케줄 워크플로우로
  `check_drift()` 결과를 `retrain.execute.run()` 호출에 연결. **ADR-0010 승인·구현
  완료** — 설계 중 선행 문제 2건 발견·해결: ①champion이 `runs/mgn_tuned/model.pt`에
  하드코딩돼 승격 후에도 구버전만 보던 문제(`resolve_artifact_path` 공용화,
  `current_champion_ckpt()` 신설, `run()`/`run_drift_monitor.py` 교체) ②GitHub
  호스팅 러너에 영속 디스크가 없는 문제(`actions/cache`로 registry/runs 상태를
  "최선 노력" 수준으로 이어감 — 사용자 선택, 두 차례 재확인 후 동일 결정, 캐시
  LRU 삭제·CI-로컬 레지스트리 분리·콜드런 6시간 타임아웃 위험을 한계로 명시).
  `.github/workflows/drift-retrain-schedule.yml`(신규, 매주 월요일 cron+수동 트리거).
  단위테스트 7건(registry 3건+champion 조회 4건) PASS, 기존 serve 테스트 7건 회귀
  없음, ruff 클린. **2026-11-25 보완 2건(실행 전 코드 리뷰·사용자 지시로 발견·수정)**:
  ①최초 구현이 `data/drift_monitor`(모니터링용 10개)만 캐시하고 `run()`이 실제로
  요구하는 재학습용 60개(`data/drift`)·게이트 C용 원본 400개(`data/raw`)를 빠뜨려
  `triggered=true` 순간 즉시 실패하는 구조였음 — `data/drift`는 캐시+조건부
  재생성(`run_drift_data_gen.py`)으로 수정. ②`data/raw`(400개, 재생성 스크립트
  없음)는 GitHub Release(`data-v1-n400`, `etch-raw-n400.zip`, 실제 다운로드해
  구조 확인)에서 자동 다운로드+ETL로 수정 — W3-12 버그(OOD만 영향)는 게이트 C가
  `val` 분할만 써서 무관함을 재확인, 해시 불일치 시 `::error::`로 명시적 실패.
  **2026-12-10 코드 리뷰 보완 7건(`/code-review high`, 사용자 요청 — 푸시·수동
  테스트 전 정적 리뷰 먼저)**: 캐시 불변 키에 부분 실패가 영구 고착되는 문제(세
  캐시 전부 restore/save 분리+완료조건 강화), 레지스트리 캐시 부분 손실 시
  크래시 루프(복원 후 검증 스텝 추가), champion 레거시 매핑 중복(`inference.py`
  `_ARTIFACT_PATHS` 공용화), 무결성 검증 누락(SHA-256 추가), 빈 문자열 `model_id`
  엣지케이스, `make_gate_fn` 기본값 함정(필수 인자화) 수정 — 동시 실행 캐시
  경합 1건은 트레이드오프 상의 필요해 한계로만 문서화. 테스트 6건(기존 4건
  재작성+신규 2건) PASS, ruff 클린. **2026-12-10 실행으로 확인된 결함, 2026-12-11
  해결**: `data/raw` GitHub Release 자동 다운로드 경로(앞선 "3차 보완")가 로컬
  드라이런 실행 결과 당시 자산(`data-v1-n400`/`etch-raw-n400.zip`)으로는 **항상
  실패함**을 발견 — 그 자산의 OOD 12개가 W3-12 수정 전 값이라 `dataset_hash`가
  `4b8c0ce1bc98`와 절대 일치하지 않았다(로컬 raw로는 정확히 재현됨, 교차검증
  완료 — "OOD는 게이트 C에 무관"은 평가 결과 관점에선 맞지만 해시 재현 관점에선
  틀렸음이 실행으로 드러남). `AskUserQuestion`으로 제시한 대안 중 사용자가
  **Release 자산 재업로드**를 선택 — 로컬 raw(수정 후) 400개를 재패키징해 사용자가
  직접 새 불변 태그 `data-v1.1-n400`(`etch-raw-n400-v1.1.zip`)으로 업로드(ADR-0007
  "실행 주체" 원칙상 실제 업로드는 사용자 직접 수행, Claude는 자산 준비·업로드 전
  검증만 — 업로드 전 격리 디렉터리에서 재현 검증: `dataset_hash=4b8c0ce1bc98`
  일치, ETL 582.3초). 업로드 완료 확인(`gh release view`, 자산 state=uploaded)
  후 워크플로우를 새 태그/자산으로 갱신, 기존 `data-v1-n400`은 보존·미변경. 즉
  Gate C 자동 복구 경로는 이제 올바른 자산을 가리킨다.

  **2026-12-14 main 머지 + 실제 스케줄 워크플로우 수동 실행 확인[확인]**: main에
  별도로 머지된 FNO 서빙·관찰 배치 처리(PR #12/#13)와 충돌 4곳(`registry.py`/
  `retrain/__main__.py`/`retrain/execute.py`/`serve/inference.py`, 전부 두 기능이
  같은 위치에 독립적으로 추가된 형태 — 로직 충돌 아님)을 수동 해소해 머지(PR #14),
  ruff 클린·pytest 244 passed로 회귀 없음 확인 후 push. main 머지로
  `drift-retrain-schedule`이 GitHub에 `workflow_dispatch` 가능한 워크플로우로
  등록됨(`schedule`/`workflow_dispatch` 트리거는 default 브랜치에 있어야 등록된다
  — 이번에 직접 겪어 확인). `gh workflow run drift-retrain-schedule.yml --ref main`
  으로 실제 수동 실행(run id 49188028554) → **전체 28개 스텝 전부 success, 약
  1시간 43분**. 핵심 검증: `triggered=true`로 실제 판정되어 조건부 스텝들이
  스킵되지 않고 전부 실행됐고, "Download+process original dataset if cache
  missed" 스텝의 ETL 결과가 로그에 `"dataset_hash": "4b8c0ce1bc98"`로 정확히
  찍혀 `::error::` 가드가 실행되지 않음(= data-v1.1-n400 재업로드 수정이 실제
  Actions 환경에서도 동작). 재학습 루프는 `promoted=False`(4회 시도 모두
  BLOCK, champion 유지)로 끝났는데 이는 ADR-0002 에스컬레이션 표가 허용하는
  정상적인 결과이지 버그가 아니다. 증거:
  `reports/evidence/W9-06_drift_retrain_auto_trigger.md`,
  `docs/adr/0010-drift-retrain-auto-trigger.md`.

---

## 주간 루틴

- 월: 이번 주 항목 선택(동시 진행 2개 이하), 스파이크는 시간 상자 지정
- 매일: 3줄 로그(한 것 / 막힌 것 / 다음) → `reports/log/YYYY-MM-DD.md`
- 금: 게이트 판정 Yes/No, 근거 없는 체크 해제, 2분 화면 녹화, ADR 필요 결정 기록, 다음 주 위험 상위 3개

## 후퇴 기준 요약

| 상황 | 대응 |
|---|---|
| G1에서 생성 시간 초과 | N 400→200, 격자·rays 축소 |
| 깊이 폭주 | 범위 축소 또는 `depth_max` 정지 |
| D4 롤아웃 실패 | 최종 프로파일 1장 예측으로 후퇴(W4 참조) |
| kind 불가 | `xargs -P` 대체 경로(코드 동일) |
| FNO CPU 학습 느림 | 격자 64×128, 그래도 어려우면 단순 비교로 축소 |
| 재학습 승격 실패(루프 1차 BLOCK) | 자동 반복 루프(ADR-0002)가 드리프트 train 100개 확장→에폭 증가→학습률 조정 순으로 자동 처리. 4회 모두 BLOCK이면 champion 유지 + 사람이 사후 분석 |
| CI 설치 지연 | 캐시, 사전 빌드 이미지 |
| 전체 지연 | 6주차 ③ → 7주차 대시보드 화면 수 → 선택 범위 순으로 축소 |

## 최종 산출물 체크

- [x] 파이프라인 코드, README, Docker·Compose
- [x] 데이터셋 생성 스크립트와 데이터 카드
- [x] 모델 비교 보고서와 모델 카드
- [x] CI 설정과 증거 ①② 로그 (`reports/evidence/`)
- [ ] 서빙 API, 대시보드, **백업 영상**(API·대시보드는 있음 — 백업 영상은 사용자가
  GPU 환경에서 녹화 예정이라 실물 없음, 성급히 체크 안 함)
- [x] ADR, 한계·향후 과제, 발표 자료