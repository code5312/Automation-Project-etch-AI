"""W6-08: `/predict` 실모델 추론 — champion 로드(레지스트리), t=0 메시 구성(ViennaPS,
순수 기하 — 실제 식각 시뮬레이션은 안 함), 자기회귀 롤아웃, cd/depth/taper 계산.
`app.py`(FastAPI 라우팅)와 분리해 viennaps/physicsnemo 의존을 한 곳에 모은다.

**무거운 의존성(torch/physicsnemo/viennaps/pyvista/shapely/scipy)은 전부 함수 안에서
지연 임포트한다** [확인, 2026-11-13 — `scripts/run_pipeline_smoke.py`(더미 모델 전용,
가벼운 CI job)가 `etchpipe.serve.app`을 import만 해도 실패하는 걸 실제 GitHub Actions
에서 처음 발견: 이 모듈이 모듈 최상단에서 `etl`/`eval`/`train.rollout`/`torch`를 import해
`pipeline-smoke` job(`requirements-dev.txt`만 설치)이 깨졌었다]. `import`만으로는 아무
무거운 패키지도 안 당겨오고, `load_champion`/`predict_recipe`를 실제로 호출할 때만
필요해진다 — `ChampionUnavailable`과 마찬가지로 더미/목(mock) 기반 테스트는 여전히
가볍게 돈다. 함수 본문 안의 지연 import 때문에 타입 힌트도
`from __future__ import annotations`로 전부 문자열 평가로 미룬다(그래야
`torch.Tensor` 같은 어노테이션이 모듈 로드 시점에 `torch` 없이도 안 터짐).

**t=0 메시를 ViennaPS로 만드는 이유** [확인, 2026-11-12]: 실제 t=0 점 밀도·분포는
ViennaLS 레벨셋 메싱 결과라(레시피별 점 개수가 다름, 실측 확인) 순수 Python으로
재현할 수 없다. `MakeTrench`는 기하 구성만 하고 `SF6O2Etching` 프로세스는 적용하지
않아 빠르다(ray tracing 없음).
"""

from __future__ import annotations

import logging
import math
import pathlib
import tempfile
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np

from etchpipe.registry.artifacts import model_family, resolve_artifact, verify_bundle
from etchpipe.registry.registry import Registry, resolve_artifact_path

if TYPE_CHECKING:
    import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REGISTRY_ROOT = REPO_ROOT / "registry"
logger = logging.getLogger(__name__)

GRID_DELTA = 0.3  # configs/sim/base.yaml sim.grid_delta — 학습 데이터 생성과 동일 조건
STEP_MIN = 1.0  # run_sim.py STEP_MIN과 동일
MAX_STEPS = 20  # configs/sim/base.yaml sim.K — 학습 데이터 상한, 그 이상은 외삽이라 자름
XR = (-15.0, 15.0)

# model_id -> 체크포인트 경로. 카드는 artifact_sha256만 기록하므로(설계상 경로 자체는
# 저장 안 함) 여기서 고정 매핑 + 재학습 산출물 규칙으로 찾는다. `_ARTIFACT_PATHS`는
# 최초 수동 등록(`scripts/register_champion.py`)분만 담고, 그 외는 `retrain/execute.py
# ::run()`이 실제로 쓰는 경로 규칙(`runs/retrain/<model_id>/model.pt`)으로 찾는다
# [확인, 2026-11-13 — W6-05/06 실행으로 champion이 `mgn_retrain_20261112T212130`로
# 바뀐 뒤 이 매핑에 없어서 `/predict`가 503을 내던 걸 발견·수정].
_RUNS_ROOT = REPO_ROOT / "runs"
_ARTIFACT_PATHS = {"mgn_tuned_ep2": _RUNS_ROOT / "mgn_tuned" / "model.pt"}
_RETRAIN_RUNS_ROOT = _RUNS_ROOT / "retrain"


def artifact_path_for(model_id: str, runs_root: pathlib.Path | None = None) -> pathlib.Path:
    legacy = _ARTIFACT_PATHS.get(model_id)
    if legacy is not None:
        return legacy if runs_root is None else runs_root / legacy.relative_to(_RUNS_ROOT)
    retrain_root = _RETRAIN_RUNS_ROOT if runs_root is None else runs_root / "retrain"
    return retrain_root / model_id / "model.pt"


def _artifact_path_for(model_id: str) -> pathlib.Path | None:
    # W9-06: 공용 로직으로 교체(`registry.py::resolve_artifact_path`) — `_ARTIFACT_PATHS`/
    # `_RETRAIN_RUNS_ROOT`는 모듈 전역을 그대로 읽어 넘기므로 기존 monkeypatch 테스트와
    # 동작 동일(값이 아니라 이름으로 참조해 호출 시점에 다시 읽음).
    return resolve_artifact_path(model_id, _ARTIFACT_PATHS, _RETRAIN_RUNS_ROOT)


class ChampionUnavailable(RuntimeError):
    """레지스트리에 champion이 없거나(아직 등록 전) 무결성 검증에 실패했을 때."""


_cache: dict[str, dict] = {}
_champion_lock = RLock()


def _validate_card(card: dict) -> None:
    from etchpipe.etl.etl import THETA_KEYS

    keys = THETA_KEYS if model_family(card) == "mgn" else [*THETA_KEYS, "substrate_a_ie"]
    for key in keys:
        bounds = card["valid_range"][key]
        lower, upper = bounds["min"], bounds["max"]
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (lower, upper)
        ):
            raise ValueError(f"Invalid range bounds for {key}")
        if lower > upper:
            raise ValueError(f"Reversed range bounds for {key}")
    gate_result = card["gate_result"]
    if gate_result is not None and not isinstance(gate_result, dict):
        raise ValueError("Invalid gate result")


def load_champion() -> dict:
    """Refresh the loaded model when the registry points at another champion."""
    with _champion_lock:
        return _load_current_champion()


def _load_current_champion() -> dict:
    reg = Registry(REGISTRY_ROOT)
    try:
        model_id = reg.current_champion()
        if not model_id:
            raise ChampionUnavailable("레지스트리에 등록된 champion이 없습니다.")
        cached = _cache.get("champion")
        if cached is not None and cached["model_id"] == model_id:
            return cached
        card = reg.load_card(model_id)
        family = model_family(card)
        artifact_path = (resolve_artifact(model_id, card, _RUNS_ROOT) if family == "fno"
                         else _artifact_path_for(model_id))
        if artifact_path is None or not artifact_path.is_file():
            raise ChampionUnavailable("챔피언 체크포인트를 찾을 수 없습니다.")
        try:
            verify_bundle(reg, model_id, card, artifact_path)
        except ValueError as exc:
            raise ChampionUnavailable(str(exc)) from exc
        _validate_card(card)
        if family == "fno":
            from etchpipe.serve.fno_inference import load_fno

            model, norm = load_fno(artifact_path.parent, card), None
        else:
            from etchpipe.eval.eval import load_model_a

            model, _note, norm = load_model_a(artifact_path)
    except ChampionUnavailable:
        raise
    except Exception as exc:
        logger.exception("Failed to load the registered champion")
        raise ChampionUnavailable("챔피언 모델을 불러올 수 없습니다.") from exc
    _cache["champion"] = {
        "model_id": model_id, "model_family": family, "model": model, "norm": norm, "card": card
    }
    return _cache["champion"]


def write_initial_surface(path: pathlib.Path, mask_width: float, mask_height: float) -> None:
    import viennaps as ps  # 지연 임포트(모듈 docstring 참고)

    ps.Length.setUnit("um")
    ps.Time.setUnit("min")
    domain = ps.Domain(xExtent=30, gridDelta=GRID_DELTA)
    ps.MakeTrench(
        domain, trenchWidth=mask_width, trenchDepth=0.0,
        maskHeight=mask_height, maskTaperAngle=10,
    ).apply()
    domain.saveSurfaceMesh(str(path), addInterfaces=True)


def build_initial_graph(
    mask_width: float, mask_height: float, theta: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`ps.MakeTrench`로 t=0 표면을 만들고 `etl.to_graph`로 그래프화."""
    import torch

    from etchpipe.etl.etl import load_snapshot, to_graph

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "t000.vtp"
        write_initial_surface(path, mask_width, mask_height)
        p, lines, mid, nv = load_snapshot(path)
    node, ei, edge = to_graph(p, lines, mid, nv, theta, t=0.0)
    return (
        torch.from_numpy(node), torch.from_numpy(ei), torch.from_numpy(edge), torch.from_numpy(p),
    )


def is_in_range(theta_dict: dict[str, float], valid_range: dict[str, dict[str, float]]) -> bool:
    return all(valid_range[k]["min"] <= v <= valid_range[k]["max"] for k, v in theta_dict.items())


def predict_recipe(
    theta_dict: dict[str, float], times: list[float], *, champion: dict | None = None
) -> dict:
    """체크리스트 W6-08: 레시피 하나 + 요청 시간들 → 프로파일(시간별 표면선) + cd/depth/
    taper_deg(마지막 요청 시간 기준) + in_range(경고만, 거부 안 함 — DOC-01).

    **시간 해석** [제안, 설계서 §7 예시는 0.25/0.5 같은 분(min) 단위 연속값을 쓰지만,
    모델은 `step_min`(1분) 단위로만 학습됐다]: 각 요청 시간을 가장 가까운 정수
    스텝(`round(t/STEP_MIN)`, 최소 1)으로 반올림하고, `MAX_STEPS`(학습 데이터 상한)를
    넘으면 잘라낸다(`clamped=True`로 표시) — 분 단위 보간은 검증된 적 없어 하지 않는다."""
    if champion is None:
        champion = load_champion()
    if champion.get("model_family") == "fno":
        from etchpipe.serve.fno_inference import predict_fno

        return predict_fno(champion, theta_dict, times)
    from etchpipe.etl.etl import THETA_KEYS, auto_yr, outer_path, remove_self_crossing_loops
    from etchpipe.eval.metrics import cd_profile, depth, mask_from_points, taper_angle_deg
    from etchpipe.train.rollout import lines_from_edge_index, rollout  # 지연 임포트(torch)

    model, norm, card = champion["model"], champion["norm"], champion["card"]
    theta_dict = {key: theta_dict[key] for key in THETA_KEYS}

    theta = np.array([theta_dict[k] for k in THETA_KEYS], dtype=np.float32)
    node0, edge_index, edge0, pos0 = build_initial_graph(
        theta_dict["mask_width"], theta_dict["mask_height"], theta
    )
    lines = lines_from_edge_index(edge_index)

    raw_steps = [max(1, round(t / STEP_MIN)) for t in times]
    clamped = any(s > MAX_STEPS for s in raw_steps)
    step_for_time = [min(s, MAX_STEPS) for s in raw_steps]
    n_steps = max(step_for_time) if step_for_time else 0

    positions = rollout(
        model, node0, edge_index, edge0, pos0, n_steps, STEP_MIN, norm,
        fix_mask=True, guard=True,
    )

    profiles = []
    last_pos = pos0.numpy()
    for s in step_for_time:
        pos_s = positions[s].numpy()
        curve = remove_self_crossing_loops(outer_path(pos_s, lines))
        profiles.append({"t": round(s * STEP_MIN, 6), "points": curve.tolist()})
        last_pos = pos_s

    last_curve = remove_self_crossing_loops(outer_path(last_pos, lines))
    depth_v = depth(last_curve)
    mask = mask_from_points(last_pos, lines, xr=XR)
    cd_prof = cd_profile(mask, XR, auto_yr(), depth_v)
    taper = taper_angle_deg(cd_prof["top"], cd_prof["bot"], depth_v)

    return {
        "model_version": champion["model_id"],
        "profiles": profiles,
        "cd": cd_prof["mid"],
        "depth": depth_v,
        "taper_deg": taper,
        "in_range": is_in_range(theta_dict, card["valid_range"]),
        "clamped": clamped,
    }
