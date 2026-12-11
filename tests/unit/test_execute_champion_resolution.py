"""ADR-0010/W9-06: `retrain/execute.py::current_champion_ckpt` 단위 테스트.

`DriftState`(`tests/unit/test_execute.py`)와 달리 `data/drift/raw`에 의존하지 않는다
— 레지스트리(`registry/`)만 읽으므로 별도 파일로 분리해 항상(로컬 drift 데이터 유무와
무관하게) 돌게 한다. torch는 모듈 import 시점에 당겨오지만(기존 `execute.py`가 이미
그랬음) 실제 모델 로드는 하지 않는다."""

import pathlib

import pytest

from etchpipe.gate.gate import GateResult
from etchpipe.registry.registry import Registry
from etchpipe.retrain import execute


def test_current_champion_ckpt_falls_back_when_no_champion_registered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)  # registry/ 빈 디렉터리

    assert execute.current_champion_ckpt() == execute.CHAMPION_CKPT


def test_current_champion_ckpt_falls_back_when_champion_pointer_is_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """2026-12-10 코드 리뷰 보완: `registry/current`가 존재하지만 내용이 빈
    문자열인 경우(강제 종료로 끊긴 쓰기 등) — `model_id is None` 체크만으로는
    못 잡았다. `not model_id`로 교체해 이 경우도 baseline으로 후퇴하게 한다."""
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)
    reg = Registry(tmp_path / "registry")
    reg.current_path.write_text("")

    assert execute.current_champion_ckpt() == execute.CHAMPION_CKPT


def test_current_champion_ckpt_resolves_legacy_model_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)
    reg = Registry(tmp_path / "registry")
    # register()로 카드까지 만들어야 무결성 검증(verify_artifact)이 통과한다 —
    # 실제 운영 경로(run()이 reg.register()를 씀)와 동일하게 테스트.
    reg.register(
        "mgn_tuned_ep2", execute.CHAMPION_CKPT,
        GateResult(passed=True, exit_code=0, reasons=[]),
        dataset_hash="test", config={}, git_sha="test", metrics={}, valid_range={},
    )

    assert execute.current_champion_ckpt() == execute.CHAMPION_CKPT


def test_current_champion_ckpt_resolves_retrain_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(execute, "RETRAIN_RUNS_ROOT", tmp_path / "runs" / "retrain")
    ckpt_dir = tmp_path / "runs" / "retrain" / "mgn_retrain_20261112T212130"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "model.pt"
    ckpt_path.write_bytes(b"fake")

    reg = Registry(tmp_path / "registry")
    reg.register(
        "mgn_retrain_20261112T212130", ckpt_path,
        GateResult(passed=True, exit_code=0, reasons=[]),
        dataset_hash="test", config={}, git_sha="test", metrics={}, valid_range={},
    )

    assert execute.current_champion_ckpt() == ckpt_path


def test_current_champion_ckpt_raises_when_artifact_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(execute, "RETRAIN_RUNS_ROOT", tmp_path / "runs" / "retrain")
    reg = Registry(tmp_path / "registry")
    reg.promote("model-with-no-artifact-anywhere", GateResult(passed=True, exit_code=0, reasons=[]))

    with pytest.raises(RuntimeError, match="아티팩트를 찾을 수 없음"):
        execute.current_champion_ckpt()


def test_current_champion_ckpt_raises_on_integrity_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """2026-12-10 코드 리뷰 보완: `serve/inference.py::load_champion`은 SHA-256
    무결성 검증을 하는데 이쪽은 안 했다 — 등록 후 체크포인트 파일이 변조되면
    서빙은 거부하지만 재학습은 조용히 그걸 불러와 미세조정했다. 지금은 같은
    검증을 거쳐 둘 다 RuntimeError로 막는다."""
    monkeypatch.setattr(execute, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(execute, "RETRAIN_RUNS_ROOT", tmp_path / "runs" / "retrain")
    ckpt_dir = tmp_path / "runs" / "retrain" / "mgn_retrain_20261112T212130"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "model.pt"
    ckpt_path.write_bytes(b"original")

    reg = Registry(tmp_path / "registry")
    reg.register(
        "mgn_retrain_20261112T212130", ckpt_path,
        GateResult(passed=True, exit_code=0, reasons=[]),
        dataset_hash="test", config={}, git_sha="test", metrics={}, valid_range={},
    )
    ckpt_path.write_bytes(b"tampered-after-registration")

    with pytest.raises(RuntimeError, match="무결성 검증 실패"):
        execute.current_champion_ckpt()
