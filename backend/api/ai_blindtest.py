"""FastAPI routes for AstroLab AI Anonymous A/B Blind-Test, Diff View & Failure-ROI Export."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from backend.engine import ai_onnx as ai_mod
from backend.engine.ai_blindtest import (
    FAILURE_TAG_CATALOG,
    VALID_DIFF_MODES,
    VALID_TASKS,
    VoteConflictError,
    _safe_basename_cross_platform,
    blindtest_manager,
    render_diff_png,
    render_view_png,
)
from backend.engine.ai_onnx import AI_MODEL_PROFILES, run_ai_task
from backend.engine.io_handler import load_image_bytes
from backend.state import workspace

router = APIRouter(prefix="/api/ai/blindtest", tags=["ai-blindtest"])


class BlindTestRoi(BaseModel):
    x: float = Field(..., ge=0)
    y: float = Field(..., ge=0)
    w: float = Field(..., gt=0)
    h: float = Field(..., gt=0)
    label: str = ""

    @field_validator("x", "y", "w", "h")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        if not math.isfinite(float(v)):
            raise ValueError("ROI 坐标必须为有限数值")
        return float(v)


class BlindTestCreateRequest(BaseModel):
    source_doc_id: str = Field(..., min_length=1)
    task: str = "deconv"

    @field_validator("source_doc_id")
    @classmethod
    def _validate_nonempty_source(cls, v: str) -> str:
        s = str(v or "").strip()
        if not s:
            raise ValueError("source_doc_id 不能为空")
        return s
    candidate_a_doc_id: str | None = None
    candidate_a_profile: str | None = None
    candidate_a_label: str | None = None
    candidate_a_cond: list[float] | None = None
    candidate_b_doc_id: str | None = None
    candidate_b_profile: str | None = None
    candidate_b_label: str | None = None
    candidate_b_cond: list[float] | None = None
    prefer_coreml: bool = True
    blind: bool = True
    rig_meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("candidate_a_cond", "candidate_b_cond")
    @classmethod
    def _validate_finite_cond(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        f32_max = float(np.finfo(np.float32).max)
        for item in v:
            fv = float(item)
            if not math.isfinite(fv) or abs(fv) > f32_max:
                raise ValueError("cond_vec 必须为有限 float32 数值")
        return [float(item) for item in v]


    @field_validator("rig_meta")
    @classmethod
    def _validate_rig_meta_strings(cls, v: dict[str, Any]) -> dict[str, str]:
        if not isinstance(v, dict):
            raise ValueError("rig_meta 必须为对象字典")
        clean: dict[str, str] = {}
        for k, item in v.items():
            if not isinstance(k, str):
                raise ValueError("rig_meta 键名必须为字符串")
            if item is None:
                clean[k] = ""
            elif isinstance(item, str):
                clean[k] = item
            else:
                raise ValueError(f"rig_meta.{k} 必须为字符串")
        return clean


class BlindTestVoteRequest(BaseModel):
    winner: str = Field(..., description="One of: left, right, tie, both_bad")
    failure_tags: list[str] = Field(default_factory=list)
    rois: list[BlindTestRoi] = Field(default_factory=list)
    rig_meta: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""

    @field_validator("rig_meta")
    @classmethod
    def _validate_vote_rig_meta_strings(cls, v: dict[str, Any]) -> dict[str, str]:
        if not isinstance(v, dict):
            raise ValueError("rig_meta 必须为对象字典")
        clean: dict[str, str] = {}
        for k, item in v.items():
            if not isinstance(k, str):
                raise ValueError("rig_meta 键名必须为字符串")
            if item is None:
                clean[k] = ""
            elif isinstance(item, str):
                clean[k] = item
            else:
                raise ValueError(f"rig_meta.{k} 必须为字符串")
        return clean


class BlindTestExportCaseRequest(BaseModel):
    user_consent: bool = False
    rois: list[BlindTestRoi] | None = None
    include_full_frames: bool = False
    context_pad_px: int = Field(default=64, ge=0, le=256)


def _profile_availability(cfg: dict[str, Any]) -> dict[str, Any]:
    default_fn = str(cfg.get("default_filename") or "")
    coreml_fn = str(cfg.get("coreml_filename") or "")
    onnx_path = (ai_mod.MODEL_DIR / default_fn) if default_fn else None
    coreml_path = (ai_mod.MODEL_DIR / coreml_fn) if (coreml_fn and ai_mod.ct is not None) else None
    onnx_ok = bool(onnx_path is not None and onnx_path.exists())
    coreml_ok = bool(coreml_path is not None and coreml_path.exists())
    exp_sha = ai_mod._hub_sha_by_filename().get(default_fn, "") if default_fn else ""
    outdated = False
    if onnx_ok and onnx_path is not None and exp_sha:
        if ai_mod._file_sha256(onnx_path) != exp_sha:
            outdated = True
    coreml_verified = bool(coreml_ok and coreml_path is not None and exp_sha and ai_mod._coreml_matches_onnx_sha(coreml_path, exp_sha))
    # Versioned blind-test profiles require either SHA-verified ONNX or provenance-verified CoreML
    usable = bool((onnx_ok and not outdated) or coreml_verified)
    return {
        "installed": usable,
        "onnx_installed": onnx_ok,
        "coreml_installed": coreml_ok,
        "coreml_provenance_verified": coreml_verified,
        "outdated": outdated,
        "filename": default_fn,
    }


def _snapshot_workspace_doc(doc_id: str) -> dict[str, Any]:
    """Capture an atomically consistent (data, header, revision) snapshot under doc.lock."""
    doc = workspace.get_doc(doc_id)
    with doc.lock:
        return {
            "id": str(doc.id),
            "name": str(doc.name),
            "revision": int(getattr(doc, "revision", 0)),
            "data": np.array(doc.data, dtype=np.float32, copy=True),
            "header": dict(doc.header),
        }


def _resolve_candidate(
    source_data: np.ndarray,
    source_header: dict[str, Any],
    *,
    doc_snapshots: dict[str, dict[str, Any]],
    doc_id: str | None,
    profile: str | None,
    label: str | None,
    cond_vec: list[float] | None,
    task: str,
    prefer_coreml: bool,
    fallback_label: str,
) -> tuple[str, np.ndarray, dict[str, Any], dict[str, Any]]:
    if doc_id:
        snap = doc_snapshots[doc_id]
        safe_doc_name = _safe_basename_cross_platform(snap["name"])
        lbl = _safe_basename_cross_platform((label or safe_doc_name).strip()) or fallback_label
        meta = {
            "source_type": "workspace_doc",
            "doc_id": snap["id"],
            "doc_name": safe_doc_name,
            "doc_revision": snap["revision"],
        }
        return lbl, snap["data"], meta, dict(snap["header"])

    if profile:
        prof_info = AI_MODEL_PROFILES.get(profile)
        if prof_info is None:
            raise ValueError(f"未知 AI 预设: {profile}")
        prof_task = str(prof_info.get("task", "")).strip().lower()
        if prof_task and prof_task != "custom" and prof_task != task:
            raise ValueError(f"模型预设 {profile} 属于 {prof_task} 任务，与当前盲测任务 {task} 不一致")
        out, info = run_ai_task(
            source_data,
            task=prof_task or task,
            profile=profile,
            cond_vec=cond_vec,
            prefer_coreml=prefer_coreml,
        )
        if info.get("fallback_used"):
            raise ValueError(
                f"模型预设 {profile} 未安装对应本地权重，已阻止回退至内置算法（请先下载权重或改为对比工作区图像）"
            )
        if info.get("weight_outdated"):
            raise ValueError(
                f"模型预设 {profile} 本地权重 SHA-256 已过期，已阻止以当前版本号参与盲测（请先运行 ai-models download 更新权重）"
            )
        if info.get("engine") == "coreml" and info.get("coreml_provenance") != "verified_manifest":
            raise ValueError(
                f"模型预设 {profile} 的本地 CoreML 模型包未通过来源校验 (astrolab_provenance.json)，禁止以固定版本号参与盲测"
            )
        # Independently verify actual model SHA against the immutable hub digest for this profile
        expected_hub_sha = ai_mod._hub_sha_by_profile().get(profile, "")
        if expected_hub_sha:
            if info.get("engine") == "coreml":
                pkg_path = ai_mod.MODEL_DIR / str(prof_info.get("coreml_filename") or "")
                if not (pkg_path.exists() and ai_mod._coreml_matches_onnx_sha(pkg_path, expected_hub_sha, use_cache=False)):
                    raise ValueError(f"模型预设 {profile} 的 CoreML 包与官方清单摘要不匹配，已阻止参与盲测")
            else:
                actual_sha = str(info.get("model_sha256") or "").strip().lower()
                if actual_sha != expected_hub_sha:
                    raise ValueError(
                        f"模型预设 {profile} 实际执行的权重 SHA-256 ({actual_sha[:12]}) 与官方清单 ({expected_hub_sha[:12]}) 不匹配，已阻止参与盲测"
                    )
        lbl = _safe_basename_cross_platform((label or str(prof_info.get("label") or profile)).strip())
        clean_info = {k: v for k, v in info.items() if k != "resolved_model_path"}
        meta = {
            "source_type": "openastroai_profile",
            "profile": profile,
            **clean_info,
        }
        return lbl, out, meta, dict(source_header)

    raise ValueError(f"必须为 {fallback_label} 指定工作区图像或 OpenAstroAI 模型预设")


@router.get("/catalog")
def blindtest_catalog_api() -> dict[str, Any]:
    profiles = []
    for pid, cfg in AI_MODEL_PROFILES.items():
        if not pid.startswith("openastroai_"):
            continue
        avail = _profile_availability(cfg)
        profiles.append({
            "id": pid,
            "label": str(cfg.get("label", pid)),
            "task": str(cfg.get("task", "")),
            "default_cond": cfg.get("default_cond"),
            "cond_labels": cfg.get("cond_labels"),
            **avail,
        })
    return {
        "profiles": profiles,
        "failure_tags": FAILURE_TAG_CATALOG,
        "summary": blindtest_manager.summarize_votes(),
    }


def _decode_and_store_reference(raw: bytes, fname: str, label: str, source_doc_id: str) -> dict[str, Any]:
    safe_fname = _safe_basename_cross_platform(fname) or "external_reference.fits"
    arr, hdr = load_image_bytes(safe_fname, raw, preserve_linear=True, reject_nonfinite=True)
    shape_match = True
    shape_warning = None
    if source_doc_id:
        try:
            src_doc = workspace.get_doc(source_doc_id)
            if src_doc.data.shape[:2] != arr.shape[:2]:
                shape_match = False
                shape_warning = (
                    f"参考图分辨率 ({arr.shape[1]}x{arr.shape[0]}) 与原图 "
                    f"({src_doc.data.shape[1]}x{src_doc.data.shape[0]}) 不一致，无法直接逐像素对比。"
                )
        except KeyError:
            pass

    safe_label = _safe_basename_cross_platform(label.strip()) if label.strip() else ""
    doc_name = safe_label or f"REF_{safe_fname}"
    nd = workspace.create_document(doc_name, arr, header=hdr, stf_enabled=True, stf_linked=True)
    return {
        "document": nd.summary(),
        "label": doc_name,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "channels": int(arr.shape[2]) if arr.ndim == 3 else 1,
        "shape_match": shape_match,
        "warning": shape_warning,
    }


@router.post("/import-reference")
async def import_reference_api(
    file: UploadFile = File(...),
    label: str = Form(""),
    source_doc_id: str = Form(""),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件为空")
    fname = file.filename or "external_reference.fits"
    try:
        return await run_in_threadpool(_decode_and_store_reference, raw, fname, label, source_doc_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"解析外部参考图失败: {exc}") from exc


@router.post("/create")
def create_blindtest_api(req: BlindTestCreateRequest) -> dict[str, Any]:
    task_norm = str(req.task or "deconv").strip().lower()
    if task_norm not in VALID_TASKS:
        raise HTTPException(status_code=400, detail=f"无效盲测任务 {req.task!r}，允许: {VALID_TASKS}")

    if req.candidate_a_doc_id and req.candidate_a_doc_id == req.candidate_b_doc_id:
        raise HTTPException(status_code=400, detail="方案 A 与方案 B 选择了同一张工作区图像，禁止自我盲测对比")
    if (
        req.candidate_a_profile
        and req.candidate_a_profile == req.candidate_b_profile
        and req.candidate_a_cond == req.candidate_b_cond
    ):
        raise HTTPException(status_code=400, detail="方案 A 与方案 B 使用了完全相同的模型预设与条件参数，禁止自我盲测对比")

    # Capture immutable snapshots of ALL referenced workspace docs (source + doc candidates) BEFORE inference
    referenced_doc_ids = []
    for did in (req.source_doc_id, req.candidate_a_doc_id, req.candidate_b_doc_id):
        if did and did not in referenced_doc_ids:
            referenced_doc_ids.append(did)
    doc_snapshots: dict[str, dict[str, Any]] = {}
    try:
        for did in referenced_doc_ids:
            doc_snapshots[did] = _snapshot_workspace_doc(did)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    src_snap = doc_snapshots[req.source_doc_id]
    src_data = src_snap["data"]
    src_header = src_snap["header"]
    src_name = src_snap["name"]

    try:
        lbl_a, arr_a, meta_a, hdr_a = _resolve_candidate(
            src_data,
            src_header,
            doc_snapshots=doc_snapshots,
            doc_id=req.candidate_a_doc_id,
            profile=req.candidate_a_profile,
            label=req.candidate_a_label,
            cond_vec=req.candidate_a_cond,
            task=task_norm,
            prefer_coreml=req.prefer_coreml,
            fallback_label="方案 A",
        )
        lbl_b, arr_b, meta_b, hdr_b = _resolve_candidate(
            src_data,
            src_header,
            doc_snapshots=doc_snapshots,
            doc_id=req.candidate_b_doc_id,
            profile=req.candidate_b_profile,
            label=req.candidate_b_label,
            cond_vec=req.candidate_b_cond,
            task=task_norm,
            prefer_coreml=req.prefer_coreml,
            fallback_label="方案 B",
        )
        sess = blindtest_manager.create_session(
            task=task_norm,
            source_name=src_name,
            source_header=src_header,
            source_data=src_data,
            candidate_a_label=lbl_a,
            candidate_a_data=arr_a,
            candidate_a_meta=meta_a,
            candidate_a_header=hdr_a,
            candidate_b_label=lbl_b,
            candidate_b_data=arr_b,
            candidate_b_meta=meta_b,
            candidate_b_header=hdr_b,
            blind=req.blind,
            rig_meta=req.rig_meta,
            take_ownership=True,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"创建盲测会话失败: {exc}") from exc

    return {"session": sess.public_summary()}


@router.delete("/{session_id}")
def delete_blindtest_api(session_id: str) -> dict[str, Any]:
    removed = blindtest_manager.delete_session(session_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"盲测会话不存在或已过期: {session_id}")
    return {"deleted": True, "session_id": session_id}


@router.get("/{session_id}/image/{view}")
def blindtest_image_api(
    session_id: str,
    view: str,
    stretch: str = Query("shared_stf"),
    diff_gain: float = Query(8.0, ge=0.5, le=50.0),
    diff_mode: str = Query("luminance"),
    max_dim: int = Query(1600, ge=128, le=4096),
) -> Response:
    try:
        sess = blindtest_manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    dmode = (diff_mode or "luminance").strip().lower()
    if dmode not in VALID_DIFF_MODES:
        raise HTTPException(status_code=400, detail=f"未知差分模式: {diff_mode}")

    stf = sess.stf_strong if stretch == "strong_stf" else (sess.stf_shared if stretch == "shared_stf" else None)
    if view == "left":
        png = render_view_png(sess.left_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "right":
        png = render_view_png(sess.right_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "source":
        png = render_view_png(sess.source_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "diff_lr":
        png = render_diff_png(sess.left_data, sess.right_data, gain=diff_gain, max_dim=max_dim, diff_mode=dmode)
    elif view == "diff_l_src":
        png = render_diff_png(sess.left_data, sess.source_data, gain=diff_gain, max_dim=max_dim, diff_mode=dmode)
    elif view == "diff_r_src":
        png = render_diff_png(sess.right_data, sess.source_data, gain=diff_gain, max_dim=max_dim, diff_mode=dmode)
    else:
        raise HTTPException(status_code=400, detail=f"未知视图类型: {view}")

    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/{session_id}/vote")
def blindtest_vote_api(session_id: str, req: BlindTestVoteRequest) -> dict[str, Any]:
    try:
        vote, sess_public, summary = blindtest_manager.record_vote_atomic(
            session_id,
            winner=req.winner,
            failure_tags=req.failure_tags,
            rois=[r.model_dump() for r in req.rois],
            rig_meta=req.rig_meta,
            notes=req.notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VoteConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "vote": vote,
        "session": sess_public,
        "summary": summary,
    }


@router.post("/{session_id}/export-case")
def blindtest_export_case_api(session_id: str, req: BlindTestExportCaseRequest) -> dict[str, Any]:
    try:
        rois_payload = [r.model_dump() for r in req.rois] if req.rois is not None else None
        res = blindtest_manager.export_case_pack(
            session_id,
            user_consent=req.user_consent,
            rois=rois_payload,
            include_full_frames=req.include_full_frames,
            context_pad_px=req.context_pad_px,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return res


@router.get("/case/{case_id}/download")
def blindtest_download_case_api(case_id: str) -> FileResponse:
    safe_id = "".join(c for c in case_id if c.isalnum() or c in ("_", "-"))
    if safe_id != case_id:
        raise HTTPException(status_code=400, detail="非法案例包 ID")
    zpath = blindtest_manager.export_dir / f"{safe_id}.zip"
    if not zpath.exists():
        raise HTTPException(status_code=404, detail="案例包不存在")
    return FileResponse(path=str(zpath), media_type="application/zip", filename=f"{safe_id}.zip")


@router.get("/summary")
def blindtest_summary_api() -> dict[str, Any]:
    return blindtest_manager.summarize_votes()
