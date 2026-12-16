"""FastAPI routes for AstroLab AI Anonymous A/B Blind-Test, Diff View & Failure-ROI Export."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.engine.ai_blindtest import (
    FAILURE_TAG_CATALOG,
    blindtest_manager,
    render_diff_png,
    render_view_png,
)
from backend.engine.ai_onnx import AI_MODEL_PROFILES, run_ai_task
from backend.engine.io_handler import load_image_bytes
from backend.state import workspace

router = APIRouter(prefix="/api/ai/blindtest", tags=["ai-blindtest"])


class BlindTestCreateRequest(BaseModel):
    source_doc_id: str
    task: str = "deconv"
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


class BlindTestVoteRequest(BaseModel):
    winner: str = Field(..., description="One of: left, right, tie, both_bad")
    failure_tags: list[str] = Field(default_factory=list)
    rois: list[dict[str, Any]] = Field(default_factory=list)
    rig_meta: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class BlindTestExportCaseRequest(BaseModel):
    user_consent: bool = False
    rois: list[dict[str, Any]] = Field(default_factory=list)
    include_full_frames: bool = False
    context_pad_px: int = Field(default=64, ge=0, le=256)


def _resolve_candidate(
    source_doc: Any,
    *,
    doc_id: str | None,
    profile: str | None,
    label: str | None,
    cond_vec: list[float] | None,
    task: str,
    prefer_coreml: bool,
    fallback_label: str,
) -> tuple[str, Any, dict[str, Any]]:
    if doc_id:
        cand_doc = workspace.get_doc(doc_id)
        lbl = (label or cand_doc.name).strip() or fallback_label
        meta = {
            "source_type": "workspace_doc",
            "doc_id": cand_doc.id,
            "doc_name": cand_doc.name,
        }
        return lbl, cand_doc.data, meta

    if profile:
        prof_info = AI_MODEL_PROFILES.get(profile)
        if prof_info is None:
            raise ValueError(f"未知 AI 预设: {profile}")
        out, info = run_ai_task(
            source_doc.data,
            task=str(prof_info.get("task", task)),
            profile=profile,
            cond_vec=cond_vec,
            prefer_coreml=prefer_coreml,
        )
        lbl = (label or str(prof_info.get("label") or profile)).strip()
        meta = {
            "source_type": "openastroai_profile",
            "profile": profile,
            **info,
        }
        return lbl, out, meta

    raise ValueError(f"必须为 {fallback_label} 指定工作区图像或 OpenAstroAI 模型预设")


@router.get("/catalog")
def blindtest_catalog_api() -> dict[str, Any]:
    profiles = [
        {
            "id": pid,
            "label": str(cfg.get("label", pid)),
            "task": str(cfg.get("task", "")),
            "default_cond": cfg.get("default_cond"),
            "cond_labels": cfg.get("cond_labels"),
        }
        for pid, cfg in AI_MODEL_PROFILES.items()
        if pid.startswith("openastroai_")
    ]
    return {
        "profiles": profiles,
        "failure_tags": FAILURE_TAG_CATALOG,
        "summary": blindtest_manager.summarize_votes(),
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
        arr, hdr = load_image_bytes(fname, raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"解析外部参考图失败: {exc}") from exc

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

    doc_name = label.strip() or f"REF_{fname}"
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


@router.post("/create")
def create_blindtest_api(req: BlindTestCreateRequest) -> dict[str, Any]:
    try:
        src_doc = workspace.get_doc(req.source_doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        lbl_a, arr_a, meta_a = _resolve_candidate(
            src_doc,
            doc_id=req.candidate_a_doc_id,
            profile=req.candidate_a_profile,
            label=req.candidate_a_label,
            cond_vec=req.candidate_a_cond,
            task=req.task,
            prefer_coreml=req.prefer_coreml,
            fallback_label="方案 A",
        )
        lbl_b, arr_b, meta_b = _resolve_candidate(
            src_doc,
            doc_id=req.candidate_b_doc_id,
            profile=req.candidate_b_profile,
            label=req.candidate_b_label,
            cond_vec=req.candidate_b_cond,
            task=req.task,
            prefer_coreml=req.prefer_coreml,
            fallback_label="方案 B",
        )
        sess = blindtest_manager.create_session(
            task=req.task,
            source_name=src_doc.name,
            source_header=dict(src_doc.header),
            source_data=src_doc.data,
            candidate_a_label=lbl_a,
            candidate_a_data=arr_a,
            candidate_a_meta=meta_a,
            candidate_b_label=lbl_b,
            candidate_b_data=arr_b,
            candidate_b_meta=meta_b,
            blind=req.blind,
            rig_meta=req.rig_meta,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"创建盲测会话失败: {exc}") from exc

    return {"session": sess.public_summary()}


@router.get("/{session_id}/image/{view}")
def blindtest_image_api(
    session_id: str,
    view: str,
    stretch: str = Query("shared_stf"),
    diff_gain: float = Query(8.0, ge=0.5, le=50.0),
    max_dim: int = Query(1600, ge=128, le=4096),
) -> Response:
    try:
        sess = blindtest_manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    stf = sess.stf_strong if stretch == "strong_stf" else (sess.stf_shared if stretch == "shared_stf" else None)
    if view == "left":
        png = render_view_png(sess.left_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "right":
        png = render_view_png(sess.right_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "source":
        png = render_view_png(sess.source_data, stf_params=stf, stretch=stretch, max_dim=max_dim)
    elif view == "diff_lr":
        png = render_diff_png(sess.left_data, sess.right_data, gain=diff_gain, max_dim=max_dim)
    elif view == "diff_l_src":
        png = render_diff_png(sess.left_data, sess.source_data, gain=diff_gain, max_dim=max_dim)
    elif view == "diff_r_src":
        png = render_diff_png(sess.right_data, sess.source_data, gain=diff_gain, max_dim=max_dim)
    else:
        raise HTTPException(status_code=400, detail=f"未知视图类型: {view}")

    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/{session_id}/vote")
def blindtest_vote_api(session_id: str, req: BlindTestVoteRequest) -> dict[str, Any]:
    try:
        vote = blindtest_manager.record_vote(
            session_id,
            winner=req.winner,
            failure_tags=req.failure_tags,
            rois=req.rois,
            rig_meta=req.rig_meta,
            notes=req.notes,
        )
        sess = blindtest_manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "vote": vote,
        "session": sess.public_summary(),
        "summary": blindtest_manager.summarize_votes(),
    }


@router.post("/{session_id}/export-case")
def blindtest_export_case_api(session_id: str, req: BlindTestExportCaseRequest) -> dict[str, Any]:
    try:
        res = blindtest_manager.export_case_pack(
            session_id,
            user_consent=req.user_consent,
            rois=req.rois,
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
