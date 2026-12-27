"""Asynchronous job submission, SSE real-time progress stream, cancellation, and artifact download API."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from backend.api.downloads import attachment_headers
from backend.api.stacking import spool_wbpp_uploads
from backend.engine.ai_onnx import run_ai_task
from backend.engine.io_handler import (
    export_image_bytes,
    generate_synthetic_stack_dataset,
)
from backend.engine.jobs import JobCancelledError, JobContext, job_manager
from backend.engine.mosaic import generate_synthetic_mosaic_panels, stitch_mosaic
from backend.engine.pipeline import AUTO_PRESETS, apply_single_step
from backend.engine.preprocess import run_wbpp_pipeline
from backend.engine.wbpp_inputs import WBPPStaging
from backend.registry import get_process, run_registered_process
from backend.state import workspace

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class JobSubmitRequest(BaseModel):
    kind: str  # process | auto_pipeline | ai_run | export | wbpp_demo | mosaic_demo | benchmark_delay
    doc_id: str | None = None
    op: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    title: str | None = None


def _get_doc_or_raise(doc_id: str | None):
    if not doc_id:
        raise ValueError("缺少 doc_id")
    return workspace.get_doc(doc_id)


@router.get("")
def list_recent_jobs() -> dict[str, Any]:
    return {
        "jobs": job_manager.list_jobs(),
        "active_workers": job_manager.active_worker_count(),
    }


@router.get("/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.get(job_id).snapshot()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    try:
        job_manager.get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return StreamingResponse(
        job_manager.stream_sse(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    try:
        snap = job_manager.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    snap["active_workers"] = job_manager.active_worker_count()
    return snap


@router.get("/{job_id}/download")
def download_job_artifact(job_id: str) -> Response:
    try:
        raw, media_type, fname = job_manager.get_artifact(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    headers = attachment_headers(fname)
    return Response(content=raw, media_type=media_type, headers=headers)


@router.post("/submit")
def submit_async_job(req: JobSubmitRequest) -> dict[str, Any]:
    kind = req.kind.strip().lower()

    if kind == "process":
        if not req.doc_id or not req.op:
            raise HTTPException(status_code=400, detail="process 任务需要提供 doc_id 与 op")
        try:
            doc = workspace.get_doc(req.doc_id)
            spec = get_process(req.op)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        title = req.title or spec.name
        with workspace.lock_with_mask(doc):
            input_copy = doc.data.copy()
            hdr_copy = dict(doc.header)
            base_revision = int(doc.revision)
            base_mask_state = workspace.effective_mask_state(doc)
        params_copy = dict(req.params)

        def _run_proc(ctx: JobContext) -> dict[str, Any]:
            ctx.report(0.12, f"准备执行 {spec.name}", f"{doc.width}×{doc.height}")
            run_params = {**params_copy, "header": hdr_copy} if (spec.id in ("spcc", "spfc") and "header" not in params_copy) else params_copy
            out, meta = run_registered_process(spec.id, input_copy, run_params)
            ctx.check()
            ctx.report(0.88, "应用遮罩并写入非破坏式历史栈", doc.name)
            commit_params = params_copy
            if spec.id == "ai_onnx":
                from backend.engine.ai_onnx import build_ai_replay_params

                commit_params = build_ai_replay_params(params_copy, meta)
            with workspace.lock_with_mask(doc):
                if doc.revision != base_revision or workspace.effective_mask_state(doc) != base_mask_state:
                    raise RuntimeError(
                        f"文档或关联蒙版在后台计算期间被修改 (rev {base_revision} -> {doc.revision})，已中止覆盖写入"
                    )
                workspace.resolve_mask(doc, strict=True)
                ctx.begin_commit()
                workspace.apply_with_mask(
                    doc,
                    spec.name,
                    commit_params,
                    out,
                    op=spec.id,
                    meta=meta,
                    expected_revision=base_revision,
                    expected_mask_state=base_mask_state,
                )
                if spec.disables_stf:
                    doc.stf_enabled = False
                    doc.stf_revision += 1
                if doc.stf_enabled:
                    doc.refresh_auto_stf()
                return {"document": doc.summary(), "meta": meta}

        rec = job_manager.submit(kind="process", title=title, fn=_run_proc, doc_id=doc.id)
        return rec.snapshot()

    if kind == "auto_pipeline":
        from backend.engine.image_wcs import image_wcs, transform_image_wcs

        try:
            doc = _get_doc_or_raise(req.doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        preset_key = str(req.params.get("preset", "broadband_nebula"))
        preset = AUTO_PRESETS.get(preset_key)
        if preset is None:
            raise HTTPException(status_code=400, detail=f"未知的一键预设: {preset_key}")

        with workspace.lock_with_mask(doc):
            cur_init = doc.data.copy()
            base_hdr = dict(doc.header)
            base_revision = int(doc.revision)
            base_mask_state = workspace.effective_mask_state(doc)

        def _run_pipe(ctx: JobContext) -> dict[str, Any]:
            from backend.engine.ai_onnx import build_ai_replay_params

            steps = preset["steps"]
            cur = cur_init.copy()
            cur_wcs = image_wcs(base_hdr)
            base_non_wcs = {k: v for k, v in base_hdr.items() if k not in cur_wcs}
            staged_steps: list[tuple[str, str, dict[str, Any], Any, dict[str, Any]]] = []
            disable_stf = False
            for idx, step in enumerate(steps, start=1):
                ctx.check()
                ctx.report(idx / (len(steps) + 1), f"执行预设第 {idx}/{len(steps)} 步", step["label"])
                op = get_process(str(step["op"])).id
                s_params = dict(step.get("params") or {})
                run_params = {**s_params, "header": {**base_non_wcs, **cur_wcs}} if (op in ("spcc", "spfc") and "header" not in s_params) else s_params
                out, meta = apply_single_step(cur, op, run_params)
                ctx.check()
                cur_wcs = transform_image_wcs(cur_wcs, cur.shape, out.shape, meta, masked=False)
                commit_p = build_ai_replay_params(s_params, meta) if op == "ai_onnx" else s_params
                staged_steps.append((op, str(step["label"]), commit_p, out, meta))
                cur = out
                if op in ("mas", "arcsinh", "ghs", "histogram"):
                    disable_stf = True

            with workspace.lock_with_mask(doc):
                if doc.revision != base_revision or workspace.effective_mask_state(doc) != base_mask_state:
                    raise RuntimeError(f"文档或关联蒙版在预设执行期间被并发修改 (rev {base_revision} -> {doc.revision})，已中止提交")
                ctx.begin_commit()
                for op, label, commit_p, out, meta in staged_steps:
                    workspace.apply_with_mask(doc, label, commit_p, out, respect_mask=False, op=op, meta=meta)
                if disable_stf:
                    doc.stf_enabled = False
                doc.refresh_auto_stf()
                return {"document": doc.summary(), "preset": preset["name"]}

        rec = job_manager.submit(kind="auto_pipeline", title=req.title or f"一键预设：{preset['name']}", fn=_run_pipe, doc_id=doc.id)
        return rec.snapshot()

    if kind == "ai_run":
        try:
            doc = _get_doc_or_raise(req.doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        p = dict(req.params)
        with workspace.lock_with_mask(doc):
            input_copy = doc.data.copy()
            source_header = dict(doc.header)
            base_name = doc.name
            base_stf_enabled = bool(doc.stf_enabled)
            base_stf_linked = bool(doc.stf_linked)
            base_revision = doc.revision
            base_mask_state = workspace.effective_mask_state(doc)

        def _run_ai(ctx: JobContext) -> dict[str, Any]:
            ctx.report(0.10, "初始化 ONNX / CoreML 推理会话", str(p.get("model_name", "builtin")))
            out, info = run_ai_task(
                input_copy,
                task=str(p.get("task", "starless")),
                model_name=str(p.get("model_name", "builtin")),
                tile_size=int(p["tile_size"]) if p.get("tile_size") is not None else None,
                overlap=int(p["overlap"]) if p.get("overlap") is not None else None,
                blend_amount=float(p.get("blend_amount", 1.0)),
                prefer_coreml=bool(p.get("prefer_coreml", True)),
                pre_stretch=bool(p.get("pre_stretch", False)),
                profile=p.get("profile"),
                target_bg=float(p.get("target_bg", 0.22)),
                cond_vec=p.get("cond_vec"),
                guard_margin=int(p["guard_margin"]) if p.get("guard_margin") is not None else None,
                auto_linear_norm=p.get("auto_linear_norm"),
                rgb_mode=p.get("rgb_mode"),
                domain_mode=p.get("domain_mode"),
            )
            ctx.check()
            ctx.report(0.92, "合并推理分块并提交历史", doc.name)
            from backend.engine.ai_onnx import build_ai_replay_params

            replay_params = build_ai_replay_params(p, info)
            resolved_task = replay_params["task"]
            resolved_model = replay_params["model_name"]
            if p.get("create_new"):
                ctx.begin_commit()
                base = base_name.rsplit(".", 1)[0]
                nd = workspace.create_document(
                    f"{base}_AI_{resolved_task}.fits",
                    out,
                    header=source_header,
                    stf_enabled=base_stf_enabled,
                    stf_linked=base_stf_linked,
                )
                return {"document": nd.summary(), "ai_info": info, "created_new": True}
            with workspace.lock_with_mask(doc):
                if doc.revision != base_revision or workspace.effective_mask_state(doc) != base_mask_state:
                    raise RuntimeError(
                        f"文档或关联蒙版在后台计算期间被修改 (rev {base_revision} -> {doc.revision})，已中止覆盖写入"
                    )
                workspace.resolve_mask(doc, strict=True)
                ctx.begin_commit()
                workspace.apply_with_mask(
                    doc,
                    f"AI 推理 ({resolved_model}:{resolved_task})",
                    replay_params,
                    out,
                    op="ai_onnx",
                    expected_revision=base_revision,
                    expected_mask_state=base_mask_state,
                )
                if doc.stf_enabled:
                    doc.refresh_auto_stf()
                return {"document": doc.summary(), "ai_info": info, "created_new": False}

        rec = job_manager.submit(kind="ai_run", title=req.title or "AI 分块推理", fn=_run_ai, doc_id=doc.id)
        return rec.snapshot()

    if kind == "export":
        try:
            doc = _get_doc_or_raise(req.doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        fmt = str(req.params.get("fmt", "tiff16"))
        apply_stf = bool(req.params.get("apply_stf", False))
        icc = str(req.params.get("icc_profile", "srgb"))
        with doc.lock:
            snap_data = doc.data.copy()
            snap_hdr = dict(doc.header)
            stf_en = apply_stf and doc.stf_enabled
            stf_p = {k: list(v) for k, v in (doc.stf_params or {}).items()}
            snap_name = doc.name
            snap_w, snap_h = doc.width, doc.height

        def _run_exp(ctx: JobContext) -> dict[str, Any]:
            ctx.report(0.25, "准备全分辨率浮点矩阵与色彩配置", f"{snap_w}×{snap_h} ({icc})")
            raw, media_type, ext = export_image_bytes(
                snap_data,
                snap_hdr,
                fmt=fmt,
                stf_enabled=stf_en,
                stf_params=stf_p,
                icc_profile=icc,
            )
            ctx.report(0.85, "完成编码封装，准备下载载荷", f"{round(len(raw) / 1024, 1)} KB")
            base = snap_name.rsplit(".", 1)[0]
            fname = f"{base}_astrolab.{ext}"
            return {
                "filename": fname,
                "size_bytes": len(raw),
                "format": fmt,
                "_artifact_bytes": raw,
                "_artifact_filename": fname,
                "_artifact_media_type": media_type,
            }

        rec = job_manager.submit(kind="export", title=req.title or f"全尺寸导出 ({fmt.upper()})", fn=_run_exp, doc_id=doc.id)
        return rec.snapshot()

    if kind == "wbpp_demo":
        p = dict(req.params)

        def _run_wbpp_demo(ctx: JobContext) -> dict[str, Any]:
            ctx.report(0.10, "生成合成亮场与暗平偏置校准集", "5 Lights + Satellite")
            ds = generate_synthetic_stack_dataset()
            light_items = [(fname, arr) for fname, arr, _ in ds["lights"]]
            sat_name, sat_arr, _ = ds["lights"][2]
            sat_doc = workspace.create_document(
                name=f"Raw_{sat_name}_WithSatellite",
                data=sat_arr,
                header={"NOTE": "Single raw light with satellite trail & vignetting"},
                stf_enabled=True,
                stf_linked=True,
            )
            master, diagnostics = run_wbpp_pipeline(
                light_items=light_items,
                darks=ds["darks"],
                flats=ds["flats"],
                biases=ds["biases"],
                do_cosmetic=True,
                do_align=True,
                dark_optimization=bool(p.get("dark_optimization", False)),
                do_local_norm=bool(p.get("do_local_norm", False)),
                drizzle_scale=int(p.get("drizzle_scale", 1)),
                use_quality_weights=bool(p.get("use_quality_weights", True)),
                integration_method=str(p.get("method", "winsorized_sigma")),
                sigma_low=float(p.get("sigma_low", 2.8)),
                sigma_high=float(p.get("sigma_high", 2.8)),
            )
            ctx.report(0.92, "生成叠加主图文档", "Master_Stacked_Clean")
            suffix = "_2xDrizzle" if int(p.get("drizzle_scale", 1)) > 1 else ""
            master_doc = workspace.create_document(
                name=f"Master_Stacked_Clean{suffix}.fits",
                data=master,
                header={"OBJECT": "Synthetic Stacked", "NFRAMES": "5"},
                stf_enabled=True,
                stf_linked=True,
            )
            return {
                "document": master_doc.summary(),
                "raw_comparison_doc": sat_doc.summary(),
                "diagnostics": diagnostics,
            }

        rec = job_manager.submit(kind="wbpp_demo", title=req.title or "WBPP 3.0 校准配准叠加", fn=_run_wbpp_demo)
        return rec.snapshot()

    if kind == "mosaic_demo":
        p = dict(req.params)

        def _run_mos_demo(ctx: JobContext) -> dict[str, Any]:
            ctx.report(0.10, "生成双视野重叠星云面板", "2 Panels")
            panels = generate_synthetic_mosaic_panels()
            panel_docs = [
                workspace.create_document(fn, arr, stf_enabled=True, stf_linked=True).summary()
                for fn, arr in panels
            ]
            mosaic, info = stitch_mosaic(
                panels,
                feather_px=int(p.get("feather_px", 48)),
                match_gradients=bool(p.get("match_gradients", True)),
                blend_mode=str(p.get("blend_mode", "feather")),
            )
            ctx.report(0.92, "写入广域马赛克主文档", f"{info['width']}×{info['height']}")
            mos_doc = workspace.create_document(
                "Mosaic_WideField_Stitched.fits",
                mosaic,
                header={"OBJECT": "Mosaic Demo", "NPANELS": "2"},
                stf_enabled=True,
                stf_linked=True,
            )
            return {"document": mos_doc.summary(), "panel_docs": panel_docs, "mosaic_info": info}

        rec = job_manager.submit(kind="mosaic_demo", title=req.title or "多面板无缝马赛克拼接", fn=_run_mos_demo)
        return rec.snapshot()

    if kind == "benchmark_delay":
        # Multi-stage controllable heavy buffer task for concurrent cancellation & memory reclamation stress tests
        steps = max(4, min(100, int(req.params.get("steps", 20))))
        step_ms = max(10, min(500, int(req.params.get("step_ms", 60))))
        alloc_mb = max(0, min(128, int(req.params.get("alloc_mb", 16))))

        def _run_sim(ctx: JobContext) -> dict[str, Any]:
            import numpy as np

            scratch = np.ones((alloc_mb * 256, 1024), dtype=np.float32) if alloc_mb > 0 else None
            try:
                for i in range(1, steps + 1):
                    ctx.report(i / (steps + 1), f"阶段演算 ({i}/{steps})", f"缓冲 {alloc_mb}MB")
                    deadline = time.monotonic() + (step_ms / 1000.0)
                    while time.monotonic() < deadline:
                        ctx.check()
                        time.sleep(min(0.015, max(0.002, deadline - time.monotonic())))
                return {"steps_completed": steps, "scratch_sum": float(scratch[0, 0]) if scratch is not None else 0.0}
            finally:
                del scratch

        rec = job_manager.submit(kind="benchmark_delay", title=req.title or "多阶段并发压测任务", fn=_run_sim)
        return rec.snapshot()

    raise HTTPException(status_code=400, detail=f"不支持的异步任务类型: {req.kind}")


@router.post("/stacking-upload")
async def submit_stacking_upload_job(
    lights: list[UploadFile] = File(...),
    darks: list[UploadFile] | None = File(default=None),
    flats: list[UploadFile] | None = File(default=None),
    flat_darks: list[UploadFile] | None = File(default=None),
    biases: list[UploadFile] | None = File(default=None),
    debayer_pattern: str = Form(default="NONE"),
    cfa_drizzle: bool = Form(default=False),
    drizzle_scale: int = Form(default=1),
    integration_method: str = Form(default="winsorized_sigma"),
    sigma_low: float = Form(default=2.8),
    sigma_high: float = Form(default=2.8),
    pedestal: float = Form(default=0.0),
    max_fwhm: float = Form(default=0.0),
    max_eccentricity: float = Form(default=0.0),
    do_cosmetic: bool = Form(default=True),
    do_align: bool = Form(default=True),
    distortion_correction: bool = Form(default=False),
    dark_optimization: bool = Form(default=False),
    do_local_norm: bool = Form(default=False),
    use_quality_weights: bool = Form(default=True),
    weight_formula: str | None = Form(default=None),
    excluded_filenames: str | None = Form(default=None),
    output_name: str = Form(default="Master_Light.fits"),
) -> dict[str, Any]:
    pattern = None if debayer_pattern.upper() == "NONE" else debayer_pattern.upper()
    use_cfa = pattern is not None or cfa_drizzle
    excl_set = {s.strip() for s in (excluded_filenames or "").split(",") if s.strip()}

    staging = WBPPStaging()
    try:
        l_paths = await spool_wbpp_uploads(lights, staging.root)
        d_paths = await spool_wbpp_uploads(darks, staging.root)
        f_paths = await spool_wbpp_uploads(flats, staging.root)
        fd_paths = await spool_wbpp_uploads(flat_darks, staging.root)
        b_paths = await spool_wbpp_uploads(biases, staging.root)
    except BaseException:
        staging.cleanup()
        raise

    def _run_stack(ctx: JobContext) -> dict[str, Any]:
        ctx.report(0.08, "解码上传亮场与校准帧", f"{len(l_paths)} 亮场")
        l_entries = staging.stage(((name, path) for name, path in l_paths if name not in excl_set), raw_cfa=use_cfa)
        if not l_entries:
            raise ValueError("所有亮场均被手动剔除，至少保留 1 帧")
        d_entries = staging.stage(d_paths, raw_cfa=use_cfa)
        f_entries = staging.stage(f_paths, raw_cfa=use_cfa)
        fd_entries = staging.stage(fd_paths, raw_cfa=use_cfa)
        b_entries = staging.stage(b_paths, raw_cfa=use_cfa)
        staging.prepare()

        master, diagnostics = run_wbpp_pipeline(
            light_items=[(name, path) for name, path, _ in l_entries],
            darks=[path for _, path, _ in d_entries],
            flats=[path for _, path, _ in f_entries],
            flat_darks=[path for _, path, _ in fd_entries],
            biases=[path for _, path, _ in b_entries],
            scratch_dir=staging.root,
            debayer_pattern=pattern,
            drizzle_scale=drizzle_scale,
            cfa_drizzle=cfa_drizzle,
            integration_method=integration_method,
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            pedestal=pedestal,
            max_fwhm=max_fwhm,
            max_eccentricity=max_eccentricity,
            do_cosmetic=do_cosmetic,
            do_align=do_align,
            distortion_correction=distortion_correction,
            dark_optimization=dark_optimization,
            do_local_norm=do_local_norm,
            use_quality_weights=use_quality_weights,
            weight_formula=weight_formula,
        )
        ctx.report(0.94, "创建叠加主图文档", output_name)
        doc = workspace.create_document(
            name=output_name or "Master_Light.fits",
            data=master,
            header={**staging.master_header(), "OBJECT": "Stacked Master", "NFRAMES": str(len(l_entries))},
            stf_enabled=True,
            stf_linked=True,
        )
        return {"document": doc.summary(), "diagnostics": diagnostics}

    try:
        rec = job_manager.submit(kind="wbpp_upload", title=f"WBPP 叠加 ({len(l_paths)} 帧)", fn=_run_stack)
    except Exception:
        staging.cleanup()
        raise
    rec.future.add_done_callback(lambda _: staging.cleanup())
    return rec.snapshot()
