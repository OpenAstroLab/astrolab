"""Non-destructive `.astrolab` ZIP project serialization & deterministic pipeline/mask/snapshot restoration."""

from __future__ import annotations

import copy
import io
import json
import zipfile
from typing import Any

import numpy as np

from backend.engine.image_wcs import image_wcs, replace_image_wcs
from backend.state import Document, HistoryEntry, SnapshotBranch, lock_documents, to_luminance, workspace as _default_workspace


def _encode_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr.astype(np.float32, copy=False), allow_pickle=False)
    return buf.getvalue()


def _decode_npy(raw: bytes, *, name: str = "", require_finite: bool = True) -> np.ndarray:
    buf = io.BytesIO(raw)
    arr = np.load(buf, allow_pickle=False).astype(np.float32)
    if require_finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"工程文件损坏：{name or 'npy'} 包含非有限像素 (NaN/Inf)")
    return arr


def _validate_inline_mask_spec(ms_obj: Any, *, label: str = "mask_spec") -> None:
    """Validate any inline raster mask descriptor (incl. nested intersect masks) upfront on project load (R8-P1-04, R12-P1-01)."""
    if not isinstance(ms_obj, dict):
        return
    kind = str(ms_obj.get("type") or ms_obj.get("mode") or "linear_gradient").lower().strip()
    if kind == "intersect":
        raw_items = ms_obj.get("masks")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(f"工程文件损坏：{label} 组合蒙版 intersect 缺少有效的 masks 列表")
        for idx_sub, sub in enumerate(raw_items):
            if not isinstance(sub, dict) or not sub:
                raise ValueError(f"工程文件损坏：{label} 组合蒙版 intersect 第 {idx_sub + 1} 项无效")
            _validate_inline_mask_spec(sub, label=f"{label}.masks[{idx_sub}]")
        return
    if kind == "raster_inline":
        from backend.engine.mask import rasterize_mask_spec

        raw_sh = ms_obj.get("shape")
        if not (isinstance(raw_sh, (list, tuple)) and len(raw_sh) == 2 and int(raw_sh[0]) > 0 and int(raw_sh[1]) > 0):
            raise ValueError(f"工程文件损坏：{label} 内联栅格蒙版 shape 无效")
        rasterize_mask_spec(ms_obj, (int(raw_sh[0]), int(raw_sh[1])))


def save_project_bytes(doc: Document, workspace_registry: Any | None = None) -> bytes:
    """Atomically snapshot under deadlock-free ordered doc+mask locks and serialize into `.astrolab` ZIP."""
    ws = workspace_registry if workspace_registry is not None else _default_workspace
    while True:
        mask_id = doc.mask_doc_id if (doc.mask_spec is None and ws is not None) else None
        m_doc = ws.documents.get(mask_id) if (mask_id and ws is not None) else None
        with lock_documents(doc, m_doc):
            cur_mask_id = doc.mask_doc_id if (doc.mask_spec is None and ws is not None) else None
            cur_m_doc = ws.documents.get(cur_mask_id) if (cur_mask_id and ws is not None) else None
            if cur_m_doc is not m_doc:
                continue
            doc.capture_current_wcs()
            snap_name = str(doc.name)
            snap_header = copy.deepcopy(doc.header)
            snap_initial_data = doc.history[0].data.copy()
            snap_initial_wcs = copy.deepcopy(doc.history[0].wcs)
            snap_initial_has_wcs = bool(doc.initial_has_wcs)
            snap_truncated_had_wcs = bool(doc.truncated_had_wcs)
            snap_initial_wcs_orig = copy.deepcopy(doc.initial_wcs_snapshot) if doc.initial_wcs_snapshot is not None else copy.deepcopy(snap_initial_wcs)
            snap_stf_enabled = bool(doc.stf_enabled)
            snap_stf_linked = bool(doc.stf_linked)
            snap_stf_params = copy.deepcopy(doc.stf_params)
            snap_mask_spec = copy.deepcopy(doc.mask_spec)
            snap_mask_enabled = bool(doc.mask_enabled)
            snap_mask_inverted = bool(doc.mask_inverted)
            snap_mask_show_overlay = bool(doc.mask_show_overlay)
            snap_history_index = int(doc.history_index)
            snap_history_truncated = bool(doc.history_truncated or (bool(doc.history) and bool(doc.history[0].op)))
            active_raster_mask: np.ndarray | None = None
            active_mask_name: str | None = None
            if m_doc is not None:
                active_raster_mask = np.clip(to_luminance(m_doc.data), 0.0, 1.0).astype(np.float32, copy=True)
                active_mask_name = str(m_doc.name)

            hist_records: list[dict[str, Any]] = []
            for entry in doc.history[1:]:
                has_mask = entry.mask_snapshot is not None
                has_data = (not bool(entry.op)) or (entry.op == "ai_onnx")
                hist_records.append(
                    {
                        "label": entry.label,
                        "op": entry.op,
                        "params": copy.deepcopy(entry.params),
                        "enabled": bool(entry.enabled),
                        "mask_inverted": bool(entry.mask_inverted),
                        "mask_spec": copy.deepcopy(entry.mask_spec),
                        "has_mask": has_mask,
                        "mask_array": entry.mask_snapshot.copy() if has_mask and entry.mask_snapshot is not None else None,
                        "has_data": has_data,
                        "data_array": entry.data.copy() if has_data else None,
                        "wcs": copy.deepcopy(entry.wcs),
                        "calibration_wcs": copy.deepcopy(entry.calibration_wcs) if entry.calibration_wcs is not None else None,
                        "calibration_tracks_wcs": bool(entry.calibration_tracks_wcs) if entry.calibration_wcs is not None else None,
                        "anchored_calibration_wcs": copy.deepcopy(entry.anchored_calibration_wcs) if entry.anchored_calibration_wcs is not None else None,
                        "calibration_anchor_key": copy.deepcopy(entry.calibration_anchor_key) if entry.calibration_anchor_key is not None else None,
                        "calibration_expected_input_wcs": copy.deepcopy(entry.calibration_expected_input_wcs) if entry.calibration_expected_input_wcs is not None else None,
                        "anchored_wcs": copy.deepcopy(entry.anchored_wcs) if entry.anchored_wcs is not None else None,
                        "anchored_wcs_key": copy.deepcopy(entry.anchored_wcs_key) if entry.anchored_wcs_key is not None else None,
                        "pixel_transform": copy.deepcopy(entry.pixel_transform) if entry.pixel_transform is not None else None,
                        "invalidate_wcs": bool(entry.invalidate_wcs),
                        "mask_digest": entry.mask_digest,
                    }
                )

            snap_records: list[dict[str, Any]] = []
            for snap in doc.snapshots:
                snap_records.append(
                    {
                        "id": snap.id,
                        "name": snap.name,
                        "created_at": snap.created_at,
                        "stf_enabled": bool(snap.stf_enabled),
                        "stf_linked": bool(snap.stf_linked),
                        "stf_params": copy.deepcopy(snap.stf_params),
                        "viewport_adjust": copy.deepcopy(snap.viewport_adjust),
                        "steps_meta": copy.deepcopy(snap.steps_meta),
                        "wcs": copy.deepcopy(snap.entry.wcs),
                        "data_array": snap.entry.data.copy(),
                    }
                )
            break

    buf = io.BytesIO()
    steps_meta: list[dict[str, Any]] = []
    snapshots_meta: list[dict[str, Any]] = []

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("initial.npy", _encode_npy(snap_initial_data))
        for idx, rec in enumerate(hist_records, start=1):
            if rec["has_mask"] and rec["mask_array"] is not None:
                zf.writestr(f"mask_{idx}.npy", _encode_npy(rec["mask_array"]))
            if rec["has_data"] and rec["data_array"] is not None:
                zf.writestr(f"step_{idx}.npy", _encode_npy(rec["data_array"]))
            step_meta_item: dict[str, Any] = {
                "label": rec["label"],
                "op": rec["op"],
                "params": rec["params"],
                "enabled": rec["enabled"],
                "mask_inverted": rec["mask_inverted"],
                "mask_spec": rec["mask_spec"],
                "has_mask": rec["has_mask"],
                "has_data": rec["has_data"],
                "wcs": rec["wcs"],
            }
            if rec.get("calibration_wcs") is not None:
                step_meta_item["calibration_wcs"] = rec["calibration_wcs"]
                if rec.get("calibration_tracks_wcs") is not None:
                    step_meta_item["calibration_tracks_wcs"] = bool(rec["calibration_tracks_wcs"])
            if rec.get("calibration_anchor_key") is not None and rec.get("calibration_expected_input_wcs") is not None:
                step_meta_item["calibration_anchor_key"] = rec["calibration_anchor_key"]
                step_meta_item["calibration_expected_input_wcs"] = rec["calibration_expected_input_wcs"]
                if rec.get("anchored_calibration_wcs") is not None:
                    step_meta_item["anchored_calibration_wcs"] = rec["anchored_calibration_wcs"]
            if rec.get("anchored_wcs") is not None and rec.get("anchored_wcs_key") is not None:
                step_meta_item["anchored_wcs"] = rec["anchored_wcs"]
                step_meta_item["anchored_wcs_key"] = rec["anchored_wcs_key"]
            if rec.get("pixel_transform") is not None:
                step_meta_item["pixel_transform"] = rec["pixel_transform"]
            if rec.get("invalidate_wcs"):
                step_meta_item["invalidate_wcs"] = True
            if rec.get("mask_digest") is not None:
                step_meta_item["mask_digest"] = rec["mask_digest"]
            steps_meta.append(step_meta_item)

        for s_idx, srec in enumerate(snap_records, start=1):
            zf.writestr(f"snap_{s_idx}.npy", _encode_npy(srec["data_array"]))
            snapshots_meta.append(
                {
                    "id": srec["id"],
                    "name": srec["name"],
                    "created_at": srec["created_at"],
                    "stf_enabled": srec["stf_enabled"],
                    "stf_linked": srec["stf_linked"],
                    "stf_params": srec["stf_params"],
                    "viewport_adjust": srec["viewport_adjust"],
                    "steps_meta": srec["steps_meta"],
                    "wcs": srec["wcs"],
                    "file": f"snap_{s_idx}.npy",
                }
            )

        if active_raster_mask is not None:
            zf.writestr("active_mask.npy", _encode_npy(active_raster_mask))

        manifest = {
            "version": "9.0",
            "name": snap_name,
            "header": snap_header,
            "initial_wcs": snap_initial_wcs,
            "initial_has_wcs": snap_initial_has_wcs,
            "truncated_had_wcs": snap_truncated_had_wcs,
            "initial_wcs_snapshot": snap_initial_wcs_orig,
            "stf_enabled": snap_stf_enabled,
            "stf_linked": snap_stf_linked,
            "stf_params": snap_stf_params,
            "mask_spec": snap_mask_spec,
            "has_active_raster_mask": active_raster_mask is not None,
            "active_mask_name": active_mask_name,
            "mask_enabled": snap_mask_enabled,
            "mask_inverted": snap_mask_inverted,
            "mask_show_overlay": snap_mask_show_overlay,
            "history_index": snap_history_index,
            "history_truncated": snap_history_truncated,
            "steps": steps_meta,
            "snapshots": snapshots_meta,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return buf.getvalue()


def load_project_bytes(raw: bytes, workspace_registry: Any) -> Document:
    """Restore a `.astrolab` archive into the WorkspaceState by replaying registered operations, masks, and snapshots."""
    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(raw), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("无效的 .astrolab 工程文件（非 ZIP 格式）") from exc

    with zf_ctx as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names or "initial.npy" not in names:
            raise ValueError("工程文件缺少 manifest.json 或 initial.npy")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        initial_data = _decode_npy(zf.read("initial.npy"), name="initial.npy")

        steps = manifest.get("steps") or []
        has_history_wcs = "initial_wcs" in manifest
        source_header = dict(manifest.get("header") or {})
        if not has_history_wcs:
            # Older archives only stored the active WCS. It may describe the source or
            # a subsequently solved geometry. An enabled crop or rotation makes that ambiguous.
            spatial_history = [*steps]
            for snapshot in manifest.get("snapshots") or []:
                spatial_history.extend(snapshot.get("steps_meta") or [])
            if any(step.get("enabled", True) and step.get("op") in {"geometry", "auto_crop"}
                   for step in spatial_history):
                source_header = replace_image_wcs(source_header, {})

        doc = workspace_registry.create_document(
            name=str(manifest.get("name", "Restored_Project.fits")),
            data=initial_data,
            header=source_header,
            stf_enabled=bool(manifest.get("stf_enabled", True)),
            stf_linked=bool(manifest.get("stf_linked", True)),
        )
        restored_mask_doc_id: str | None = None
        try:
            from backend.state import _has_any_celestial_wcs

            if has_history_wcs:
                raw_iwcs = manifest["initial_wcs"]
                if not isinstance(raw_iwcs, dict):
                    raise ValueError("工程文件损坏：initial_wcs 必须为字典对象")
                doc.history[0].wcs = dict(raw_iwcs)
                # For 41c41e1 archives (which store initial_wcs without initial_wcs_snapshot/initial_has_wcs), initialize origin snapshot from initial_wcs instead of active cropped header (R23-P0-03)
                if "initial_wcs_snapshot" not in manifest:
                    doc.initial_wcs_snapshot = dict(raw_iwcs)
                if "initial_has_wcs" not in manifest:
                    doc.initial_has_wcs = _has_any_celestial_wcs(raw_iwcs, doc.history[0]._shape)
            doc.history_truncated = bool(manifest.get("history_truncated", False))
            if "initial_wcs_snapshot" in manifest and isinstance(manifest["initial_wcs_snapshot"], dict):
                doc.initial_wcs_snapshot = dict(manifest["initial_wcs_snapshot"])
            if "initial_has_wcs" in manifest:
                doc.initial_has_wcs = bool(manifest["initial_has_wcs"])
            doc.truncated_had_wcs = bool(manifest.get("truncated_had_wcs", False))
            if manifest.get("stf_params"):
                doc.stf_params = manifest["stf_params"]
            if manifest.get("mask_spec"):
                ms_obj = dict(manifest["mask_spec"])
                _validate_inline_mask_spec(ms_obj, label="active mask_spec")
                doc.mask_spec = ms_obj
                doc.bump_mask_revision()
            doc.mask_enabled = bool(manifest.get("mask_enabled", True))
            doc.mask_inverted = bool(manifest.get("mask_inverted", False))
            doc.mask_show_overlay = bool(manifest.get("mask_show_overlay", False))
            if manifest.get("has_active_raster_mask"):
                if "active_mask.npy" not in names:
                    raise ValueError("工程文件损坏：缺少声明的活动栅格蒙版 active_mask.npy")
                m_arr = _decode_npy(zf.read("active_mask.npy"), name="active_mask.npy")
                m_name = str(manifest.get("active_mask_name") or f"{doc.name}_Mask")
                m_doc = workspace_registry.create_document(m_name, m_arr, stf_enabled=False, stf_linked=True)
                restored_mask_doc_id = m_doc.id
                doc.mask_doc_id = m_doc.id
                doc.mask_spec = None
                doc.bump_mask_revision()

            from backend.registry import get_process

            snapshot_indices: set[int] = set()
            for idx, st in enumerate(steps, start=1):
                if st.get("mask_spec"):
                    _validate_inline_mask_spec(st["mask_spec"], label=f"step_{idx}.mask_spec")
                mask_snap = None
                if st.get("has_mask"):
                    if f"mask_{idx}.npy" not in names:
                        raise ValueError(f"工程文件损坏：缺少声明的蒙版快照 mask_{idx}.npy")
                    mask_snap = _decode_npy(zf.read(f"mask_{idx}.npy"), name=f"mask_{idx}.npy")
                has_saved_step_data = bool(st.get("has_data") and f"step_{idx}.npy" in names)
                if st.get("has_data") and not has_saved_step_data:
                    raise ValueError(f"工程文件损坏：缺少声明的步骤像素快照 step_{idx}.npy")
                if has_saved_step_data:
                    snapshot_indices.add(idx)
                step_data = (
                    _decode_npy(zf.read(f"step_{idx}.npy"), name=f"step_{idx}.npy")
                    if has_saved_step_data
                    else initial_data
                )
                raw_op = str(st.get("op", "")).strip()
                canon_op = raw_op
                if raw_op:
                    try:
                        canon_op = get_process(raw_op).id
                    except ValueError:
                        canon_op = raw_op.lower()
                st_params = dict(st.get("params") or {})
                raw_cal_wcs = st.get("calibration_wcs")
                raw_tracks = st.get("calibration_tracks_wcs")
                if isinstance(raw_cal_wcs, dict):
                    cal_wcs_val: dict[str, Any] | None = dict(raw_cal_wcs)
                    cal_tracks_val: bool | None = (
                        bool(raw_tracks)
                        if isinstance(raw_tracks, bool)
                        else (bool(cal_wcs_val) and "header" not in st_params)
                    )
                elif canon_op in ("spcc", "spfc"):
                    # Legacy archive saved before calibration_wcs existed: baseline always ignored params["header"] and replayed SPCC/SPFC blind (R11-P0-01, R12-P0-01)
                    cal_wcs_val = {}
                    cal_tracks_val = False
                    st_params.pop("header", None)
                else:
                    cal_wcs_val = None
                    cal_tracks_val = False
                raw_anch_wcs = st.get("anchored_wcs")
                raw_anch_key = st.get("anchored_wcs_key")
                raw_cal_akey = st.get("calibration_anchor_key")
                raw_cal_exp = st.get("calibration_expected_input_wcs")
                raw_anch_cal = st.get("anchored_calibration_wcs")
                doc.history.append(
                    HistoryEntry(
                        label=str(st.get("label", canon_op or f"Step {idx}")),
                        params=st_params,
                        data=step_data,
                        op=canon_op,
                        enabled=bool(st.get("enabled", True)),
                        mask_snapshot=mask_snap,
                        mask_inverted=bool(st.get("mask_inverted", False)),
                        mask_spec=dict(st["mask_spec"]) if st.get("mask_spec") else None,
                        wcs=st.get("wcs", image_wcs(doc.header)),
                        calibration_wcs=cal_wcs_val,
                        calibration_tracks_wcs=cal_tracks_val,
                        anchored_wcs=dict(raw_anch_wcs) if isinstance(raw_anch_wcs, dict) else None,
                        anchored_wcs_key=list(raw_anch_key) if isinstance(raw_anch_key, list) else None,
                        pixel_transform=st.get("pixel_transform"),
                        invalidate_wcs=bool(st.get("invalidate_wcs", False)),
                        mask_digest=st.get("mask_digest") if isinstance(st.get("mask_digest"), str) else None,
                        anchored_calibration_wcs=dict(raw_anch_cal) if isinstance(raw_anch_cal, dict) else (dict(cal_wcs_val) if isinstance(raw_cal_akey, list) and isinstance(cal_wcs_val, dict) else None),
                        calibration_anchor_key=list(raw_cal_akey) if isinstance(raw_cal_akey, list) else None,
                        calibration_expected_input_wcs=dict(raw_cal_exp) if isinstance(raw_cal_exp, dict) else None,
                    )
                )

            for s_idx, sm in enumerate(manifest.get("snapshots") or [], start=1):
                if not isinstance(sm, dict):
                    raise ValueError(f"工程文件损坏：快照 #{s_idx} 元数据格式无效")
                for st_m in sm.get("steps_meta") or []:
                    if isinstance(st_m, dict) and st_m.get("mask_spec"):
                        _validate_inline_mask_spec(st_m["mask_spec"], label=f"snap_{s_idx}.mask_spec")
                s_file = str(sm.get("file") or "").strip()
                if not s_file or s_file not in names:
                    raise ValueError(f"工程文件损坏：缺少声明的快照文件 {s_file or f'snap_{s_idx}.npy'}")
                s_arr = _decode_npy(zf.read(s_file), name=s_file)
                s_entry = HistoryEntry(
                    label=str(sm.get("name", "快照")), params={}, data=s_arr,
                    wcs=sm.get("wcs", image_wcs(doc.header) if s_arr.shape[:2] == initial_data.shape[:2] else {}),
                )
                doc.snapshots.append(
                    SnapshotBranch(
                        id=str(sm.get("id", "snap")),
                        name=str(sm.get("name", "快照")),
                        created_at=float(sm.get("created_at", 0.0)),
                        entry=s_entry,
                        stf_enabled=bool(sm.get("stf_enabled", True)),
                        stf_linked=bool(sm.get("stf_linked", True)),
                        stf_params=dict(sm.get("stf_params") or {}),
                        viewport_adjust=dict(sm.get("viewport_adjust") or {}),
                        steps_meta=list(sm.get("steps_meta") or []),
                    )
                )

            target_idx = int(manifest.get("history_index", len(doc.history) - 1))
            doc.history_index = max(0, min(target_idx, len(doc.history) - 1))
            doc.replay_pipeline(
                rebuild_wcs=not has_history_wcs,
                snapshot_recovery_indices=snapshot_indices,
                active_limit=doc.history_index,
                refresh_stf=not bool(manifest.get("stf_params")),
            )
        except Exception:
            if restored_mask_doc_id is not None:
                try:
                    workspace_registry.delete_doc(restored_mask_doc_id)
                except Exception:
                    pass
            workspace_registry.delete_doc(doc.id)
            raise
        return doc
