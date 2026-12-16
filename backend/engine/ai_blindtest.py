"""Anonymous A/B blind-test, synchronized stretch/diff rendering, and failure-ROI case-pack engine."""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import time
import uuid
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from backend.engine.ai_onnx import estimate_psf_field_hwc
from backend.engine.io_handler import export_image_bytes
from backend.engine.stf import apply_stf_params, compute_auto_stf

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_BLINDTEST_DATA_DIR = ROOT_DIR / "data" / "blindtest_sessions"
DEFAULT_CASE_EXPORT_DIR = ROOT_DIR / "exports" / "blindtest_cases"

FAILURE_TAG_CATALOG: list[dict[str, str]] = [
    {"id": "halo_ring", "label": "亮星大光环/反射环"},
    {"id": "diffraction_spike", "label": "长衍射芒残留"},
    {"id": "dark_crater", "label": "暗坑洞/负值黑环"},
    {"id": "galaxy_core_damage", "label": "星系核/亮星云误伤"},
    {"id": "corner_coma", "label": "边角彗差/像散未修净"},
    {"id": "color_shift", "label": "星色偏/通道漂移"},
    {"id": "banding_mottle", "label": "CMOS 条纹/拖纹/斑驳"},
    {"id": "star_attenuation", "label": "暗星吞噬/通量衰减"},
    {"id": "false_stars", "label": "假星/背景过锐化噪点"},
    {"id": "seam_artifact", "label": "分块拼缝/边缘异常"},
    {"id": "other", "label": "其他问题"},
]
VALID_FAILURE_TAGS = {item["id"] for item in FAILURE_TAG_CATALOG}
VALID_WINNERS = ("left", "right", "tie", "both_bad")


def _to_rgb_float(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return np.repeat(a[..., np.newaxis], 3, axis=2)
    if a.ndim == 3 and a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    return a[..., :3]


def _align_pair_shape(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Match channel dimensionality of ``other`` to ``ref``; raise ValueError on HxW mismatch."""
    r = np.asarray(ref, dtype=np.float32)
    o = np.asarray(other, dtype=np.float32)
    if r.shape[:2] != o.shape[:2]:
        raise ValueError(f"图像分辨率不一致：基准 {r.shape[1]}x{r.shape[0]} vs 候选 {o.shape[1]}x{o.shape[0]}")
    if r.ndim == 3 and o.ndim == 2:
        return np.repeat(o[..., np.newaxis], r.shape[2], axis=2)
    if r.ndim == 2 and o.ndim == 3:
        return (0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2]).astype(np.float32)
    return o


def compute_shared_stf_params(source: np.ndarray, *, strong: bool = False) -> dict[str, list[float]]:
    """Compute a single shared STF on the source image so Left, Right, and Source stretch identically."""
    target_bg = 0.34 if strong else 0.22
    shadows_clip = -2.2 if strong else -2.8
    return compute_auto_stf(
        source,
        linked=True,
        target_bg=target_bg,
        shadows_clipping=shadows_clip,
    )


def compute_candidate_metrics(source: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Compute fast objective image metrics on linear float32 data (revealed after unblinding)."""
    src = _to_rgb_float(source)
    cand = _to_rgb_float(_align_pair_shape(source, candidate))
    lum_src = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    lum_cand = 0.2126 * cand[..., 0] + 0.7152 * cand[..., 1] + 0.0722 * cand[..., 2]

    med = float(np.median(lum_cand))
    mad = float(np.median(np.abs(lum_cand - med)))
    sky_sigma = max(1.4826 * mad, 1e-8)

    diff = lum_cand - lum_src
    rms_diff = float(np.sqrt(np.mean(diff * diff)))
    neg_frac = float(np.mean(lum_cand < (float(np.median(lum_src)) - 3.0 * max(1.4826 * float(np.median(np.abs(lum_src - float(np.median(lum_src))))), 1e-6))))

    metrics: dict[str, Any] = {
        "sky_median": round(med, 6),
        "sky_sigma": round(sky_sigma, 6),
        "rms_diff_vs_source": round(rms_diff, 6),
        "dark_undershoot_pct": round(neg_frac * 100.0, 4),
    }
    try:
        _, psf_info = estimate_psf_field_hwc(lum_cand)
        if psf_info and int(psf_info.get("n_stars_used", 0)) >= 1:
            metrics["n_stars"] = int(psf_info["n_stars_used"])
            metrics["median_fwhm_px"] = round(float(psf_info["median_fwhm_px"]), 3)
            metrics["median_ellipticity"] = round(float(psf_info["median_ellipticity"]), 4)
            if "corner_ellipticity" in psf_info:
                metrics["corner_ellipticity"] = round(float(psf_info["corner_ellipticity"]), 4)
    except Exception:
        pass
    return metrics


def render_view_png(
    arr: np.ndarray,
    *,
    stf_params: dict[str, list[float]] | None,
    stretch: str = "shared_stf",
    max_dim: int = 1600,
) -> bytes:
    """Render a float32 image using shared STF or linear scaling into a PNG byte payload."""
    img = np.asarray(arr, dtype=np.float32)
    if stretch != "linear" and stf_params is not None:
        disp = apply_stf_params(img, stf_params)
    else:
        disp = np.clip(img, 0.0, 1.0)
    rgb = _to_rgb_float(disp)
    u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB")
    if max_dim > 0 and max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def render_diff_png(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    gain: float = 8.0,
    max_dim: int = 1600,
) -> bytes:
    """Render a diverging signed residual map ``(A - B) * gain`` (cyan = A > B, amber = B > A)."""
    a = _to_rgb_float(img_a)
    b = _to_rgb_float(_align_pair_shape(img_a, img_b))
    diff = (a - b) * float(np.clip(gain, 0.5, 50.0))
    # Signed luminance for clean diverging palette, preserving RGB chromatic residuals
    lum_d = 0.2126 * diff[..., 0] + 0.7152 * diff[..., 1] + 0.0722 * diff[..., 2]
    pos = np.clip(lum_d, 0.0, 1.0)
    neg = np.clip(-lum_d, 0.0, 1.0)
    # Neutral dark slate center (#161a24) -> cyan (#42d4f4) for A>B, amber (#f59e42) for B>A
    out = np.empty_like(a, dtype=np.float32)
    out[..., 0] = np.clip(0.086 + 0.88 * neg + 0.18 * pos + 0.25 * np.clip(diff[..., 0], -0.5, 0.5), 0.0, 1.0)
    out[..., 1] = np.clip(0.102 + 0.52 * neg + 0.72 * pos + 0.25 * np.clip(diff[..., 1], -0.5, 0.5), 0.0, 1.0)
    out[..., 2] = np.clip(0.141 + 0.14 * neg + 0.84 * pos + 0.25 * np.clip(diff[..., 2], -0.5, 0.5), 0.0, 1.0)

    u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB")
    if max_dim > 0 and max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def compute_rig_hash(rig_meta: dict[str, Any] | None, header: dict[str, Any] | None = None) -> str:
    """Compute a stable rig identifier hash for rig-isolated validation splits & >=3-rig tracking."""
    rm = rig_meta or {}
    hdr = header or {}
    parts = [
        str(rm.get("telescope") or hdr.get("TELESCOP") or "").strip().lower(),
        str(rm.get("camera") or hdr.get("INSTRUME") or "").strip().lower(),
        str(rm.get("filter") or hdr.get("FILTER") or "").strip().lower(),
    ]
    key = "|".join(parts)
    if key == "||":
        return "rig_unspecified"
    return "rig_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


@dataclass
class BlindTestSession:
    """In-memory anonymous A/B comparison session backed by float32 arrays."""

    session_id: str
    created_at: float
    task: str
    source_name: str
    source_header: dict[str, Any]
    source_data: np.ndarray
    candidate_a_label: str
    candidate_a_data: np.ndarray
    candidate_a_meta: dict[str, Any]
    candidate_b_label: str
    candidate_b_data: np.ndarray
    candidate_b_meta: dict[str, Any]
    blind: bool
    swapped: bool  # False => Left=A, Right=B; True => Left=B, Right=A
    stf_shared: dict[str, list[float]]
    stf_strong: dict[str, list[float]]
    rig_meta: dict[str, Any] = field(default_factory=dict)
    metrics_a: dict[str, Any] = field(default_factory=dict)
    metrics_b: dict[str, Any] = field(default_factory=dict)
    vote_record: dict[str, Any] | None = None

    @property
    def left_data(self) -> np.ndarray:
        return self.candidate_b_data if self.swapped else self.candidate_a_data

    @property
    def right_data(self) -> np.ndarray:
        return self.candidate_a_data if self.swapped else self.candidate_b_data

    @property
    def left_label(self) -> str:
        return self.candidate_b_label if self.swapped else self.candidate_a_label

    @property
    def right_label(self) -> str:
        return self.candidate_a_label if self.swapped else self.candidate_b_label

    @property
    def left_key(self) -> str:
        return "candidate_b" if self.swapped else "candidate_a"

    @property
    def right_key(self) -> str:
        return "candidate_a" if self.swapped else "candidate_b"

    def public_summary(self) -> dict[str, Any]:
        h, w = self.source_data.shape[:2]
        channels = int(self.source_data.shape[2]) if self.source_data.ndim == 3 else 1
        unblinded = (not self.blind) or (self.vote_record is not None)
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "task": self.task,
            "source_name": self.source_name,
            "width": int(w),
            "height": int(h),
            "channels": channels,
            "blind": self.blind,
            "unblinded": unblinded,
            "rig_meta": dict(self.rig_meta),
            "failure_tag_catalog": FAILURE_TAG_CATALOG,
            "voted": self.vote_record is not None,
        }
        if unblinded:
            out["reveal"] = {
                "left_label": self.left_label,
                "right_label": self.right_label,
                "left_key": self.left_key,
                "right_key": self.right_key,
                "candidate_a_label": self.candidate_a_label,
                "candidate_b_label": self.candidate_b_label,
                "metrics_left": self.metrics_b if self.swapped else self.metrics_a,
                "metrics_right": self.metrics_a if self.swapped else self.metrics_b,
                "meta_left": self.candidate_b_meta if self.swapped else self.candidate_a_meta,
                "meta_right": self.candidate_a_meta if self.swapped else self.candidate_b_meta,
            }
            if self.vote_record is not None:
                out["vote"] = dict(self.vote_record)
        return out


class BlindTestManager:
    """Manages active blind-test sessions, JSONL vote persistence, and ROI case-pack exports."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        export_dir: Path | None = None,
        max_sessions: int = 12,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_BLINDTEST_DATA_DIR
        self.export_dir = Path(export_dir) if export_dir is not None else DEFAULT_CASE_EXPORT_DIR
        self.max_sessions = max(2, int(max_sessions))
        self._sessions: OrderedDict[str, BlindTestSession] = OrderedDict()

    @property
    def votes_path(self) -> Path:
        return self.data_dir / "votes.jsonl"

    def create_session(
        self,
        *,
        task: str,
        source_name: str,
        source_header: dict[str, Any],
        source_data: np.ndarray,
        candidate_a_label: str,
        candidate_a_data: np.ndarray,
        candidate_a_meta: dict[str, Any] | None,
        candidate_b_label: str,
        candidate_b_data: np.ndarray,
        candidate_b_meta: dict[str, Any] | None,
        blind: bool = True,
        rig_meta: dict[str, Any] | None = None,
        force_swapped: bool | None = None,
    ) -> BlindTestSession:
        src = np.ascontiguousarray(source_data.astype(np.float32, copy=False))
        ca = np.ascontiguousarray(_align_pair_shape(src, candidate_a_data))
        cb = np.ascontiguousarray(_align_pair_shape(src, candidate_b_data))

        swapped = bool(secrets.randbits(1)) if (blind and force_swapped is None) else bool(force_swapped or False)
        stf_shared = compute_shared_stf_params(src, strong=False)
        stf_strong = compute_shared_stf_params(src, strong=True)

        sess = BlindTestSession(
            session_id=f"bt_{uuid.uuid4().hex[:10]}",
            created_at=time.time(),
            task=task,
            source_name=source_name,
            source_header=dict(source_header or {}),
            source_data=src,
            candidate_a_label=candidate_a_label.strip() or "Candidate A",
            candidate_a_data=ca,
            candidate_a_meta=dict(candidate_a_meta or {}),
            candidate_b_label=candidate_b_label.strip() or "Candidate B",
            candidate_b_data=cb,
            candidate_b_meta=dict(candidate_b_meta or {}),
            blind=bool(blind),
            swapped=swapped,
            stf_shared=stf_shared,
            stf_strong=stf_strong,
            rig_meta=dict(rig_meta or {}),
            metrics_a=compute_candidate_metrics(src, ca),
            metrics_b=compute_candidate_metrics(src, cb),
        )
        self._sessions[sess.session_id] = sess
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return sess

    def get_session(self, session_id: str) -> BlindTestSession:
        if session_id not in self._sessions:
            raise KeyError(f"盲测会话不存在或已过期: {session_id}")
        self._sessions.move_to_end(session_id)
        return self._sessions[session_id]

    def record_vote(
        self,
        session_id: str,
        *,
        winner: str,
        failure_tags: list[str] | None = None,
        rois: list[dict[str, Any]] | None = None,
        rig_meta: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        sess = self.get_session(session_id)
        w_norm = winner.strip().lower()
        if w_norm not in VALID_WINNERS:
            raise ValueError(f"无效投票选项 {winner!r}，允许: {VALID_WINNERS}")

        if rig_meta:
            sess.rig_meta = {**sess.rig_meta, **{k: v for k, v in rig_meta.items() if v is not None}}

        clean_tags = sorted({t for t in (failure_tags or []) if t in VALID_FAILURE_TAGS})
        h, w = sess.source_data.shape[:2]
        clean_rois: list[dict[str, Any]] = []
        for idx, r in enumerate(rois or []):
            rx = max(0, min(w - 1, int(round(float(r.get("x", 0))))))
            ry = max(0, min(h - 1, int(round(float(r.get("y", 0))))))
            rw = max(8, min(w - rx, int(round(float(r.get("w", 64))))))
            rh = max(8, min(h - ry, int(round(float(r.get("h", 64))))))
            clean_rois.append({
                "id": f"roi_{idx + 1}",
                "x": rx,
                "y": ry,
                "w": rw,
                "h": rh,
                "label": str(r.get("label") or f"ROI #{idx + 1}")[:80],
            })

        if w_norm == "left":
            winner_label = sess.left_label
            winner_side_key = sess.left_key
        elif w_norm == "right":
            winner_label = sess.right_label
            winner_side_key = sess.right_key
        else:
            winner_label = w_norm
            winner_side_key = w_norm

        rig_hash = compute_rig_hash(sess.rig_meta, sess.source_header)
        record: dict[str, Any] = {
            "vote_id": f"vote_{uuid.uuid4().hex[:10]}",
            "session_id": sess.session_id,
            "timestamp": time.time(),
            "task": sess.task,
            "source_name": sess.source_name,
            "rig_hash": rig_hash,
            "rig_meta": dict(sess.rig_meta),
            "blind": sess.blind,
            "swapped": sess.swapped,
            "winner_side": w_norm,
            "winner_key": winner_side_key,
            "winner_label": winner_label,
            "candidate_a_label": sess.candidate_a_label,
            "candidate_b_label": sess.candidate_b_label,
            "failure_tags": clean_tags,
            "rois": clean_rois,
            "notes": str(notes or "")[:500],
            "metrics_a": sess.metrics_a,
            "metrics_b": sess.metrics_b,
        }
        sess.vote_record = record
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.votes_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def summarize_votes(self) -> dict[str, Any]:
        """Aggregate blind-test win rates & independent-rig failure reproduction counts."""
        records: list[dict[str, Any]] = []
        if self.votes_path.exists():
            for line in self.votes_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue

        model_stats: dict[str, dict[str, int]] = {}
        tag_rigs: dict[str, set[str]] = {}
        tag_counts: dict[str, int] = {}
        both_bad_count = 0
        tie_count = 0
        distinct_rigs: set[str] = set()

        def _ensure_model(lbl: str) -> dict[str, int]:
            return model_stats.setdefault(lbl, {"wins": 0, "losses": 0, "ties": 0, "both_bad": 0, "total": 0})

        for rec in records:
            rig_h = str(rec.get("rig_hash") or "rig_unspecified")
            distinct_rigs.add(rig_h)
            la = str(rec.get("candidate_a_label") or "Candidate A")
            lb = str(rec.get("candidate_b_label") or "Candidate B")
            sa = _ensure_model(la)
            sb = _ensure_model(lb)
            sa["total"] += 1
            sb["total"] += 1

            wk = str(rec.get("winner_key") or "")
            if wk == "candidate_a":
                sa["wins"] += 1
                sb["losses"] += 1
            elif wk == "candidate_b":
                sb["wins"] += 1
                sa["losses"] += 1
            elif wk == "tie":
                sa["ties"] += 1
                sb["ties"] += 1
                tie_count += 1
            elif wk == "both_bad":
                sa["both_bad"] += 1
                sb["both_bad"] += 1
                both_bad_count += 1

            for tag in rec.get("failure_tags") or []:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
                tag_rigs.setdefault(tag, set()).add(rig_h)

        leaderboard = []
        for lbl, st in sorted(model_stats.items(), key=lambda kv: (-kv[1]["wins"], -kv[1]["total"], kv[0])):
            tot = max(st["total"], 1)
            leaderboard.append({
                "label": lbl,
                **st,
                "win_rate_pct": round(100.0 * st["wins"] / tot, 1),
            })

        failure_breakdown = []
        retrain_ready_tags = []
        for tag, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            rigs = sorted(tag_rigs.get(tag, set()))
            n_named_rigs = len([r for r in rigs if r != "rig_unspecified"])
            retrain_ready = n_named_rigs >= 3
            if retrain_ready:
                retrain_ready_tags.append(tag)
            failure_breakdown.append({
                "tag": tag,
                "count": cnt,
                "independent_rigs": n_named_rigs,
                "total_rig_buckets": len(rigs),
                "retrain_gate_met": retrain_ready,
            })

        return {
            "total_votes": len(records),
            "distinct_rigs": len([r for r in distinct_rigs if r != "rig_unspecified"]),
            "tie_count": tie_count,
            "both_bad_count": both_bad_count,
            "leaderboard": leaderboard,
            "failure_breakdown": failure_breakdown,
            "retrain_ready_tags": retrain_ready_tags,
            "retrain_threshold_rigs": 3,
        }

    def export_case_pack(
        self,
        session_id: str,
        *,
        user_consent: bool,
        rois: list[dict[str, Any]] | None = None,
        include_full_frames: bool = False,
        context_pad_px: int = 64,
    ) -> dict[str, Any]:
        """Export an explicit user-authorized failure-ROI case pack (.zip) for offline diagnosis/training."""
        if not user_consent:
            raise ValueError("必须由用户明确勾选授权（user_consent=True）才能导出失败案例包")

        sess = self.get_session(session_id)
        h, w = sess.source_data.shape[:2]
        use_rois = list(rois or (sess.vote_record.get("rois") if sess.vote_record else []) or [])
        if not use_rois:
            # Default to a centered 512x512 ROI when no box was drawn
            cw, ch = min(w, 512), min(h, 512)
            use_rois = [{"id": "roi_center", "x": (w - cw) // 2, "y": (h - ch) // 2, "w": cw, "h": ch, "label": "Center ROI"}]

        case_id = f"case_{time.strftime('%Y%m%d_%H%M%S')}_{sess.session_id}"
        self.export_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.export_dir / f"{case_id}.zip"

        rig_hash = compute_rig_hash(sess.rig_meta, sess.source_header)
        manifest: dict[str, Any] = {
            "schema_version": "astrolab-blindtest-case-v1",
            "case_id": case_id,
            "exported_at": time.time(),
            "user_consent": True,
            "session_id": sess.session_id,
            "task": sess.task,
            "source_name": sess.source_name,
            "image_shape": [int(d) for d in sess.source_data.shape],
            "rig_hash": rig_hash,
            "rig_meta": dict(sess.rig_meta),
            "candidate_a": {
                "label": sess.candidate_a_label,
                "meta": sess.candidate_a_meta,
                "metrics": sess.metrics_a,
            },
            "candidate_b": {
                "label": sess.candidate_b_label,
                "meta": sess.candidate_b_meta,
                "metrics": sess.metrics_b,
            },
            "vote": sess.vote_record,
            "rois": [],
            "include_full_frames": bool(include_full_frames),
        }

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, r in enumerate(use_rois):
                rx = max(0, min(w - 1, int(round(float(r.get("x", 0))))))
                ry = max(0, min(h - 1, int(round(float(r.get("y", 0))))))
                rw = max(8, min(w - rx, int(round(float(r.get("w", 64))))))
                rh = max(8, min(h - ry, int(round(float(r.get("h", 64))))))
                x0 = max(0, rx - context_pad_px)
                y0 = max(0, ry - context_pad_px)
                x1 = min(w, rx + rw + context_pad_px)
                y1 = min(h, ry + rh + context_pad_px)
                roi_id = str(r.get("id") or f"roi_{idx + 1}")
                manifest["rois"].append({
                    "id": roi_id,
                    "label": str(r.get("label") or roi_id),
                    "box_xywh": [rx, ry, rw, rh],
                    "crop_with_context_xyxy": [x0, y0, x1, y1],
                })

                src_crop = sess.source_data[y0:y1, x0:x1]
                ca_crop = sess.candidate_a_data[y0:y1, x0:x1]
                cb_crop = sess.candidate_b_data[y0:y1, x0:x1]
                zf.writestr(f"{roi_id}_source.fits", export_image_bytes(src_crop, sess.source_header, fmt="fits")[0])
                zf.writestr(f"{roi_id}_candidate_a.fits", export_image_bytes(ca_crop, sess.source_header, fmt="fits")[0])
                zf.writestr(f"{roi_id}_candidate_b.fits", export_image_bytes(cb_crop, sess.source_header, fmt="fits")[0])

                # Build 4-panel visual strip: Source | Cand A | Cand B | Diff(A-B)
                p_src = Image.open(io.BytesIO(render_view_png(src_crop, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                p_ca = Image.open(io.BytesIO(render_view_png(ca_crop, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                p_cb = Image.open(io.BytesIO(render_view_png(cb_crop, stf_params=sess.stf_shared, stretch="shared_stf", max_dim=512)))
                p_df = Image.open(io.BytesIO(render_diff_png(ca_crop, cb_crop, gain=8.0, max_dim=512)))
                tw, th = p_src.size
                strip = Image.new("RGB", (tw * 4, th + 24), (16, 20, 28))
                draw = ImageDraw.Draw(strip)
                for col_i, (im, title) in enumerate([
                    (p_src, "Source"),
                    (p_ca, f"A: {sess.candidate_a_label[:26]}"),
                    (p_cb, f"B: {sess.candidate_b_label[:26]}"),
                    (p_df, "Diff (A-B) x8"),
                ]):
                    strip.paste(im, (col_i * tw, 24))
                    draw.text((col_i * tw + 6, 6), title, fill=(224, 232, 244))
                sbuf = io.BytesIO()
                strip.save(sbuf, format="PNG")
                zf.writestr(f"{roi_id}_comparison_strip.png", sbuf.getvalue())

            if include_full_frames:
                zf.writestr("full_source.fits", export_image_bytes(sess.source_data, sess.source_header, fmt="fits")[0])
                zf.writestr("full_candidate_a.fits", export_image_bytes(sess.candidate_a_data, sess.source_header, fmt="fits")[0])
                zf.writestr("full_candidate_b.fits", export_image_bytes(sess.candidate_b_data, sess.source_header, fmt="fits")[0])

            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

        return {
            "case_id": case_id,
            "zip_path": str(zip_path),
            "size_bytes": int(zip_path.stat().st_size),
            "n_rois": len(manifest["rois"]),
            "rig_hash": rig_hash,
            "download_url": f"/api/ai/blindtest/case/{case_id}/download",
        }


blindtest_manager = BlindTestManager()
