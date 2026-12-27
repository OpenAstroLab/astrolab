"""FITS WCS header updates for affine changes in the image pixel grid."""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

import numpy as np

_AXIS = re.compile(
    r"(?:WCSAXES|WCSNAME|CTYPE\d+|CUNIT\d+|CRPIX\d+|CRVAL\d+|CDELT\d+|CROTA\d+|"
    r"(?:CD|PC|PV|PS)\d+_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX)[A-Z]?"
)
_SIP = re.compile(r"(?:A|B|AP|BP)_(?:ORDER|DMAX|\d+_\d+)")
_FLOAT_CARD = re.compile(r"(?:CRPIX\d+|CRVAL\d+|CDELT\d+|CROTA\d+|(?:CD|PC|PV)\d+_\d+|LONPOLE|LATPOLE|EQUINOX)[A-Z]?")
_INT_CARD = re.compile(r"(?:WCSAXES[A-Z]?|(?:A|B|AP|BP)_ORDER)")
_PHYSICAL_LOOKUP = re.compile(r"(?:CPDIS|CQDIS|CPERR|CQERR|D2IMDIS|D2IMERR|DET2IM|DP|DQ|D2IM)\d+(?:\..*)?[A-Z]?")
_LOOKUP = re.compile(r"(?:_WCS_AUX_HDU_HASH|AXISCORR|(?:CPDIS|CQDIS|CPERR|CQERR|D2IMDIS|D2IMERR|DET2IM|DP|DQ|D2IM)\d+(?:\..*)?[A-Z]?)")
_FORTRAN_EXP = re.compile(r"(?<=\d)[Dd](?=[+-]?\d)")


def _is_active_lookup_card(key: str, value: Any, *, has_aux_hdu: bool = True) -> bool:
    """Return True only when a FITS card represents an active physical distortion lookup matching Astropy's exact rules (excl. D2IMEXT='N/A', quoted string AXISCORR='1', single-HDU AXISCORR, and synthetic _WCS_AUX_HDU_HASH; incl. integer/float/logical AXISCORR in {1, 2, True}) (R30-P0-02..R33-P0-02)."""
    ku = str(key).strip().upper()
    if _PHYSICAL_LOOKUP.fullmatch(ku):
        return True
    if ku == "AXISCORR":
        return bool(has_aux_hdu) and isinstance(value, (bool, int, float)) and value in (1, 2)
    return False


def _parse_fits_float(value: Any) -> float:
    """Parse FITS numeric scalar supporting Fortran 'D'/'d' exponent notation (e.g. '3.25D+01')."""
    if isinstance(value, str):
        return float(_FORTRAN_EXP.sub("e", value.strip()))
    return float(value)


def image_wcs(header: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(header, Mapping):
        return {}
    return {
        key: value for key, value in header.items()
        if isinstance(key, str) and (_AXIS.fullmatch(key) or _SIP.fullmatch(key) or _LOOKUP.fullmatch(key) or key in {"PIXSCALE", "FOV_ARCM"})
    }


def replace_image_wcs(header: Mapping[str, Any] | None, wcs: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(header, Mapping):
        return dict(wcs)
    old_wcs = image_wcs(header)
    return {**{key: value for key, value in header.items() if key not in old_wcs}, **wcs}


def fits_wcs_card_value(key: str, value: Any) -> Any:
    """Restore FITS numeric card types after text-based solving or header editing without crashing on free-text cards (R22-P1-04)."""
    if isinstance(value, str):
        try:
            if _INT_CARD.fullmatch(key):
                return int(_parse_fits_float(value))
            if _FLOAT_CARD.fullmatch(key) or _SIP.fullmatch(key) or key == "PIXSCALE":
                return _parse_fits_float(value)
        except (TypeError, ValueError):
            return value
    return value


def transform_image_wcs(
    wcs: dict[str, Any],
    before: tuple[int, ...],
    after: tuple[int, ...],
    meta: dict[str, Any] | None = None,
    masked: bool = False,
) -> dict[str, Any]:
    """Apply the output-to-input pixel transform, or discard an unrepresentable mapping."""
    if not wcs:
        return {}
    mapping = (meta or {}).get("pixel_transform")
    if mapping is None:
        return wcs.copy() if before[:2] == after[:2] and not (meta or {}).get("invalidate_wcs") else {}

    affine = np.asarray(mapping, dtype=float)
    linear, offset = affine[:2, :2], affine[:2, 2]
    translation = np.array_equal(linear, np.eye(2))
    if translation and not np.any(offset) and before[:2] == after[:2]:
        return wcs.copy()
    if masked:
        return {}
    has_aux = "_WCS_AUX_HDU_HASH" in wcs
    if any(_is_active_lookup_card(key, value, has_aux_hdu=has_aux) or "-TAB" in str(value)
           for key, value in wcs.items()):
        return {}
    if not translation and any(_SIP.fullmatch(key) or "-SIP" in str(value)
                               for key, value in wcs.items()):
        return {}

    out = wcs.copy()
    versions = {key[6:] for key in wcs if re.fullmatch(r"(?:CRPIX|CRVAL|CTYPE)[12][A-Z]?", key)}
    if not versions:
        return {}
    try:
        for suffix in versions:
            px, py = f"CRPIX1{suffix}", f"CRPIX2{suffix}"
            origin = np.array([_parse_fits_float(wcs.get(px, 0)), _parse_fits_float(wcs.get(py, 0))])
            out[px], out[py] = (np.linalg.solve(linear, origin - 1 - offset) + 1).tolist()
            if translation:
                continue
            # Additional image axes may be coupled to X/Y. Preserve those headers only for crops.
            if any(re.fullmatch(r"(?:CD|PC)(?:[3-9]\d*_\d+|\d+_[3-9]\d*)" + suffix, key) for key in wcs):
                return {}
            cd_keys = [f"CD{i}_{j}{suffix}" for i in (1, 2) for j in (1, 2)]
            pc_keys = [f"PC{i}_{j}{suffix}" for i in (1, 2) for j in (1, 2)]
            if any(key in wcs for key in cd_keys) and not any(key in wcs for key in pc_keys):
                cd = np.array([_parse_fits_float(wcs.get(key, 0)) for key in cd_keys]).reshape(2, 2)
            else:
                scale = np.array([_parse_fits_float(wcs.get(f"CDELT{i}{suffix}", 1)) for i in (1, 2)])
                pc = np.array([_parse_fits_float(wcs.get(key, default)) for key, default in zip(pc_keys, (1, 0, 0, 1))]).reshape(2, 2)
                if not any(key in wcs for key in pc_keys) and any(f"CROTA{i}{suffix}" in wcs for i in (1, 2)):
                    angle = np.deg2rad(_parse_fits_float(wcs.get(f"CROTA2{suffix}", wcs.get(f"CROTA1{suffix}", 0))))
                    cos, sin = np.cos(angle), np.sin(angle)
                    cd = np.array([[cos, -sin], [sin, cos]]) @ np.diag(scale)
                else:
                    cd = np.diag(scale) @ pc
            for key in (*pc_keys, *(f"{kind}{i}{suffix}" for kind in ("CDELT", "CROTA") for i in (1, 2))):
                out.pop(key, None)
            out.update(zip(cd_keys, (cd @ linear).ravel().tolist()))
        if "PIXSCALE" in wcs:
            try:
                scale = _parse_fits_float(wcs["PIXSCALE"]) * float(np.sqrt(abs(np.linalg.det(linear))))
                out["PIXSCALE"] = scale
                if "FOV_ARCM" in wcs:
                    out["FOV_ARCM"] = f"{after[1] * scale / 60:.2f}x{after[0] * scale / 60:.2f}"
            except (TypeError, ValueError):
                # Free-text PIXSCALE (e.g. "60 arcsec/pix") must NEVER discard a valid celestial WCS transform (R23-P1-05)
                if not translation:
                    out.pop("PIXSCALE", None)
                out.pop("FOV_ARCM", None)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return {}
    return out
