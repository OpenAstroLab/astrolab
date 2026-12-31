"""Privacy, PII, local-path, email, and FITS-header sanitization for AstroLab blind-test exports."""

from __future__ import annotations

import re
from typing import Any
import unicodedata
import urllib.parse

# Strict scientific allowlist for shareable anonymized FITS headers (fail-closed privacy:
# all unknown/site/observer/GPS/email/path cards are excluded by default) (R18-P1-03)
_SAFE_SHAREABLE_FITS_KEYS = frozenset({
    # Structural & pixel format
    "SIMPLE", "BITPIX", "NAXIS", "EXTEND", "BUNIT", "BZERO", "BSCALE", "DATAMIN", "DATAMAX",
    "FORMAT", "SAMPLEFMT", "RAW_MODE", "BAYERPAT", "XBAYROFF", "YBAYROFF", "ROWORDER", "COLORTYP", "DEBAYER",
    # Target & observation timing
    "OBJECT", "OBJCTRA", "OBJCTDEC", "RA", "DEC", "OBJCTALT", "OBJCTAZ", "AIRMASS",
    "DATE-OBS", "MJD-OBS", "JD-OBS", "JD", "HJD", "BJD", "EPOCH",
    "EXPTIME", "EXPOSURE", "EXP", "TOTEXP", "LIVETIME", "STACKCNT", "NCOMBINE",
    "IMAGETYP", "FRAMETYP", "OBSMODE", "OBSTYPE",
    # Optics, filter & camera rig class (non-identifying)
    "TELESCOP", "INSTRUME", "CAMERA", "DETECTOR", "LENS", "FILTER", "FILTERS",
    "FOCALLEN", "FOCAL35", "FOCRATIO", "FOCALRAT", "APTDIA", "APERTURE",
    "XPIXSZ", "YPIXSZ", "PIXSIZE1", "PIXSIZE2", "XBINNING", "YBINNING", "BINNING",
    "GAIN", "EGAIN", "OFFSET", "ISOSPEED", "ISO", "READNOIS", "CCD-TEMP", "SET-TEMP", "TEMPERAT",
    "CAMWB", "EXPSHUT", "EXIF_SCALE", "MAKE", "MODEL",
    # Photometry & blind-test metadata
    "PEDESTAL", "SKYBG", "FWHM", "HFR", "ECCENT", "SNR", "CALSTAT",
    "SPCC_R", "SPCC_G", "SPCC_B", "SPCC_BG", "SPFC_R", "SPFC_G", "SPFC_B", "SPFC_BG",
    "ASTROLAB", "BLIND_ID", "CASE_ID", "WCS_MIS", "ROI_X", "ROI_Y", "ROI_W", "ROI_H",
})
_NAXIS_NUM_RE = re.compile(r"^NAXIS[1-9]\d*$")
# Strict standard celestial WCS allowlist (no arbitrary dotted DP1.*/DQ1.* lookup suffixes) (R20-P1-04)
_SAFE_WCS_KEY_RE = re.compile(
    r"^(?:"
    r"(?:WCSAXES|WCSNAME|CTYPE\d+|CUNIT\d+|CRPIX\d+|CRVAL\d+|CDELT\d+|CROTA\d+|"
    r"(?:CD|PC|PV|PS)\d+_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX)[A-Z]?"
    r"|(?:A|B|AP|BP)_(?:ORDER|DMAX|\d+_\d+)"
    r"|PIXSCALE|FOV_ARCM"
    r")$"
)
_UNI_DOMAIN_CHAR = r"(?:[A-Za-z0-9-]|[^\x00-\x7f\s\W_]|[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f])"
_UNI_WORD_CHAR = r"(?:[A-Za-z0-9]|[^\x00-\x7f\s\W_]|[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f])"
_DOMAIN_AND_TLD_RE = (
    r"(?:"
    + _UNI_DOMAIN_CHAR + r"+(?:\." + _UNI_DOMAIN_CHAR + r"+)*\."
    + r"(?:"
    + r"[Xx][Nn]--[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?![A-Za-z0-9-])"
    + r"|[A-Za-z]{2,}(?![A-Za-z0-9])"
    + r"|[^\x00-\x7f\s\W_]{2,}(?![A-Za-z0-9-])"
    + r")"
    + r"|\[(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[Ii][Pp][Vv]6:[0-9A-Fa-f:.]+)\]"
    + r")"
)
_QUOTED_EMAIL_RE = re.compile(r'"(?:[^"\\\r\n]|\\.){1,128}"@' + _DOMAIN_AND_TLD_RE)
_EMAIL_ATEXT_NOQ = r"[A-Za-z0-9.!#$%&*+=?^_`{|}~-]"
_EMAIL_ATEXT_ALL = r"[A-Za-z0-9.!#$%&'*+=?^_`{|}~-]"
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9.!#$%&*+=?^_`{|}~-])"
    + _EMAIL_ATEXT_NOQ + _EMAIL_ATEXT_ALL + r"*@" + _DOMAIN_AND_TLD_RE
)
_UNI_LOCAL_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[^\s@<>\"'()\[\]{},;:!?。，；：！？]+@" + _DOMAIN_AND_TLD_RE
)
_PCT_TOKEN_RE = re.compile(r"[^\s'\"<>()\[\]{}&=;]*%[0-9A-Fa-f]{2}[^\s'\"<>()\[\]{}&=;]*")


def _has_email(val: str) -> bool:
    if "@" not in val:
        return False
    if _QUOTED_EMAIL_RE.search(val) or _EMAIL_RE.search(val) or _UNI_LOCAL_EMAIL_RE.search(val):
        return True
    nfc = unicodedata.normalize("NFC", val)
    if nfc != val:
        return bool(_QUOTED_EMAIL_RE.search(nfc) or _EMAIL_RE.search(nfc) or _UNI_LOCAL_EMAIL_RE.search(nfc))
    return False


def _redact_emails(val: str) -> str:
    if "@" not in val:
        return val
    out = unicodedata.normalize("NFC", val) if any(unicodedata.combining(ch) for ch in val) else val
    out = _QUOTED_EMAIL_RE.sub("[redacted]", out)
    if "@" in out:
        out = _EMAIL_RE.sub("[redacted]", out)
    if "@" in out:
        out = _UNI_LOCAL_EMAIL_RE.sub("[redacted]", out)
    return out


def _is_safe_shareable_fits_key(ku: str) -> bool:
    """Return True only for exact standard scientific/optical/exposure/WCS FITS keywords safe for anonymous export."""
    if ku in _SAFE_SHAREABLE_FITS_KEYS:
        return True
    if _SAFE_WCS_KEY_RE.fullmatch(ku) or _NAXIS_NUM_RE.fullmatch(ku):
        return True
    return False


_FILE_EXT_PAT = (
    r"\.(?:fits|fit|fts|xisf|astrolab|tiff|tif|png|jpg|jpeg|webp|bmp|heic|svg|json|csv|tsv|txt|zip|tar|gz|7z|onnx"
    r"|raw|dng|arw|srf|sr2|nef|nrw|cr2|cr3|crw|orf|rw2|rwl|pef|srw|raf|3fr|fff|iiq|erf|mrw|dcr|kdc|mef|mos|x3f|gpr"
    r"|ser|wcs|npy|npz|h5|hdf5|pt|pth|ckpt|safetensors"
    r"|py|js|md|log|pdf|xml|yaml|yml|toml|ini|cfg|db|sqlite|html|htm|bin|dat)"
)
_PATH_WORD_RE = r"[^\s/\\'\"<>|\r\n]+(?:'[^\s/\\'\"<>|\r\n]+)*"
_DIR_SINGLE_SEG_RE = r"[^\s/\\\"<>|\r\n]+[/\\]+"
_DIR_WORD_ANY_RE = r"'?[^\s/\\'\"<>|\r\n]+(?:'[^\s/\\'\"<>|\r\n]*)*"
_FIRST_DIR_SEG_RE = (
    r"(?:" + _DIR_SINGLE_SEG_RE
    + r"|" + _DIR_WORD_ANY_RE + r"(?:[ \t\u00a0\u3000]+" + _DIR_WORD_ANY_RE + r"){1,12}[/\\]+)"
)
_CONT_DIR_FIRST_WORD_RE = (
    r"(?:(?!" + _DIR_WORD_ANY_RE + _FILE_EXT_PAT + r"'?[ \t\u00a0\u3000]+(?:and|or|vs|with|to|from|in|on|at|for|by)\b)"
    + _DIR_WORD_ANY_RE + r")"
)
_DIR_SEG_RE = (
    r"(?:" + _DIR_SINGLE_SEG_RE
    + r"|" + _CONT_DIR_FIRST_WORD_RE + r"(?:[ \t\u00a0\u3000]+" + _DIR_WORD_ANY_RE + r"){1,12}[/\\]+)"
)
_LAST_SEG_RE = _PATH_WORD_RE
_KNOWN_ROOT_SEG_RE = r"(?:Users|home|Volumes|mnt|media|private|var|tmp|opt|srv|etc|root|Library|Applications|Desktop|Documents|Downloads|data|work|scratch|projects?|storage|datasets?|backup|archive|shared|exports?)"
_CLI_OR_DELIM_LB = r"(?:(?<![A-Za-z0-9_.\u4e00-\u9fff/])|(?<=-[A-Za-z]))"
_ANGLE_FILE_URI_RE = re.compile(r"<(file:/+[^<>\r\n]+)>", re.IGNORECASE)
_DQUOTED_FILE_URI_RE = re.compile(r'"(file:/+[^"\r\n]+)"', re.IGNORECASE)
_SQUOTED_FILE_URI_RE = re.compile(
    r"'(file:/+(?:[^'\r\n]|'(?=[\w/\\])|'(?=[ \t]+[^'/\r\n]*[^\s'/\r\n][/\\]))+)'",
    re.IGNORECASE,
)
_FILE_URI_RE = re.compile(r"file:/+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_WIN_PATH_RE = re.compile(_CLI_OR_DELIM_LB + r"[A-Za-z]:[\\/]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_UNC_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:\\\\|//)[A-Za-z0-9._-]+[/\\]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_TILDE_PATH_RE = re.compile(_CLI_OR_DELIM_LB + r"~[/\\]+(?:" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*)?" + _LAST_SEG_RE, re.IGNORECASE)
_POSIX_PATH_RE = re.compile(
    r"(?:"
    + _CLI_OR_DELIM_LB + r"/+" + _FIRST_DIR_SEG_RE + r"(?:" + _DIR_SEG_RE + r")*" + _LAST_SEG_RE
    + r"|" + _CLI_OR_DELIM_LB + r"/+" + _KNOWN_ROOT_SEG_RE + r"\b(?:" + _PATH_WORD_RE + r")?"
    r")",
    re.IGNORECASE,
)
_REL_EXT_RE = re.compile(r"\.(?:[A-Za-z][A-Za-z0-9]{1,10}|[0-9]{1,2}[A-Za-z][A-Za-z0-9]{0,8})\b")
_REL_HARD_STOP_CHARS = frozenset('"<>\r\n')


def _find_relative_file_path_spans(text: str) -> list[tuple[int, int, int]]:
    """Return non-overlapping (start, last_slash, end) spans for relative multi-segment file paths in strictly O(N) time."""
    if (text.count("/") + text.count("\\")) < 2 or "." not in text:
        return []
    spans: list[tuple[int, int, int]] = []
    min_bound = 0
    for m in _REL_EXT_RE.finditer(text):
        ext_start, ext_end = m.start(), m.end()
        if ext_start < min_bound:
            continue
        if ext_end < len(text) and text[ext_end] in "/\\":
            continue
        limit = max(min_bound, ext_start - 512)
        i = ext_start - 1
        last_slash = -1
        slashes: list[int] = []
        paren_depth = 0
        brack_depth = 0
        cur_seg_words = 0
        word_buf: list[str] = []
        best_start = -1
        while i >= limit:
            ch = text[i]
            if ch in _REL_HARD_STOP_CHARS:
                break
            if ch == ")":
                paren_depth += 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "(":
                if paren_depth == 0:
                    break
                paren_depth -= 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "]":
                brack_depth += 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch == "[":
                if brack_depth == 0:
                    break
                brack_depth -= 1
                word_buf.append(ch)
                i -= 1
                continue
            if ch in ":;":
                if ch == ":" and i + 1 < ext_start and text[i + 1] in "/\\":
                    break
                is_iso_digit = ch == ":" and i > 0 and i + 1 < ext_start and text[i - 1].isdigit() and text[i + 1].isdigit()
                if len(slashes) >= 2 and not is_iso_digit:
                    j = i - 1
                    has_parent_sep = False
                    while j >= limit and text[j] not in " \t\u00a0\u3000\"<>\r\n":
                        if text[j] in "/\\":
                            has_parent_sep = True
                            break
                        j -= 1
                    if not has_parent_sep:
                        break
                word_buf.append(ch)
                i -= 1
                continue
            if ch in "/\\":
                if paren_depth != 0 or brack_depth != 0:
                    break
                run_start = i
                while run_start > limit and text[run_start - 1] == ch:
                    run_start -= 1
                if run_start < i:
                    if run_start == 0 or text[run_start - 1] in ' \t\u00a0\u3000:\'"([<;':
                        break
                if last_slash == -1:
                    if i + 1 >= ext_start:
                        break
                    last_slash = i
                slashes.append(run_start)
                cur_seg_words = 0
                word_buf.clear()
                i = run_start - 1
                continue
            if ch in " \t\u00a0\u3000":
                if paren_depth != 0 or brack_depth != 0:
                    word_buf.append(ch)
                    i -= 1
                    continue
                word_str = "".join(reversed(word_buf)).strip(",'")
                if slashes:
                    if len(slashes) >= 2 and cur_seg_words == 0 and word_str:
                        cand = i + 1
                        while cand < slashes[-1] and text[cand] in "'\"([":
                            cand += 1
                        if cand < slashes[-1]:
                            best_start = cand
                    if cur_seg_words >= 12:
                        break
                    cur_seg_words += 1
                    word_buf.clear()
                    i -= 1
                    continue
                if cur_seg_words >= 12:
                    break
                cur_seg_words += 1
                word_buf.clear()
                i -= 1
                continue
            word_buf.append(ch)
            i -= 1

        if len(slashes) >= 2 and last_slash != -1 and paren_depth == 0 and brack_depth == 0:
            if cur_seg_words == 0 and word_buf:
                cand = i + 1
                while cand < slashes[-1] and text[cand] in "'\"([":
                    cand += 1
                if cand < slashes[-1]:
                    best_start = cand
            if best_start != -1 and best_start < slashes[-1]:
                if best_start == 0 or text[best_start - 1] not in "/\\":
                    spans.append((best_start, last_slash, ext_end))
                    min_bound = ext_end
    return spans


def _has_relative_file_path(text: str) -> bool:
    return bool(_find_relative_file_path_spans(text))


def _scrub_relative_file_paths(text: str) -> str:
    spans = _find_relative_file_path_spans(text)
    if not spans:
        return text
    out: list[str] = []
    pos = 0
    for start, last_slash, end in spans:
        out.append(text[pos:start])
        out.append(text[last_slash + 1 : end])
        pos = end
    out.append(text[pos:])
    return "".join(out)


_POSIX_NESTED_PATH_RE = re.compile(
    r"(?:"
    + r"(?<![A-Za-z0-9./])/+" + _KNOWN_ROOT_SEG_RE + r"[/\\]+(?:" + _DIR_SEG_RE + r")*" + _LAST_SEG_RE
    + r"|(?<![A-Za-z0-9./])/+(?:[^\s/\\'\"<>|\r\n:]+/){2,}" + _LAST_SEG_RE
    + r")",
    re.IGNORECASE,
)
_HTTP_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_SAFE_SLASH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_/])(?:[Ff]/\d+(?:\.\d+)?|\d{4}/\d{1,2}/\d{1,2})\b"
)
_URL_KNOWN_ROOT_RE = re.compile(
    r"(?:^|/)" + _KNOWN_ROOT_SEG_RE + r"(?:/|$)|[A-Za-z]:[\\/]|file:/+|~[/\\]",
    re.IGNORECASE,
)


def _unquote_twice(val: str) -> str:
    cur = val
    for _ in range(2):
        if "%" not in cur:
            break
        nxt = urllib.parse.unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _looks_like_local_path_no_http(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    if bool(re.match(r"^file:/+", s, re.IGNORECASE)):
        return True
    if s.startswith(("/", "~/", "~\\", "\\\\", "//")) or bool(re.match(r"^[A-Za-z]:[\\/]", s)):
        return True
    if "\\" in s and len(s) >= 3:
        return True
    masked = _SAFE_SLASH_TOKEN_RE.sub("__SAFE__", s)
    return any(
        rx.search(masked)
        for rx in (
            _ANGLE_FILE_URI_RE,
            _DQUOTED_FILE_URI_RE,
            _SQUOTED_FILE_URI_RE,
            _FILE_URI_RE,
            _WIN_PATH_RE,
            _UNC_PATH_RE,
            _TILDE_PATH_RE,
            _POSIX_PATH_RE,
            _POSIX_NESTED_PATH_RE,
        )
    ) or _has_relative_file_path(masked)


def _url_has_sensitive_payload(url: str) -> bool:
    """Return True when an HTTP/HTTPS URL embeds credentials, emails, or local filesystem paths."""
    dec_full = _unquote_twice(url)
    if _has_email(url) or _has_email(dec_full):
        return True
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return True
    if "@" in _unquote_twice(parsed.netloc):
        return True
    if _URL_KNOWN_ROOT_RE.search(_unquote_twice(parsed.path)):
        return True
    if parsed.query:
        for part in parsed.query.split("&"):
            _, sep, qv = part.partition("=")
            target = _unquote_twice(qv if sep else part)
            if _has_email(target) or _looks_like_local_path_no_http(target):
                return True
    if parsed.fragment:
        frag_dec = _unquote_twice(parsed.fragment)
        if _has_email(frag_dec) or _looks_like_local_path_no_http(frag_dec):
            return True
    return False


def _scrub_http_url(url: str) -> str:
    """Scrub embedded emails, userinfo, and local filesystem paths inside HTTP/HTTPS URL components."""
    if not _url_has_sensitive_payload(url):
        return url
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "[redacted]"
    netloc = parsed.netloc
    dec_netloc = _unquote_twice(netloc)
    if "@" in dec_netloc:
        _, host_part = dec_netloc.rsplit("@", 1)
        netloc = f"[redacted]@{host_part}" if host_part else "[redacted]"
    path = parsed.path
    dec_path = _unquote_twice(path)
    if _has_email(dec_path) or _URL_KNOWN_ROOT_RE.search(dec_path):
        scrubbed_p = _scrub_embedded_paths(dec_path)
        path = scrubbed_p if scrubbed_p.startswith("/") else f"/{scrubbed_p}"
    query = parsed.query
    if query:
        new_parts: list[str] = []
        for part in query.split("&"):
            if "=" in part:
                qk, qv = part.split("=", 1)
                qk_dec = _unquote_twice(qk)
                if _has_email(qk_dec):
                    qk = _redact_emails(qk_dec)
                qv_dec = _unquote_twice(qv)
                if _has_email(qv_dec) or _looks_like_local_path_no_http(qv_dec):
                    qv = _scrub_embedded_paths(qv_dec)
                new_parts.append(f"{qk}={qv}")
            else:
                p_dec = _unquote_twice(part)
                if _has_email(p_dec) or _looks_like_local_path_no_http(p_dec):
                    part = _scrub_embedded_paths(p_dec)
                new_parts.append(part)
        query = "&".join(new_parts)
    fragment = parsed.fragment
    if fragment:
        frag_dec = _unquote_twice(fragment)
        if _has_email(frag_dec) or _looks_like_local_path_no_http(frag_dec):
            fragment = _scrub_embedded_paths(frag_dec)
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, query, fragment))


def _scrub_pct_tokens(val: str) -> str:
    """Scrub percent-encoded emails or encoded local paths outside URLs."""
    if "%" not in val:
        return val

    def _repl(match: re.Match[str]) -> str:
        raw_tok = match.group(0)
        dec = _unquote_twice(raw_tok)
        if dec == raw_tok:
            return raw_tok
        if _has_email(dec):
            return _redact_emails(dec)
        if _looks_like_local_path_no_http(dec):
            return _scrub_embedded_paths(dec)
        return raw_tok

    return _PCT_TOKEN_RE.sub(_repl, val)


def _looks_like_local_path(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    if bool(re.match(r"^file:/+", s, re.IGNORECASE)):
        return True
    if s.startswith(("/", "~/", "~\\", "\\\\", "//")) or bool(re.match(r"^[A-Za-z]:[\\/]", s)):
        return True
    if "\\" in s and len(s) >= 3:
        return True
    if _has_email(s):
        return True
    if "%" in s:
        dec = _unquote_twice(s)
        if _has_email(dec) or _looks_like_local_path_no_http(_HTTP_URL_RE.sub("", dec)):
            return True
    for m in _HTTP_URL_RE.finditer(s):
        if _url_has_sensitive_payload(m.group(0)):
            return True
    masked = _SAFE_SLASH_TOKEN_RE.sub("__SAFE__", _HTTP_URL_RE.sub("", s))
    return any(
        rx.search(masked)
        for rx in (
            _ANGLE_FILE_URI_RE,
            _DQUOTED_FILE_URI_RE,
            _SQUOTED_FILE_URI_RE,
            _FILE_URI_RE,
            _WIN_PATH_RE,
            _UNC_PATH_RE,
            _TILDE_PATH_RE,
            _POSIX_PATH_RE,
            _POSIX_NESTED_PATH_RE,
        )
    ) or _has_relative_file_path(masked)


def _strip_pii_fits_header(hdr: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only allowlisted scientific/optical/exposure/WCS FITS cards and reject any value containing local paths or emails."""
    raw = dict(hdr or {})
    out: dict[str, Any] = {}
    for k, v in raw.items():
        ku = str(k).strip().upper()
        if not _is_safe_shareable_fits_key(ku):
            continue
        if isinstance(v, str) and _looks_like_local_path(v):
            continue
        if isinstance(v, (list, tuple)):
            kept = [item for item in v if not (isinstance(item, str) and _looks_like_local_path(item))]
            if kept:
                out[k] = kept
            continue
        out[k] = v
    return out


def _basename_from_raw_path(raw_p: str) -> str:
    trail = ""
    while raw_p and raw_p[-1] in ",;)]}":
        ch = raw_p[-1]
        pair = {")": "(", "]": "[", "}": "{"}.get(ch)
        if pair and raw_p.count(pair) >= raw_p.count(ch):
            break
        trail = ch + trail
        raw_p = raw_p[:-1]
    cleaned = re.sub(r"^file:/+", "", raw_p, flags=re.IGNORECASE) if raw_p.lower().startswith("file:/") else raw_p
    parts = [p for p in re.split(r"[/\\]+", cleaned) if p]
    return (parts[-1] if parts else raw_p) + trail


def _safe_basename_cross_platform(val: str) -> str:
    """Strip file:// URIs, POSIX, Windows drive, and UNC path prefixes and emails regardless of host OS."""
    s = val.strip()
    if not s:
        return s
    if (
        (
            bool(re.match(r"^file:/+", s, re.IGNORECASE))
            or s.startswith(("/", "~/", "~\\", "\\\\", "//"))
            or bool(re.match(r"^[A-Za-z]:[\\/]", s))
        )
        and not any(ch in s for ch in "<>\"'@")
        and not any(ch.isspace() for ch in s)
    ):
        return _basename_from_raw_path(s)
    if _looks_like_local_path(s) or "\\" in s:
        return _scrub_embedded_paths(s)
    return _scrub_pct_tokens(_redact_emails(s))


def _scrub_embedded_paths(val: str) -> str:
    """Replace embedded file://, POSIX, Windows, and UNC filesystem paths and emails with safe tokens."""
    if not val or not _looks_like_local_path(val):
        return _scrub_pct_tokens(_redact_emails(val)) if val else val
    s = val.strip()
    if (
        (
            bool(re.match(r"^file:/+", s, re.IGNORECASE))
            or s.startswith(("/", "~/", "~\\", "\\\\", "//"))
            or bool(re.match(r"^[A-Za-z]:[\\/]", s))
        )
        and not any(ch in s for ch in "<>\"'@%")
        and not any(ch.isspace() for ch in s)
    ):
        return _basename_from_raw_path(s)

    protected: list[str] = []

    def _save_url_token(match: re.Match[str]) -> str:
        protected.append(_scrub_http_url(match.group(0)))
        return f"__ASTROLAB_SAFE_TOK_{len(protected) - 1}__"

    def _save_token(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__ASTROLAB_SAFE_TOK_{len(protected) - 1}__"

    cleaned = _HTTP_URL_RE.sub(_save_url_token, val)
    cleaned = _SAFE_SLASH_TOKEN_RE.sub(_save_token, cleaned)
    cleaned = _ANGLE_FILE_URI_RE.sub(lambda m: f"<{_basename_from_raw_path(m.group(1))}>", cleaned)
    cleaned = _DQUOTED_FILE_URI_RE.sub(lambda m: f'"{_basename_from_raw_path(m.group(1))}"', cleaned)
    cleaned = _SQUOTED_FILE_URI_RE.sub(lambda m: f"'{_basename_from_raw_path(m.group(1))}'", cleaned)
    cleaned = _FILE_URI_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _WIN_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _UNC_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _TILDE_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _POSIX_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _scrub_relative_file_paths(cleaned)
    cleaned = _POSIX_NESTED_PATH_RE.sub(lambda m: _basename_from_raw_path(m.group(0)), cleaned)
    cleaned = _redact_emails(cleaned)
    cleaned = _scrub_pct_tokens(cleaned)
    if "\\" in cleaned:
        cleaned = re.sub(
            r"(?:[A-Za-z]:)?(?:" + _PATH_WORD_RE + r"(?:[ \t]+" + _PATH_WORD_RE + r"){0,12})?\\[^\s'\"<>|\r\n]+",
            lambda m: _basename_from_raw_path(m.group(0)),
            cleaned,
        )
    for idx, tok in enumerate(protected):
        cleaned = cleaned.replace(f"__ASTROLAB_SAFE_TOK_{idx}__", tok)
    return cleaned


_SECRET_META_KEYS = frozenset({
    "resolved_model_path", "local_path", "source_path", "onnx_path", "onnx_file", "model_path",
})
_BASENAME_META_KEYS = frozenset({
    "model_name", "filename", "doc_name", "source_name", "label", "name",
    "candidate_a_label", "candidate_b_label",
})


def _sanitize_shareable_value(val: Any, key_hint: str = "") -> Any:
    if isinstance(val, dict):
        return _sanitize_shareable_meta(val)
    if isinstance(val, list):
        return [_sanitize_shareable_value(item) for item in val]
    if isinstance(val, str):
        if key_hint in _BASENAME_META_KEYS:
            return _safe_basename_cross_platform(val)
        return _scrub_embedded_paths(val)
    return val


def _sanitize_shareable_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively strip machine-specific absolute filesystem paths and emails from BOTH keys and values."""
    out: dict[str, Any] = {}
    for k, v in dict(meta or {}).items():
        if k in _SECRET_META_KEYS:
            continue
        k_str = str(k)
        out[_scrub_embedded_paths(k_str)] = _sanitize_shareable_value(v, key_hint=k_str)
    return out


def _validate_rig_meta(rig_meta: dict[str, Any] | None) -> dict[str, str]:
    """Validate rig_meta contains only string (or None) values and scrub paths/emails from keys and values."""
    if rig_meta is None:
        return {}
    if not isinstance(rig_meta, dict):
        raise ValueError("rig_meta 必须为对象字典")
    clean: dict[str, str] = {}
    for k, v in rig_meta.items():
        if not isinstance(k, str):
            raise ValueError("rig_meta 键名必须为字符串")
        clean_k = _scrub_embedded_paths(k)
        if v is None:
            clean[clean_k] = ""
        elif isinstance(v, str):
            clean[clean_k] = _scrub_embedded_paths(v)
        else:
            raise ValueError(f"rig_meta.{k} 必须为字符串，收到 {type(v).__name__}")
    return clean
