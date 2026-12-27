# AstroLab reference for `backend/engine/image_wcs.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/image_wcs.py)

## `_is_active_lookup_card`

```python
def _is_active_lookup_card(key: str, value: Any, *, has_aux_hdu: bool = True) -> bool
```

> Return True only when a FITS card represents an active physical distortion lookup matching Astropy's exact rules (excl. D2IMEXT='N/A', quoted string AXISCORR='1', single-HDU AXISCORR, and synthetic _WCS_AUX_HDU_HASH; incl. integer/float/logical AXISCORR in {1, 2, True}) (R30-P0-02..R33-P0-02).

[Source](../../../../../backend/engine/image_wcs.py#L23-L30)

## `_parse_fits_float`

```python
def _parse_fits_float(value: Any) -> float
```

> Parse FITS numeric scalar supporting Fortran 'D'/'d' exponent notation (e.g. '3.25D+01').

[Source](../../../../../backend/engine/image_wcs.py#L33-L37)

## `image_wcs`

```python
def image_wcs(header: Mapping[str, Any] | None) -> dict[str, Any]
```

[Source](../../../../../backend/engine/image_wcs.py#L40-L46)

## `replace_image_wcs`

```python
def replace_image_wcs(header: Mapping[str, Any] | None, wcs: Mapping[str, Any]) -> dict[str, Any]
```

[Source](../../../../../backend/engine/image_wcs.py#L49-L53)

## `fits_wcs_card_value`

```python
def fits_wcs_card_value(key: str, value: Any) -> Any
```

> Restore FITS numeric card types after text-based solving or header editing without crashing on free-text cards (R22-P1-04).

[Source](../../../../../backend/engine/image_wcs.py#L56-L66)

## `transform_image_wcs`

```python
def transform_image_wcs( wcs: dict[str, Any], before: tuple[int, ...], after: tuple[int, ...], meta: dict[str, Any] | None = None, masked: bool = False, ) -> dict[str, Any]
```

> Apply the output-to-input pixel transform, or discard an unrepresentable mapping.

[Source](../../../../../backend/engine/image_wcs.py#L69-L141) · [Call site in test_delivery_regressions.py](../../../../../backend/tests/test_delivery_regressions.py#L153)
