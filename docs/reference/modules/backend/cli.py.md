# AstroLab reference for `backend/cli.py`

[Function index](../../README.md) · [Source file](../../../../backend/cli.py)

## `_expand_inputs`

```python
def _expand_inputs(items: list[str]) -> list[Path]
```

> Expand files, directories, and glob patterns into sorted unique image paths.

[Source](../../../../backend/cli.py#L65-L85)

## `_load_file`

```python
def _load_file(path: Path) -> tuple[Any, dict[str, Any]]
```

[Source](../../../../backend/cli.py#L88-L89)

## `_write_new_file`

```python
def _write_new_file(path: Path, raw: bytes) -> None
```

[Source](../../../../backend/cli.py#L92-L99)

## `_resolve_output_path`

```python
def _resolve_output_path(out_path: Path, fmt: str | None = None) -> Path
```

> Resolve output filename extension ahead of conflict preflight.

[Source](../../../../backend/cli.py#L102-L112)

## `_check_output_paths`

```python
def _check_output_paths( outputs: list[tuple[Path, Path]], *, extra_inputs: list[Path] | tuple[Path, ...] = (), allow_overwrite: bool = False, ) -> bool
```

> Reject conflicts for the entire batch before creating any outputs.

[Source](../../../../backend/cli.py#L115-L145)

## `_check_output_paths.comparison_key`

```python
def comparison_key(path: Path) -> str
```

[Source](../../../../backend/cli.py#L122-L126)

## `_save_file`

```python
def _save_file( data: Any, header: dict[str, Any], out_path: Path, fmt: str | None = None, apply_stf: bool = False, linked_stf: bool = True, icc_profile: str = "srgb", *, overwrite: bool = True, ) -> Path
```

[Source](../../../../backend/cli.py#L148-L178)

## `cmd_info`

```python
def cmd_info(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L181-L196)

## `cmd_inspect`

```python
def cmd_inspect(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L199-L233)

## `cmd_stack`

```python
def cmd_stack(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L236-L293)

## `cmd_stack.stage_frames`

```python
def stage_frames(paths: list[Path]) -> list[Path]
```

[Source](../../../../backend/cli.py#L245-L246)

## `_batch_run_steps`

```python
def _batch_run_steps( inputs: list[str], output: str, steps: list[dict[str, Any]], fmt: str | None, ) -> int
```

[Source](../../../../backend/cli.py#L296-L328)

## `cmd_auto`

```python
def cmd_auto(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L331-L336)

## `cmd_process`

```python
def cmd_process(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L339-L345)

## `cmd_convert`

```python
def cmd_convert(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L348-L386)

## `cmd_serve`

```python
def cmd_serve(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L389-L396)

## `cmd_list_ops`

```python
def cmd_list_ops(_: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L399-L405)

## `cmd_run_op`

```python
def cmd_run_op(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L408-L423)

## `cmd_benchmark`

```python
def cmd_benchmark(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L426-L440)

## `cmd_solve`

```python
def cmd_solve(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L443-L467)

## `cmd_mosaic`

```python
def cmd_mosaic(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L470-L489)

## `_parse_xy`

```python
def _parse_xy(raw: str | None) -> tuple[float, float] | None
```

[Source](../../../../backend/cli.py#L492-L498)

## `cmd_hdr`

```python
def cmd_hdr(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L501-L514)

## `cmd_comet`

```python
def cmd_comet(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L517-L536)

## `cmd_deband`

```python
def cmd_deband(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L539-L552)

## `cmd_diagnose`

```python
def cmd_diagnose(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L555-L571)

## `cmd_ai_run`

```python
def cmd_ai_run(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L574-L648)

## `cmd_ai_models`

```python
def cmd_ai_models(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L651-L687)

## `cmd_star_separate`

```python
def cmd_star_separate(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L690-L717)

## `cmd_star_recombine`

```python
def cmd_star_recombine(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L720-L740)

## `cmd_nightscape`

```python
def cmd_nightscape(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L743-L825)

## `cmd_lucky`

```python
def cmd_lucky(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L828-L880)

## `cmd_catalog`

```python
def cmd_catalog(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L883-L905)

## `cmd_accel`

```python
def cmd_accel(_args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L908-L913)

## `cmd_build_app`

```python
def cmd_build_app(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L916-L919)

## `cmd_spfc`

```python
def cmd_spfc(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L922-L938)

## `cmd_mgc`

```python
def cmd_mgc(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L941-L965)

## `cmd_bxt_lite`

```python
def cmd_bxt_lite(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L968-L985)

## `cmd_continuum`

```python
def cmd_continuum(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L988-L1000)

## `cmd_blend`

```python
def cmd_blend(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L1003-L1009)

## `cmd_align`

```python
def cmd_align(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L1012-L1021)

## `cmd_nsg`

```python
def cmd_nsg(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L1024-L1030)

## `cmd_drizzle`

```python
def cmd_drizzle(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L1033-L1045)

## `build_parser`

```python
def build_parser() -> argparse.ArgumentParser
```

[Source](../../../../backend/cli.py#L1048-L1399) · [Call site in test_cli_extensions.py](../../../../backend/tests/test_cli_extensions.py#L47) · [Call site in test_doc_tutorials_ci.py](../../../../backend/tests/test_doc_tutorials_ci.py#L93)

## `_cmd_photometry`

```python
def _cmd_photometry(args: argparse.Namespace) -> int
```

[Source](../../../../backend/cli.py#L1402-L1438)

## `main`

```python
def main(argv: list[str] | None = None) -> int
```

[Source](../../../../backend/cli.py#L1441-L1448) · [Call site in process_registry_demo.py](../../../../examples/process_registry_demo.py#L69)
