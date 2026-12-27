# AstroLab reference for `backend/engine/jobs.py`

[Function index](../../../README.md) · [Source file](../../../../../backend/engine/jobs.py)

## `JobContext.is_cancelled`

```python
def is_cancelled(self) -> bool
```

[Source](../../../../../backend/engine/jobs.py#L33-L34)

## `JobContext.check`

```python
def check(self) -> None
```

> Raise JobCancelledError immediately if cancellation was requested.

[Source](../../../../../backend/engine/jobs.py#L36-L39)

## `JobContext.begin_commit`

```python
def begin_commit(self) -> None
```

> Atomically verify non-cancellation and latch commit phase so cancel() cannot contradict a committed write.

[Source](../../../../../backend/engine/jobs.py#L41-L46)

## `JobContext.report`

```python
def report(self, progress: float, stage: str, detail: str = "") -> None
```

> Check cancellation and push a stage progress event (0.0 .. 1.0).

[Source](../../../../../backend/engine/jobs.py#L48-L51)

## `get_current_job_context`

```python
def get_current_job_context() -> JobContext | None
```

> Return active JobContext if running inside a managed background job thread.

[Source](../../../../../backend/engine/jobs.py#L54-L56)

## `check_cancel`

```python
def check_cancel() -> None
```

> Cooperative cancellation checkpoint usable anywhere in backend/engine.

[Source](../../../../../backend/engine/jobs.py#L59-L63)

## `report_job_progress`

```python
def report_job_progress(progress: float, stage: str, detail: str = "") -> None
```

> Push progress stage if inside a background job; also checks cancellation.

[Source](../../../../../backend/engine/jobs.py#L66-L70)

## `JobRecord.elapsed_ms`

```python
def elapsed_ms(self) -> int
```

[Source](../../../../../backend/engine/jobs.py#L99-L102)

## `JobRecord.snapshot`

```python
def snapshot(self) -> dict[str, Any]
```

[Source](../../../../../backend/engine/jobs.py#L104-L124)

## `JobManager.__init__`

```python
def __init__(self, max_workers: int = 4) -> None
```

[Source](../../../../../backend/engine/jobs.py#L132-L140)

## `JobManager.active_worker_count`

```python
def active_worker_count(self) -> int
```

[Source](../../../../../backend/engine/jobs.py#L142-L144) · [Call site in test_v90.py](../../../../../backend/tests/test_v90.py#L208)

## `JobManager._emit_event`

```python
def _emit_event(self, rec: JobRecord, event_type: str) -> None
```

[Source](../../../../../backend/engine/jobs.py#L146-L151)

## `JobManager._record_stage`

```python
def _record_stage(self, rec: JobRecord, progress: float, stage: str, detail: str = "") -> None
```

[Source](../../../../../backend/engine/jobs.py#L153-L165)

## `JobManager.submit`

```python
def submit( self, kind: str, title: str, fn: Callable[[JobContext], dict[str, Any]], doc_id: str | None = None, ) -> JobRecord
```

[Source](../../../../../backend/engine/jobs.py#L167-L270) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L632) · [Call site in test_openastroai_plugin.py](../../../../../backend/tests/test_openastroai_plugin.py#L703)

## `JobManager.submit._worker`

```python
def _worker() -> None
```

[Source](../../../../../backend/engine/jobs.py#L190-L267)

## `JobManager.submit._worker._begin_commit`

```python
def _begin_commit() -> None
```

[Source](../../../../../backend/engine/jobs.py#L207-L211)

## `JobManager.get`

```python
def get(self, job_id: str) -> JobRecord
```

[Source](../../../../../backend/engine/jobs.py#L272-L277) · [Call site in process_registry_demo.py](../../../../../examples/process_registry_demo.py#L41) · [Call site in test_ai_blindtest.py](../../../../../backend/tests/test_ai_blindtest.py#L53) · [Call site in test_all.py](../../../../../backend/tests/test_all.py#L210)

## `JobManager.list_jobs`

```python
def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]
```

[Source](../../../../../backend/engine/jobs.py#L279-L283)

## `JobManager.cancel`

```python
def cancel(self, job_id: str, wait_timeout_s: float = 1.4) -> dict[str, Any]
```

[Source](../../../../../backend/engine/jobs.py#L285-L318)

## `JobManager.get_artifact`

```python
def get_artifact(self, job_id: str) -> tuple[bytes, str, str]
```

[Source](../../../../../backend/engine/jobs.py#L320-L328)

## `JobManager.stream_sse`

```python
async def stream_sse(self, job_id: str) -> AsyncIterator[str]
```

> Yield Server-Sent Events (SSE) frames from event index 0 through terminal state.

[Source](../../../../../backend/engine/jobs.py#L330-L350)
