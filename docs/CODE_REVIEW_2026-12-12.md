# Product-level code review — 2026-12-12

## 1. Purpose and constraints

対象: `FESTnoARE/minecraft-fujisawa` / `main`  
レビュー基準コミット: `ad5f798079ac083a525a048a5942cbac63b8bc1c`  
対象: Python backend / generation pipeline / data sources / Bedrock integration / browser UI / launcher / tests / packaging and project configuration.

このレビューは、既存機能・API契約・画面構成・ユーザー操作を維持した内部品質改善を目的とする。UIの再設計、機能削除、APIレスポンス変更は対象外。改善は内部実装、エラー処理、リソース管理、テスト、運用ドキュメントに限定する。

## 2. Executive summary

静的コードレビューで、優先度の高い改善候補を確認した。特にジョブSSEのイベント連番、DEMキャッシュの上限なし、ジョブ履歴の無制限蓄積、バックアップ時のBDS save-hold解除漏れ、非同期ログイン処理内の同期sleepは、安定性・メモリ管理・応答性に直接関係する。

| Priority | Area | Findings |
|---|---|---:|
| P1 | Data integrity / server stability | 2 |
| P1 | Memory / long-running stability | 2 |
| P2 | Async responsiveness / UX | 1 |
| P2 | I/O / storage / concurrency | 6 |
| P3 | Maintainability / validation / test coverage | 5 |

P1は先に修正・回帰テストを行う。P2は関連するP1修正後、領域単位で順次対応する。P3は大規模な挙動変更を避け、小さな変更に分割する。

## 3. Findings

### P1 — Job event sequence is not monotonic after trimming

- Location: `regionmap/app/jobs.py` — `Job.emit()`
- Evidence: event sequence is assigned using `len(self.events)`; when the list exceeds 5,000 entries it is replaced with its last 4,000 entries.
- Impact: after trimming, the next event reuses a sequence number already emitted. A reconnecting SSE client using `after` can receive duplicate events or miss newer events because the cursor no longer represents a monotonic stream position. The server comment says clients resync from summary, but the endpoint does not detect a cursor older than retained history and send an explicit resync signal.
- Recommendation: maintain a dedicated monotonically increasing counter independent of retained list length; keep a bounded deque/ring buffer; detect a stale `after` cursor and send a reset/resync event with the current summary and oldest retained sequence.
- Tests: emit beyond the retention threshold; assert strict monotonicity; reconnect with a cursor older than retained events; verify deterministic resync and no silent gap.
- Compatibility: keep event names and payloads; add only internal cursor correctness and a recovery event if required by the existing client.

### P1 — BDS save-hold can remain active on an exception path

- Location: `regionmap/bds/worlds.py` — `WorldStore._snapshot_files()` / `export()`
- Evidence: for a running active world, `save hold` is issued and subsequent `save query` polling occurs before the method's `try/except` that issues `save resume`. The caller's `export()` can only resume when `_snapshot_files()` returns its `held` flag.
- Impact: if a query/command or an operation between hold and the guarded file walk raises, the BDS save can remain held. This can interfere with ongoing world persistence and create confusing user-visible behavior after an export failure.
- Recommendation: put the entire hold/query/snapshot sequence under one `try/finally`; track whether hold was successfully acquired and always attempt resume in the finally block. Log resume failures without hiding the original exception.
- Tests: inject failures immediately after hold, during save-query polling, during file enumeration, and during zip writing; assert resume is attempted exactly when hold was acquired.
- Compatibility: no export format or UI change.

### P1 — DEM decoded tile cache grows without a bound

- Location: `regionmap/sources/dem.py` — module-level `_tiles`, `TileSet.tile()`
- Evidence: every decoded tile (a 256×256 NumPy float array) is inserted into the process-global dictionary and no eviction or invalidation exists. In contrast, aerial and pavement caches use bounded `OrderedDict` caches.
- Impact: memory use grows with every distinct DEM tile visited during the lifetime of a process. Multiple large jobs and wide geographic coverage can retain substantial decoded arrays even after a job finishes.
- Recommendation: use a bounded LRU cache with a byte-based budget (rather than only an item count), account for `None`/missing tiles, and expose lightweight cache hit/eviction metrics for diagnostics. Keep the on-disk cache as the durable source.
- Tests: load more tiles than the configured budget; assert bounded resident bytes and correct reload results after eviction.
- Compatibility: sampled elevations and generated output must remain byte/value equivalent within existing numeric tolerances.

### P1 — Job registry and job directories have no retention policy

- Location: `regionmap/app/jobs.py` — `JobManager.jobs`, `_load()`, `submit()`, `delete()`
- Evidence: all persisted jobs are loaded into `self.jobs`; each Job retains its full project dictionary and event list; completed jobs remain in the registry and `<data>/jobs` until manually deleted. There is no count/age/size retention policy.
- Impact: memory and disk usage grow over long-term use. Large project payloads and event histories amplify the cost; startup time and `/api/jobs` response size also grow with history.
- Recommendation: introduce conservative configurable internal retention for terminal jobs, with active jobs never eligible; prune by age/count/total bytes at startup and after completion. Preserve resumable failed/interrupted jobs for a longer window and never delete active stage data. If automatic deletion is considered too risky, at minimum bound in-memory event retention and add an explicit disk-usage warning/cleanup path.
- Tests: active-job exclusion, failed/interrupted retention, age/count/size pruning, restart behavior, and cleanup failure recovery.
- Compatibility: preserve job endpoints and status schema; do not silently remove recent or resumable jobs.

### P2 — Invalid dashboard login blocks the async event loop

- Location: `regionmap/app/server.py` — `login()`
- Evidence: the async endpoint calls `time.sleep(0.5)` for an invalid token.
- Impact: synchronous sleep blocks the event loop, delaying unrelated API requests and SSE traffic. Repeated invalid requests can make the dashboard appear frozen.
- Recommendation: replace with `await asyncio.sleep(0.5)` or move throttling to a non-blocking limiter. Keep the same response and delay policy.
- Tests: while an invalid login is waiting, verify a health/API request and an SSE heartbeat can still progress.
- Compatibility: same endpoint, status code, and user-facing message.

### P2 — World list performs a full recursive size scan on every request

- Location: `regionmap/bds/worlds.py` — `WorldStore.list()` / `_dir_size()`
- Evidence: each world listing walks every file under every world to compute `bytes`.
- Impact: large Bedrock LevelDB worlds make a routine list/refresh operation expensive in disk I/O and latency; concurrent list requests repeat the same work.
- Recommendation: cache size with a short TTL and invalidate/update it after import/copy/rename/delete/restore/generation; alternatively calculate asynchronously and return the last known value. Keep the response field unchanged.
- Tests: repeated list calls avoid repeated full walks inside the TTL; mutations invalidate cached values; inaccessible files are handled safely.

### P2 — World import accepts an unusually large request before archive validation

- Location: `regionmap/app/routes_worlds.py` — `import_world()`; `regionmap/bds/worlds.py` — import limits
- Evidence: the HTTP layer streams the upload to a temporary file but permits up to 8 GB before archive validation; archive extraction separately permits up to 20 GB and 200,000 entries.
- Impact: a LAN-accessible authenticated endpoint can consume substantial disk space and time before ZIP metadata, expansion ratio, or free-space checks are applied. Concurrent imports multiply the pressure.
- Recommendation: define one explicit upload budget aligned with supported world sizes; enforce concurrent-import admission control and free-space reserve before accepting the full body; validate compressed size, expanded size, file count, and suspicious compression ratios; always close the UploadFile and remove temporary files.
- Tests: boundary sizes, concurrent uploads, low-disk conditions, malformed archives, high compression ratio, and cancellation.
- Compatibility: retain .mcworld import and its UI flow; tune limits based on real supported-world fixtures before reducing them.

### P2 — Import/restore replacement is not failure-atomic

- Location: `regionmap/bds/worlds.py` — `WorldStore.import_file()` overwrite path; `restore()`
- Evidence: when overwrite is enabled and target exists, the existing target directory is removed before the temporary import directory is moved into place.
- Impact: if the final rename fails (permissions, disk/filesystem error, process termination), the destination world may be absent. Restore creates a backup first, which helps recovery but does not make the operation atomic.
- Recommendation: stage and validate the replacement fully, rename the existing target to a rollback name, atomically promote the staged directory, and restore the old directory if promotion fails. Clean rollback directories on next startup only after validating state.
- Tests: inject failure before and after each rename; assert either old or new complete world remains, never a partially extracted world.
- Compatibility: same import/restore behavior and names.

### P2 — Network downloads are not consistently cancellable or size-bounded

- Location: `regionmap/sources/osm_fetch.py` — `_fetch_cell()`; `regionmap/sources/dem.py` — `TileSet.tile()`; `regionmap/sources/aerial.py` — `download()`
- Evidence: requests are made with long blocking timeouts (up to 300 seconds for Overpass); cancellation is checked between attempts/cells, not while a request is in flight. Response bodies are read into memory without an explicit maximum content length.
- Impact: cancelling a job can leave it apparently running until a network timeout; unexpectedly large or malformed responses can create memory pressure; the user receives delayed feedback.
- Recommendation: use a shared request policy with connect/read timeouts, streamed reads and maximum response bytes; check cancellation between streamed chunks; close responses deterministically; keep retry/backoff and endpoint fallback behavior.
- Tests: slow response cancellation, oversized response, interrupted stream, HTTP 429/5xx, and retry exhaustion.
- Compatibility: same data sources and fallback order.

### P2 — BDS log files have no retention/rotation policy

- Location: `regionmap/bds/manager.py` — `BDSManager._add_line()`
- Evidence: log lines are appended to a daily file; in-memory deque is bounded, but old daily files are not pruned.
- Impact: long-running servers can accumulate log files indefinitely. Per-line open/close also adds avoidable filesystem overhead during verbose periods.
- Recommendation: implement configurable retention by age/total bytes and robust cleanup; consider a managed rotating writer while preserving the current log directory and readable text format.
- Tests: date rollover, retention boundaries, permission/disk errors, and concurrent reader behavior.

### P2 — Shared BDS state is read/written inconsistently across threads

- Location: `regionmap/bds/manager.py` — `_parse()`, `_positions()`, `status()`, `_reader()`
- Evidence: the stdout reader thread mutates `state`, `players`, `positions`, `version`; request handlers and callbacks read those values without consistently using the manager lock.
- Impact: snapshots can observe partially updated state, and concurrent start/stop/status/player polling can race. Current operations are simple, but the state contract is implicit and fragile.
- Recommendation: define lock ownership for mutable manager state; update related state atomically and return copied snapshots under the lock. Do not hold the lock while waiting on process I/O or executing callbacks.
- Tests: concurrent status polling during connect/disconnect/start/stop and position updates; assert structurally valid snapshots and no deadlocks.

### P3 — Configuration coercion accepts ambiguous JSON types

- Location: `regionmap/app/configuration.py` — `update_config()`
- Evidence: generic `str/int/float/bool` constructors are used for untrusted JSON values; notably `bool("false")` evaluates to true. There are no explicit finite-number/range checks for all numeric settings.
- Impact: malformed or hand-crafted requests can silently produce surprising persisted settings (e.g. textual false becoming true) or values that are technically parseable but operationally unsafe.
- Recommendation: validate exact JSON types, reject booleans where integers/numbers are expected, require finite numbers, and enforce documented ranges before mutating cfg. Preserve valid dashboard payloads.
- Tests: false/true booleans, strings, nulls, NaN/infinity representations, out-of-range values, and no-partial-mutation on failure.

### P3 — World operations need one concurrency boundary

- Location: `regionmap/bds/worlds.py` — copy/rename/restore/delete/export and generation hooks; routes in `regionmap/app/routes_worlds.py`
- Evidence: some operations use `self.lock`, while others only partially use it or call filesystem operations outside it. Route-level checks such as `jobs.active()` are separate from the actual world operation.
- Impact: near-simultaneous requests or a generation/server transition can race between validation and mutation, causing stale checks, duplicate names, or filesystem conflicts.
- Recommendation: define per-world operation locks and a consistent lock order shared by world mutations, generation commit, backup/export, and server activation. Keep long archive work outside global locks where safe, using a per-world reservation token.
- Tests: concurrent same-world delete/copy/rename/export/activate/generate scenarios and lock timeout behavior.

### P3 — Test organization does not yet enforce the unit/integration split

- Location: `tests/README.md`, `pyproject.toml`
- Evidence: markers are registered, but unit marking is optional and the documented `pytest -m unit` command selects only explicitly marked tests. The root suite is described as isolated without an automated rule ensuring that property.
- Impact: future tests can silently land in the wrong layer; test selection may give an incomplete impression of unit coverage.
- Recommendation: explicitly mark test modules (or use directory-level defaults/conftest hooks) and add CI jobs for unit and integration subsets while retaining the full-suite job.
- Tests: assert marker assignment coverage and verify each CI subset runs the expected tests.

### P3 — Frontend asynchronous requests need a consistent lifecycle policy

- Location: `regionmap/app/static/app.js`, `regionmap/app/static/map.js`
- Evidence: the dashboard uses debounced asynchronous estimate/grid requests and sequence guards in some flows; map/player polling uses recurring timers and mutable page state. Lifecycle and cancellation behavior is distributed rather than centralized.
- Impact: stale responses can overwrite newer UI state in paths without sequence guards; unnecessary requests can continue after a view is no longer relevant; network errors are handled inconsistently.
- Recommendation: centralize request sequencing/AbortController use for replaceable requests, use a single managed polling lifecycle, and make stale-response handling explicit. Keep current DOM, controls, visual styling, and interactions unchanged.
- Tests: slow-old-response vs fast-new-response, repeated tab/view transitions, offline/reconnect, and page teardown.

### P3 — Operational diagnostics are fragmented

- Location: `regionmap/app/jobs.py`, `regionmap/bds/manager.py`, `regionmap/bds/worlds.py`, `regionmap/pipeline.py`
- Evidence: errors are variously stored as strings, printed to stdout, or emitted as log events; cache sizes, cleanup outcomes, request durations, and resource pressure are not summarized consistently.
- Impact: users and maintainers have difficulty distinguishing a slow external source, memory pressure, filesystem failure, worker crash, and BDS lifecycle problem.
- Recommendation: standardize structured internal diagnostic fields (component, operation, exception type, retryability, elapsed time) while retaining existing user-facing messages; add lightweight resource/cache/job/storage summaries to logs.
- Tests: verify diagnostic context is retained without leaking tokens, passphrases, or sensitive paths.

## 4. Recommended implementation sequence

The sequence is intentionally incremental. Each step should preserve the existing full test suite and add focused regression tests.

1. **Job event stream correctness** — monotonic sequence, bounded replay buffer, stale-cursor resync.
2. **BDS save-hold safety** — exception-safe acquire/release lifecycle and failure injection tests.
3. **DEM memory budget** — byte-bounded LRU cache and cache tests.
4. **Job retention** — safe terminal-job pruning, resumable-job protection, disk/memory bounds.
5. **Async login responsiveness** — non-blocking delay and concurrency regression test.
6. **World import/restore safety** — upload admission limits, archive validation, failure-atomic promotion.
7. **World list and world-operation coordination** — cached size calculation and per-world mutation coordination.
8. **Network request lifecycle** — bounded streaming, cancellation-aware reads, shared retry policy.
9. **BDS log retention and state synchronization** — rotation/retention, atomic snapshots.
10. **Configuration validation and frontend request lifecycle** — strict types, stale-response prevention.
11. **Test-layer enforcement and diagnostics** — marker coverage, CI split, structured internal diagnostics.

For every step: add a focused regression test first or with the fix; run targeted tests; run the complete CI workflow; only then begin the next step. Do not change the UI or public API contract.

## 5. Review limitations and verification plan

This is a source-level review of the tracked repository at the commit listed above. It does not claim that all runtime race conditions, OS-specific behavior, external service failure modes, memory profiles, or browser interactions have been reproduced. The findings above are code-evidenced risks and should be validated with regression tests and, for memory/network/process lifecycle changes, controlled stress/failure-injection tests.

Before declaring each finding fixed:
- run the full test suite on the supported Python versions/platforms where available;
- exercise Windows and Linux launcher/BDS lifecycle paths;
- run large-area generation while recording peak RSS and cache growth;
- test cancellation during slow external requests;
- test interrupted backup/export/import and process restart recovery;
- verify dashboard and public map behavior remains visually and functionally unchanged.

## 6. Non-goals

- No redesign of dashboard or public-map UI.
- No removal or renaming of existing endpoints, job states, controls, or world-management operations.
- No change to map generation algorithms or default output unless a regression test proves a correctness defect and the fix can preserve intended behavior.
- No dependency replacement solely for stylistic preference.
