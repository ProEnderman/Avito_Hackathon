"""Submitting counter-tests through the official client (vendor/client.py).

File naming required by the testing system: "<problem>-<wrong>.in" (e.g. 4-1.in); several tests go in
one ZIP (upload limit 15 MiB). State lives in out/submissions.json so an unchanged test is never re-sent.

Uploads are deterministic (sorted entries, fixed timestamps) and their Idempotency-Key is derived from the
team token and the content, so a retry of the same upload - in the same tick, a later tick or another
process - reuses the key and the server can deduplicate it. An inter-process lock serializes submitters.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from .config import SETTINGS
from .judge import max_input_bytes
from .strategies import Found

_LOCK = threading.Lock()
_ID_RE = re.compile(r"^(sub_[A-Za-z0-9]+|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")
MAX_DEFINITIVE_FAILURES = 3


# ------------------------------------------------------------------ official client wrapper

def _token() -> str:
    return os.environ.get("HACK_TOKEN") or SETTINGS.llm_api_key


def client(*args: str | Path, timeout: float = 120) -> tuple[bool, dict]:
    """Run vendor/client.py with `args`; return (ok, parsed JSON)."""
    if not SETTINGS.client_py.exists():
        return False, {"error": {"code": "NO_CLIENT", "message": f"{SETTINGS.client_py} not found"}}
    env = dict(os.environ)
    if not env.get("HACK_TOKEN") and SETTINGS.llm_api_key:
        env["HACK_TOKEN"] = SETTINGS.llm_api_key
    try:
        res = subprocess.run([sys.executable, str(SETTINGS.client_py), *map(str, args)],
                             capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, {"error": {"code": "CLIENT_TIMEOUT"}}
    out = res.stdout.strip()
    if not out:
        # client.py crashed (rc 1: e.g. the connection dropped after sending) or argparse refused (rc 2)
        return False, {"error": {"code": "CLIENT_ERROR", "returncode": res.returncode,
                                 "message": res.stderr.strip()[-2000:]}}
    try:
        data = json.loads(out.splitlines()[-1])
    except json.JSONDecodeError:
        data = {"raw": out[-4000:]}
    if not isinstance(data, dict):
        data = {"data": data}
    return res.returncode == 0, data


def _error(data: dict) -> dict:
    err = data.get("error")
    return err if isinstance(err, dict) else {}


def is_transient(data: dict) -> bool:
    """The upload may not have been processed; retrying with the same key is safe."""
    err = _error(data)
    code, status = err.get("code"), err.get("http_status")
    if code in ("CONNECTION_ERROR", "CLIENT_TIMEOUT", "RATE_LIMITED"):
        return True
    if code == "CLIENT_ERROR" and err.get("returncode") == 1:
        return True
    return isinstance(status, int) and (status >= 500 or status in (408, 429))


# client.py prints a JSON error body as is (no http_status), so a rate limit, a pause, an outage or a bad token
# arrive as plain {"error": ...} / {"detail": ...}. Such answers say nothing about the test.
_NOT_ABOUT_TEST = ("rate", "too many", "retry", "slow down", "concurren", "throttl", "paused", "suspend",
                   "not active", "inactive", "stage", "closed", "not started", "not open", "unavailable",
                   "maintenance", "overload", "unauthor", "forbidden", "authentica", "authoriz", "invalid token",
                   "idempot", "in progress", "conflict", "timeout", "timed out")


def about_test(data: dict) -> bool:
    """A definitive failure that may be caused by the uploaded test itself (only these delay a test)."""
    if is_transient(data):
        return False
    err = _error(data)
    if err.get("code") in ("NO_CLIENT", "CLIENT_ERROR"):  # local setup: no client.py, no token, non-https server
        return False
    status = err.get("http_status")
    if isinstance(status, int) and status in (401, 403, 404, 409, 423, 425):
        return False
    text = json.dumps(data, ensure_ascii=False).lower()
    return not any(h in text for h in _NOT_ABOUT_TEST)


def _backoff(count: int) -> float:
    return min(3600.0, 60.0 * 2 ** count)


LAST_PROGRESS: dict = {}  # the last valid answer of `client.py progress` (pending submissions)


def pending_ids(data: dict) -> set[str]:
    out = set()
    for x in data.get("pending_submissions") or []:
        sid = x if isinstance(x, str) else find_submission_id(x)
        if sid:
            out.add(sid)
    return out


def refresh_official(log=print) -> set[str] | None:
    """Pairs the official `progress` reports as HACKED (anyone in the team). Updates strategies.OFFICIAL_HACKED.
    None when progress is unavailable (no token, no network, unknown format): then nothing is skipped."""
    from .strategies import OFFICIAL_HACKED
    ok, data = client("progress", timeout=60)
    results = data.get("results") if ok and isinstance(data, dict) else None
    if not isinstance(results, dict):
        return None
    LAST_PROGRESS.clear()
    LAST_PROGRESS.update(data)
    from .strategies import IGNORE_OFFICIAL
    hacked = {str(pair) for pair, value in results.items() if value == "HACKED"} - IGNORE_OFFICIAL
    OFFICIAL_HACKED.difference_update(IGNORE_OFFICIAL)
    new = hacked - OFFICIAL_HACKED
    OFFICIAL_HACKED.update(hacked)
    if new:
        log(f"[progress] officially hacked (skipped from now on): {', '.join(sorted(new))}")
    _detect_failed(data, results, log)
    return hacked


def refresh_limits(log=print) -> dict[str, tuple[float, float]] | None:
    """Per-pair time limit, TL threshold and input size limit from the server (`problems`): the jury may change
    them during the contest (e.g. threshold 4 s -> 2 s), a local threshold that is too high hides real TLE
    counter-tests, and an input above the size limit cannot even be uploaded. Updates judge.OFFICIAL_LIMITS and
    judge.OFFICIAL_INPUT_BYTES; None when unavailable (then the local TL * TLE_FACTOR is used)."""
    from .judge import OFFICIAL_INPUT_BYTES, OFFICIAL_LIMITS
    ok, data = client("problems", timeout=60)
    problems = data.get("problems") if ok and isinstance(data, dict) else None
    if not isinstance(problems, list):
        return None
    limits: dict[str, tuple[float, float]] = {}
    sizes: dict[str, int] = {}
    for item in problems:
        try:
            tl = float(item["time_limit_seconds"])
            limits[str(item["id"])] = (tl, float(item.get("tl_threshold_seconds") or tl))
        except (KeyError, TypeError, ValueError):
            continue
        try:
            sizes[str(item["id"])] = int(item["input_limit_bytes"])
        except (KeyError, TypeError, ValueError):
            pass
    OFFICIAL_LIMITS.clear()
    OFFICIAL_LIMITS.update(limits)
    OFFICIAL_INPUT_BYTES.clear()
    OFFICIAL_INPUT_BYTES.update(sizes)
    return limits


FAILED_AFTER_SECONDS = 300  # a fresher submission is not asked about yet
STATUS_CALLS_PER_CHECK = 10


def _judged_verdict(status: object, pair: str) -> tuple[bool, object]:
    """(judged, verdict of `pair`) from a `status` answer: judged only once its state is DONE."""
    if not isinstance(status, dict) or str(status.get("state", "")).upper() != "DONE":
        return False, None
    results = status.get("results")
    return True, (results.get(pair) if isinstance(results, dict) else None)


def verdict_text(verdict: object) -> str:
    if isinstance(verdict, list):
        return ", ".join(sorted({str(v) for v in verdict})) or "no verdict"
    return str(verdict) if verdict else "no verdict"


def official_verdict(pair: str, sha: str, state: dict | None = None) -> object:
    """The official verdict of our latest submitted test for `pair` if it is `sha` and its submission was judged
    (DONE): from `sync` or recorded from `status` by the progress check. Values the older code took from `progress`
    are not used: a pair's list there is not the verdict of our test (a test later counted HACKED showed INVALID_TEST)."""
    if state is None:
        try:
            state = load_state()
        except Exception:  # noqa: BLE001 - only a hint
            return None
    info = state.get("pairs", {}).get(pair) or {}
    if not sha or info.get("sha") != sha:
        return None
    resp = (state.get("status", {}).get(info.get("submission") or "") or {}).get("response")
    judged, verdict = _judged_verdict(resp, pair)
    if judged:
        return verdict
    return info.get("official") if info.get("official_source") == "status" else None


def _detect_failed(data: dict, results: dict, log=print) -> None:
    """Our submitted test for a pair was judged (the submission's status is DONE) but did not hack it: the
    official judge did not accept it (e.g. INVALID_TEST, or the verdict did not reproduce). Archive the test with
    the verdict and open the pair again. Judging can take ~20 minutes, and a submission being judged is not always
    listed as pending: only the status of the submission decides, never the elapsed time alone."""
    from .strategies import OFFICIAL_REJECTED, archive_pair
    pending = pending_ids(data)
    candidates: dict[str, list[str]] = {}
    with _exclusive():
        state = load_state()
        for pair, info in state["pairs"].items():
            if info.get("official_failed"):
                OFFICIAL_REJECTED.setdefault(pair, set()).add(info.get("sha", ""))
                continue
            sid = info.get("submission")
            if (pair not in results or results[pair] == "HACKED" or not sid or sid in pending
                    or info.get("official") == "HACKED"):
                continue
            try:
                age = time.time() - time.mktime(time.strptime(info.get("time", ""), "%Y-%m-%d %H:%M:%S"))
            except (ValueError, OverflowError):
                continue
            if age >= FAILED_AFTER_SECONDS:
                candidates.setdefault(sid, []).append(pair)
    statuses = {}
    for sid in list(candidates)[:STATUS_CALLS_PER_CHECK]:  # network calls outside the lock
        ok, status = client("status", sid, timeout=60)
        if ok and isinstance(status, dict):
            statuses[sid] = status
    if not statuses:
        return
    with _exclusive():
        state = load_state()
        changed = False
        for sid, status in statuses.items():
            for pair in candidates[sid]:
                info = state["pairs"].get(pair)
                if (not info or info.get("submission") != sid or info.get("official_failed")
                        or info.get("official") == "HACKED"):
                    continue  # resubmitted or decided meanwhile
                judged, verdict = _judged_verdict(status, pair)
                if not judged:
                    continue  # still being judged: ask again next time
                changed = True
                info["official_source"] = "status"
                if verdict == "HACKED":
                    info["official"] = "HACKED"  # counted; progress will show it soon
                    continue
                info["official_failed"] = True
                info["official"] = verdict
                OFFICIAL_REJECTED.setdefault(pair, set()).add(info.get("sha", ""))
                meta = SETTINGS.out_dir / pair.rsplit("-", 1)[0] / f"{pair}.json"
                try:
                    stored = json.loads(meta.read_text(encoding="utf-8")).get("sha")
                except (OSError, ValueError, AttributeError):
                    stored = None
                text = verdict_text(verdict)
                moved = (archive_pair(SETTINGS.out_dir, pair, f"official verdict {text}", official=verdict)
                         if stored == info.get("sha") else [])
                log(f"[progress] the official judge did not accept our test for {pair} ({text})"
                    + (": archived" if moved else "") + ", the pair is attacked again")
        if changed:
            _save_state(state)


def find_submission_id(data: object) -> str | None:
    """Locate the submission id in a response of unknown exact shape."""
    if isinstance(data, dict):
        for key in ("submission_id", "id", "submissionId"):
            val = data.get(key)
            if isinstance(val, str) and _ID_RE.match(val):
                return val
        for val in data.values():
            found = find_submission_id(val)
            if found:
                return found
    elif isinstance(data, list):
        for val in data:
            found = find_submission_id(val)
            if found:
                return found
    return None


# ------------------------------------------------------------------ local state

def _state_path() -> Path:
    return SETTINGS.out_dir / "submissions.json"


def _empty_state() -> dict:
    return {"pairs": {}, "submissions": [], "failures": {}, "too_large": {}, "status": {}, "slow": {}}


def load_state() -> dict:
    for path in (_state_path(), _state_path().with_suffix(".json.bak")):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            print(f"[submit] WARNING: {path} is unreadable, trying the backup", flush=True)
            continue
        state = _empty_state()
        state.update(data if isinstance(data, dict) else {})
        return state
    return _empty_state()


def _save_state(state: dict) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copyfile(path, path.with_suffix(".json.bak"))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="submissions.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(state, ensure_ascii=False, indent=1))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@contextmanager
def _exclusive():
    """Thread lock + inter-process file lock around load -> upload -> save."""
    SETTINGS.out_dir.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(SETTINGS.out_dir / "submissions.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def collect(include_unconfirmed: bool = False, only: set[str] | None = None,
            pairs: set[str] | None = None) -> list[dict]:
    """Found counter-tests (solid ones only unless include_unconfirmed), optionally filtered."""
    items = []
    for meta in sorted(SETTINGS.out_dir.glob("*/*.json")):
        if (only and meta.parent.name not in only) or (pairs and meta.stem not in pairs):
            continue
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or "wrong" not in data:
            continue
        f = Found.from_dict(data)
        test = meta.with_suffix(".txt")
        if not test.exists() or (not f.solid and not include_unconfirmed):
            continue
        raw = test.read_bytes()
        if len(raw) > max_input_bytes(f.wrong):
            continue  # UPLOAD_TOO_LARGE on the server: the pipeline looks for a smaller test instead
        sha = hashlib.sha1(raw).hexdigest()
        if f.sha and sha != f.sha:
            continue  # being rewritten right now; the next tick picks it up
        items.append({"pair": meta.stem, "raw": raw, "sha": sha, "size": len(raw), "verdict": f.verdict,
                      "solid": f.solid})
    return items


def _key(name: str, data: bytes) -> str:
    # Team-specific and derived from everything the server receives (X-Filename + body): a retry of the same
    # upload reuses the key, while another pair with byte-identical content gets its own key.
    digest = hashlib.sha256(_token().encode() + b"\0" + name.encode() + b"\0" + data).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def _zip_bytes(group: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for it in sorted(group, key=lambda x: x["pair"]):
            info = zipfile.ZipInfo(f"{it['pair']}.in", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, it["raw"])
    return buf.getvalue()


def _groups(items: list[dict], limit: int, log=print) -> tuple[list[list[dict]], list[dict]]:
    """Pack items into ZIP groups under `limit` bytes; also return the items too large even compressed."""
    groups: list[list[dict]] = [[]]
    sizes = [0]
    unzipped = [0]  # the testing system also limits the unpacked size of a ZIP
    raw_limit = SETTINGS.submit_max_unzipped
    too_large = []
    for it in sorted(items, key=lambda x: x["pair"]):
        est = len(zlib.compress(it["raw"], 6)) + 200
        if est > limit or len(it["raw"]) > raw_limit:
            log(f"[submit] {it['pair']}: test too large ({len(it['raw'])} bytes, {est} compressed), skipped")
            too_large.append(it)
            continue
        if (sizes[-1] + est > limit or unzipped[-1] + len(it["raw"]) > raw_limit) and groups[-1]:
            groups.append([])
            sizes.append(0)
            unzipped.append(0)
        groups[-1].append(it)
        sizes[-1] += est
        unzipped[-1] += len(it["raw"])
    return [g for g in groups if g], too_large


def _build_uploads(items: list[dict], dest: Path, log=print,
                   force_zip: bool = False) -> tuple[list[tuple[Path, list[dict], bytes]], list[dict]]:
    """One plain .in file for a single small test, otherwise deterministic ZIP(s) under the upload limit."""
    dest.mkdir(parents=True, exist_ok=True)
    if len(items) == 1 and items[0]["size"] <= SETTINGS.max_test_bytes and not force_zip:
        path = dest / f"{items[0]['pair']}.in"
        path.write_bytes(items[0]["raw"])
        return [(path, items, items[0]["raw"])], []
    groups, too_large = _groups(items, SETTINGS.submit_max_bytes, log)
    uploads = []
    stack = list(reversed(groups))
    while stack:
        group = stack.pop()
        data = _zip_bytes(group)
        if len(data) > SETTINGS.submit_max_bytes and len(group) > 1:  # the estimate was off: split
            stack += [group[len(group) // 2:], group[:len(group) // 2]]
            continue
        path = dest / f"tests-{hashlib.sha256(data).hexdigest()[:12]}.zip"
        path.write_bytes(data)
        uploads.append((path, group, data))
    return uploads, too_large


def _retry_delay(data: dict, attempt: int) -> float:
    """The team may upload once per 30 s ("Повторите через N сек."): wait exactly that long; else back off."""
    err = _error(data)
    if err.get("code") == "RATE_LIMITED":
        waits = re.findall(r"(\d+)\s*(?:сек|sec|s\b)", str(err.get("message", "")))  # the last one: "через N сек"
        return min(60.0, float(waits[-1]) + 1.0) if waits else 10.0
    return 5.0 * (attempt + 1)


def _submit_file(path: Path, key: str) -> tuple[bool, dict]:
    ok, data = False, {}
    attempts = 5
    for attempt in range(attempts):
        ok, data = client("submit", path, "--key", key, timeout=300)
        if ok or not is_transient(data):
            break
        if attempt < attempts - 1:
            time.sleep(_retry_delay(data, attempt))
    return ok, data


def submit_new(include_unconfirmed: bool = False, dry_run: bool = False, force: bool = False, log=print,
               only: set[str] | None = None, pairs: set[str] | None = None,
               retry_failed: bool = False, force_zip: bool = False) -> list[dict]:
    """Submit every found test whose content was not submitted yet. Returns submission records.
    A test the server rejected is retried with exponential backoff (never dropped for good); retry_failed
    (the manual `submit` command) retries it right away."""
    with _exclusive():
        state = load_state()
        pending, isolated = [], []
        from .strategies import OFFICIAL_HACKED
        for it in collect(include_unconfirmed, only, pairs):
            if not force and it["pair"] in OFFICIAL_HACKED:
                continue  # already counted for the team: another upload cannot add a point
            if not force and state["pairs"].get(it["pair"], {}).get("sha") == it["sha"]:
                continue
            if not force and state["too_large"].get(it["pair"]) == it["sha"]:
                continue
            fail = state["failures"].get(it["pair"], {})
            failed_before = fail.get("sha") == it["sha"] and fail.get("count", 0) > 0
            if failed_before and not (force or retry_failed) and time.time() < fail.get("next_try", 0):
                continue
            # A test the server rejected before goes alone: it cannot sink the other tests of a ZIP again.
            (isolated if failed_before else pending).append(it)
        if not pending and not isolated:
            return []
        dest = SETTINGS.out_dir / "_uploads"
        uploads, too_large = _build_uploads(pending, dest, log, force_zip) if pending else ([], [])
        for it in isolated:
            up, big = _build_uploads([it], dest, log, force_zip)
            uploads += up
            too_large += big
        for it in too_large:
            state["too_large"][it["pair"]] = it["sha"]
        records = []
        for path, group, data in uploads:
            names = [g["pair"] for g in group]
            if dry_run:
                log(f"[submit] dry-run: would upload {path.name} with {names}")
                continue
            ok, resp = _submit_file(path, str(uuid.uuid4()) if force else _key(path.name, data))
            sid = find_submission_id(resp)
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": path.name, "pairs": names,
                   "ok": ok, "id": sid, "response": resp}
            state["submissions"].append(rec)
            for g in group:
                if ok:
                    state["pairs"][g["pair"]] = {"sha": g["sha"], "submission": sid, "time": rec["time"]}
                    state["failures"].pop(g["pair"], None)
                elif about_test(resp):
                    fail = state["failures"].get(g["pair"], {})
                    count = fail.get("count", 0) + 1 if fail.get("sha") == g["sha"] else 1
                    state["failures"][g["pair"]] = {"sha": g["sha"], "count": count,
                                                    "next_try": time.time() + _backoff(count),
                                                    "last_error": json.dumps(resp, ensure_ascii=False)[:500]}
                    if count == MAX_DEFINITIVE_FAILURES:
                        log(f"[submit] WARNING: {g['pair']} rejected {count} times, retrying it less and less "
                            f"often (`python3 -m hacker submit --pairs {g['pair']}` retries it now)")
            _save_state(state)
            records.append(rec)
            log(f"[submit] {path.name} {names}: {'OK' if ok else 'FAILED'} id={sid} "
                f"{'' if ok else json.dumps(resp, ensure_ascii=False)[:500]}")
        if too_large and not dry_run:
            _save_state(state)
        return records


def submit_slowest(pairs: set[str] | None = None, only: set[str] | None = None, dry_run: bool = False,
                   force: bool = False, log=print, again_after: float | None = None, max_uploads: int = 15,
                   quiet: bool = False, wait_judged: bool = True) -> list[dict]:
    """Upload the slowest valid test that did not break each selected pair (out/<pid>/slow/<pair>.in): a
    speculative TLE attempt for when the judge is slower than this machine or tightens its time limit. A failed
    hack costs nothing. The same test is uploaded once; --force uploads it again under a new key.
    again_after (watch mode): upload the same test again, under a new key, once the previous upload is judged and
    at least again_after seconds old (wait_judged=False: even while it is judged), at most max_uploads times
    (0 = no limit); never for a pair counted as HACKED."""
    from .strategies import OFFICIAL_HACKED, load_slow, slow_path
    records: list[dict] = []
    pending = pending_ids(LAST_PROGRESS)
    say = (lambda m: None) if quiet else log
    with _exclusive():
        state = load_state()
        for path in sorted(SETTINGS.out_dir.glob("*/slow/*.in")):
            pair = path.stem
            if path != slow_path(SETTINGS.out_dir, pair):
                continue  # e.g. a test set aside by an older version as invalid
            if (pairs and pair not in pairs) or (only and pair.rsplit("-", 1)[0] not in only):
                continue
            if pair in OFFICIAL_HACKED and not force:
                say(f"[slowest] {pair}: already hacked, skipped")
                continue
            raw = path.read_bytes()
            if len(raw) > max_input_bytes(pair):
                say(f"[slowest] {pair}: {len(raw)} bytes is more than the testing system accepts, skipped")
                continue
            meta = load_slow(SETTINGS.out_dir, pair) or {}
            info = (f"cpu {meta.get('cpu', '?')}s on this machine, TL {meta.get('time_limit', '?')}s, "
                    f"{len(raw)} bytes")
            sha = hashlib.sha1(raw).hexdigest()
            done = state["slow"].get(pair) or {}
            same = done.get("sha") == sha
            if same and not force:
                if again_after is None:
                    if done.get("ok"):
                        say(f"[slowest] {pair}: this test was uploaded at {done.get('time')} "
                            "(--force uploads it again)")
                        continue
                else:
                    if wait_judged and done.get("ok") and done.get("submission") in pending:
                        continue  # still being judged: another copy adds nothing
                    slack = min(2.0, 0.2 * again_after)  # a watch loop with the same period must not skip a beat
                    if time.time() - float(done.get("ts", 0)) < again_after - slack:
                        continue
                    if max_uploads > 0 and int(done.get("count", 1)) >= max_uploads:
                        if not done.get("capped"):
                            log(f"[slowest] {pair}: uploaded {done.get('count')} times without a hack, stopped "
                                "(--max-uploads)")
                            done["capped"] = True
                            _save_state(state)
                        continue
            if dry_run:
                log(f"[slowest] dry-run: would upload {path} ({info})")
                continue
            fresh = force or (same and bool(done.get("ok")))  # a new submission, not a retry of the last one
            if fresh:
                key = str(uuid.uuid4())
            elif same and done.get("key"):
                key = str(done["key"])  # retry exactly the upload that failed
            else:
                key = _key(f"slowest:{path.name}", raw)  # never collides with the same test sent as a find
            frozen = SETTINGS.out_dir / "_uploads" / "slow" / path.name  # a running `run` may replace the file
            frozen.parent.mkdir(parents=True, exist_ok=True)
            frozen.write_bytes(raw)
            ok, resp = _submit_file(frozen, key)
            sid = find_submission_id(resp)
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": path.name, "pairs": [pair], "ok": ok,
                   "id": sid, "response": resp, "kind": "slowest"}
            state["submissions"].append(rec)
            state["slow"][pair] = {"sha": sha, "ok": ok, "submission": sid, "time": rec["time"], "ts": time.time(),
                                   "key": key,
                                   "count": int(done.get("count", 1)) + 1 if same else 1}
            _save_state(state)
            records.append(rec)
            log(f"[slowest] {pair} ({info}): {'OK' if ok else 'FAILED'} id={sid} "
                f"{'' if ok else json.dumps(resp, ensure_ascii=False)[:300]}")
    if not records and not dry_run:
        say("[slowest] nothing uploaded")
    return records


def sync_status(log=print) -> dict:
    """Fetch the official status of every successful submission and store the raw answers."""
    with _exclusive():
        state = load_state()
        ids = []
        for rec in state["submissions"]:
            if rec.get("ok") and rec.get("id") and rec["id"] not in ids:
                ids.append(rec["id"])
        for sid in ids:
            ok, data = client("status", sid)
            state["status"][sid] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": ok, "response": data}
            pairs = [p for rec in state["submissions"] if rec.get("id") == sid for p in rec.get("pairs", [])]
            log(f"{sid} {pairs}: {json.dumps(data, ensure_ascii=False)[:400]}")
        _save_state(state)
        return state["status"]


class AutoSubmitter(threading.Thread):
    """Background thread: periodically uploads newly found tests during a run (earliest submit wins ties)."""

    def __init__(self, interval: float, include_unconfirmed: bool = False):
        super().__init__(daemon=True, name="auto-submit")
        self.interval = interval
        self.include_unconfirmed = include_unconfirmed
        self._stop_event = threading.Event()

    def _tick(self) -> None:
        try:
            refresh_official()
        except Exception as exc:  # noqa: BLE001
            print(f"[progress] error: {exc!r}", flush=True)
        try:
            submit_new(self.include_unconfirmed)
        except Exception as exc:  # noqa: BLE001 - never kill the run because of the network
            print(f"[submit] error: {exc!r}", flush=True)

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            self._tick()

    def finish(self) -> None:
        self._stop_event.set()
        self.join(timeout=self.interval + 5)
        self._tick()


def pack(dest: Path, include_unconfirmed: bool = False, only: set[str] | None = None,
         pairs: set[str] | None = None) -> list[Path]:
    """Build ZIP(s) of the found tests (named <problem>-<wrong>.in) without submitting; split at the limit."""
    items = collect(include_unconfirmed, only, pairs)
    groups, _ = _groups(items, SETTINGS.submit_max_bytes)
    paths = []
    for k, group in enumerate(groups):
        path = dest if k == 0 else dest.with_name(f"{dest.stem}-{k}{dest.suffix}")
        path.write_bytes(_zip_bytes(group))
        paths.append(path)
        print(f"packed {len(group)} tests into {path}")
    if not groups:
        print("nothing to pack")
    return paths
