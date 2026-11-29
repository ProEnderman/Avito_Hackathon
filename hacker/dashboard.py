"""Serve a read-only dashboard for an existing harness run on localhost."""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


ASSETS = Path(__file__).with_name("dashboard_assets")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
JOURNAL_HEADER = re.compile(
    r"^\[(?P<at>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] "
    r"(?P<action>REQUEST|RESPONSE|ERROR|HTTP attempt=\d+|HTTP failure) "
    r"#(?P<id>\d+) task=(?P<task>\S*) (?P<kind>\S+)(?: (?P<meta>.*))?$"
)
SECRET = re.compile(r"\b(?:hc_[0-9a-f]{32,}|sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9_.-]{20,})\b")
LOG_BYTES = 8 * 1024 * 1024


def tail_lines(path: Path) -> list[str]:
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            start = max(0, end - LOG_BYTES)
            stream.seek(start)
            data = stream.read(end - start)
    except OSError:
        return []
    if start:
        data = data.partition(b"\n")[2]
    lines = data.decode("utf-8", errors="replace").split("\n")
    return [line.rstrip("\r") for line in lines[:-1]]


def read_json(path: Path) -> dict:
    try:
        if path.stat().st_size <= LOG_BYTES:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def calls_from_journal(path: Path) -> list[dict]:
    calls = {}
    lines = tail_lines(path)
    for index, line in enumerate(lines):
        match = JOURNAL_HEADER.fullmatch(line)
        if match is None or (index and lines[index - 1]):
            continue
        call_id = int(match["id"])
        call = calls.setdefault(call_id, {
            "id": call_id, "kind": match["kind"], "task": match["task"],
            "at": match["at"].replace(" ", "T"), "status": "queued", "attempts": 0,
            "elapsed": None, "tokens_in": None, "tokens_out": None, "finish": "", "error": "",
        })
        action = match["action"]
        meta = dict(re.findall(r"(\w+)=(\S+)", match["meta"] or ""))
        detail = lines[index + 1] if index + 1 < len(lines) else ""
        if action.startswith("HTTP attempt="):
            call.update(status="running", attempts=int(action.split("=")[1]))
        elif action == "HTTP failure":
            call.update(status="retry", error=detail[:500])
        elif action in ("RESPONSE", "ERROR"):
            elapsed = meta.get("elapsed", "").removesuffix("s")
            call.update(status="done" if action == "RESPONSE" else "error", finish=meta.get("finish", ""))
            if re.fullmatch(r"\d+(?:\.\d+)?", elapsed):
                call["elapsed"] = float(elapsed)
            for key in ("tokens_in", "tokens_out"):
                if meta.get(key, "").isdigit():
                    call[key] = int(meta[key])
            if action == "ERROR":
                call["error"] = detail[:500]
    return list(calls.values())


def run_events(path: Path) -> list[dict]:
    events = []
    for line in tail_lines(path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def submissions(state: dict, pair: str) -> list[dict]:
    pair_state = state.get("pairs", {}).get(pair, {})
    rows = []
    for row in state.get("submissions", []):
        if pair not in row.get("pairs", []):
            continue
        sid = row.get("id")
        response = state.get("status", {}).get(sid, {}).get("response") or row.get("response") or {}
        status = response.get("state") or response.get("status") or ("SUBMITTED" if row.get("ok") else "FAILED")
        results = response.get("results")
        verdict = (results.get(pair) if status == "DONE" and isinstance(results, dict)
                   else response.get("verdict"))
        if sid and sid == pair_state.get("submission"):
            official = pair_state.get("official")
            if pair_state.get("official_source") == "status":
                verdict = official if verdict is None else verdict
                status = "DONE"
            elif official == "HACKED":
                status = "HACKED"
        if verdict == "HACKED":
            status = "HACKED"
        if isinstance(verdict, list):
            verdict = ", ".join(sorted({str(value) for value in verdict}))
        rows.append({"id": sid, "status": status, "verdict": verdict or ""})
    return rows[-50:]


class Dashboard:
    def __init__(self, run_dir: Path, out_dir: Path, pair: str | list[str], tle_limit: float):
        self.run_dir = run_dir
        self.out_dir = out_dir
        self.pairs = [pair] if isinstance(pair, str) else list(dict.fromkeys(pair))
        self.tle_limit = tle_limit
        self.llm_dir = run_dir / "llm"

    def state(self, pair: str | None = None) -> dict:
        pair = pair or self.pairs[0]
        problems = {name: name.rsplit("-", 1)[0] for name in self.pairs}
        calls_by_id = {call["id"]: call for call in calls_from_journal(self.llm_dir / "dialogue.log")}
        self.merge_saved_calls(calls_by_id)
        calls = sorted(calls_by_id.values(), key=lambda call: call["id"])
        events_by_problem = {problem: run_events(self.run_dir / problem / "events.jsonl")
                             for problem in set(problems.values())}
        events = events_by_problem[problems[pair]]
        summary_path = self.run_dir / "summary.json"
        summary = read_json(summary_path)
        last_request = datetime.fromisoformat(calls[-1]["at"]).timestamp() if calls else 0.0
        last_start = max((e.get("t", 0.0) for rows in events_by_problem.values() for e in rows
                          if e.get("event") in ("problem_start", "asset_pinned")), default=0.0)
        if summary and mtime(summary_path) >= max(last_request, last_start):
            status = "interrupted" if summary.get("interrupted") else "finished"
        else:
            summary = None
            status = "running" if calls or any(events_by_problem.values()) else "waiting"

        def call_target(call: dict) -> str | None:
            task = call["task"]
            match = re.search(rf"(?:^|-){re.escape(task)}-(\d+)(?:-|$)", call["kind"])
            return f"{task}-{match[1]}" if match else None

        submission_path = self.out_dir / "submissions.json"
        submission_state = read_json(submission_path) or read_json(submission_path.with_suffix(".json.bak"))
        all_submissions = {name: submissions(submission_state, name) for name in self.pairs}
        pair_statuses = {}
        for name in self.pairs:
            problem = problems[name]
            verdict = (summary or {}).get("summary", {}).get(problem, {}).get(name)
            if verdict == "H" or any(row["status"] == "HACKED" for row in all_submissions[name]):
                pair_statuses[name] = "hacked"
            elif status != "running" or len(self.pairs) == 1:
                pair_statuses[name] = status
            elif (any(e.get("wrong") == name for e in events_by_problem[problem])
                  or any(call_target(c) == name for c in calls)):
                pair_statuses[name] = "running"
            else:
                pair_statuses[name] = "waiting"
        selected_calls = [c for c in calls if c["task"] == problems[pair] and call_target(c) in (None, pair)]
        selected_events = [e for e in events if e.get("wrong", e.get("solution", pair)) == pair]
        return {"run_id": self.run_dir.name, "pair": pair, "pairs": self.pairs, "pair_statuses": pair_statuses,
                "tle_limit": self.tle_limit, "generated_at": time.time(), "status": pair_statuses[pair],
                "calls": selected_calls[-200:], "events": selected_events[-800:],
                "submissions": all_submissions[pair], "summary": summary}

    def merge_saved_calls(self, calls: dict[int, dict]) -> None:
        # Older runs wrote per-call JSON without a live journal or a call ID in the payload.
        paths = []
        for path in self.llm_dir.glob("*.json"):
            prefix = path.name.partition("-")[0]
            if re.fullmatch(r"[0-9]{1,9}", prefix):
                paths.append((int(prefix), path))
        for call_id, path in sorted(paths)[-1000:]:
            live = calls.get(call_id)
            if (live and live["status"] in ("done", "error")) or path.is_symlink():
                continue
            if saved := saved_call_summary(path, call_id, mtime(path)):
                calls[call_id] = ({**saved, "at": live["at"], "attempts": live["attempts"]} if live else saved)

    def call(self, call_id: int) -> dict | None:
        for path in self.llm_dir.glob(f"{call_id:05d}-*.json"):
            if path.is_symlink():
                continue
            data = read_json(path)
            if not data or data.get("call_id", call_id) != call_id:
                continue
            reply = data.get("response", "")
            error = reply.removeprefix("<<ERROR>> ") if reply.startswith("<<ERROR>>") else ""
            return {"id": call_id, "messages": data.get("messages", []), "reply": "" if error else reply,
                    "error": error, "finish": data.get("finish_reason", "")}
        return None


@lru_cache(maxsize=1024)
def saved_call_summary(path: Path, call_id: int, written_at: float) -> dict:
    data = read_json(path)
    if not data or data.get("call_id", call_id) != call_id:
        return {}
    usage = data.get("usage") or {}
    reply = data.get("response", "")
    error = reply.removeprefix("<<ERROR>> ") if reply.startswith("<<ERROR>>") else ""
    return {"id": call_id, "kind": data.get("kind", ""), "task": data.get("tag", ""),
            "at": datetime.fromtimestamp(written_at).isoformat(timespec="seconds"),
            "status": "error" if error else "done", "attempts": 0, "elapsed": data.get("seconds"),
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens"),
            "finish": data.get("finish_reason") or "", "error": error[:500]}


def handler_for(dashboard: Dashboard) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            url = urlsplit(self.path)
            route = url.path
            if route in STATIC:
                name, content_type = STATIC[route]
                asset = ASSETS / name
                if asset.is_file():
                    self.send_body(asset.read_bytes(), content_type)
                    return
            elif route == "/api/state":
                pair = parse_qs(url.query).get("pair", [dashboard.pairs[0]])[0]
                if pair in dashboard.pairs:
                    self.send_json(dashboard.state(pair))
                    return
            elif match := re.fullmatch(r"/api/calls/([0-9]{1,9})", route):
                call = dashboard.call(int(match[1]))
                if call is not None:
                    self.send_json(call)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

        def send_json(self, payload: dict) -> None:
            raw = SECRET.sub("<redacted>", json.dumps(payload, ensure_ascii=False))
            self.send_body(raw.encode("utf-8"), "application/json; charset=utf-8")

        def send_body(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pair", action="append", required=True, help="Problem and solution. Repeat for multiple pairs.")
    parser.add_argument("--tle-limit", type=float, required=True, help="TLE threshold in seconds")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"run directory does not exist: {args.run_dir}")
    if not all(re.fullmatch(r"[\w-]+-\d+", pair) for pair in args.pair) or not args.tle_limit > 0:
        parser.error("provide a problem/solution pair and a positive TLE threshold")
    dashboard = Dashboard(args.run_dir.resolve(), args.out_dir.resolve(), args.pair, args.tle_limit)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(dashboard)) as server:
        print(f"Harness dashboard: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
