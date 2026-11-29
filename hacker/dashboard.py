"""Serve a read-only dashboard for an existing harness run on localhost."""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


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


def run_events(path: Path, pair: str) -> list[dict]:
    events = []
    for line in tail_lines(path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("wrong", pair) == pair:
            events.append(event)
    return events


def submissions(out: Path, pair: str) -> list[dict]:
    path = out / "submissions.json"
    state = read_json(path) or read_json(path.with_suffix(".json.bak"))
    pair_state = state.get("pairs", {}).get(pair, {})
    rows = []
    for row in state.get("submissions", []):
        if pair not in row.get("pairs", []):
            continue
        sid = row.get("id")
        response = state.get("status", {}).get(sid, {}).get("response") or row.get("response") or {}
        status = response.get("state") or response.get("status") or ("SUBMITTED" if row.get("ok") else "FAILED")
        verdict = response.get("verdict") or ""
        if sid and sid == pair_state.get("submission") and pair_state.get("official"):
            official = pair_state["official"]
            status = official[0]
            verdict = official[1] if len(official) > 1 else verdict
        rows.append({"id": sid, "status": status, "verdict": verdict})
    return rows[-50:]


class Dashboard:
    def __init__(self, run_dir: Path, out_dir: Path, pair: str, tle_limit: float):
        self.run_dir = run_dir
        self.out_dir = out_dir
        self.pair = pair
        self.tle_limit = tle_limit
        self.problem = pair.rsplit("-", 1)[0]
        self.llm_dir = run_dir / "llm"

    def state(self) -> dict:
        calls = calls_from_journal(self.llm_dir / "dialogue.log")
        events = run_events(self.run_dir / self.problem / "events.jsonl", self.pair)
        summary_path = self.run_dir / "summary.json"
        summary = read_json(summary_path)
        last_request = datetime.fromisoformat(calls[-1]["at"]).timestamp() if calls else 0.0
        last_start = max((e.get("t", 0.0) for e in events if e.get("event") == "asset_pinned"), default=0.0)
        if summary and mtime(summary_path) >= max(last_request, last_start):
            status = "interrupted" if summary.get("interrupted") else "finished"
        else:
            summary = None
            status = "running" if calls or events else "waiting"
        return {"run_id": self.run_dir.name, "pair": self.pair, "tle_limit": self.tle_limit,
                "generated_at": time.time(), "status": status, "calls": calls[-200:], "events": events[-800:],
                "submissions": submissions(self.out_dir, self.pair), "summary": summary}

    def call(self, call_id: int) -> dict | None:
        for path in self.llm_dir.glob(f"{call_id:05d}-*.json"):
            if path.is_symlink():
                continue
            data = read_json(path)
            if data.get("call_id") != call_id:
                continue
            reply = data.get("response", "")
            error = reply.removeprefix("<<ERROR>> ") if reply.startswith("<<ERROR>>") else ""
            return {"id": call_id, "messages": data.get("messages", []), "reply": "" if error else reply,
                    "error": error, "finish": data.get("finish_reason", "")}
        return None


def handler_for(dashboard: Dashboard) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            route = urlsplit(self.path).path
            if route in STATIC:
                name, content_type = STATIC[route]
                asset = ASSETS / name
                if asset.is_file():
                    self.send_body(asset.read_bytes(), content_type)
                    return
            elif route == "/api/state":
                self.send_json(dashboard.state())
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
    parser.add_argument("--pair", required=True, help="Problem and solution, e.g. 5-3")
    parser.add_argument("--tle-limit", type=float, required=True, help="TLE threshold in seconds")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"run directory does not exist: {args.run_dir}")
    if not re.fullmatch(r"[\w-]+-\d+", args.pair) or not args.tle_limit > 0:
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
