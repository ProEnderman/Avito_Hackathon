"""Compiling and running solutions under CPU-time / memory / output limits with exact rusage accounting.

Children read stdin from a temp file and write stdout/stderr into pipes that the caller drains (a write() into
an APFS file costs the child ~3x the sys time of a pipe write, more under parallel load: false TLE for solutions
that flush often). Only OUT_CAP bytes of stdout are kept; a longer output is killed as OLE. One watchdog thread
enforces the wall-clock limit and (on macOS, where RLIMIT_AS is not enforced) the memory limit of every child.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import re
import selectors
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .config import SETTINGS
from .problem import Solution
from .scripts import clean_env

IS_MAC = sys.platform == "darwin"
IS_ARM_MAC = IS_MAC and platform.machine() == "arm64"
OUT_CAP = 64 << 20          # bytes of stdout we keep; a longer output is "output limit exceeded" (OLE)
ERR_KEEP = 4000             # bytes of stderr we keep (the tail)


@dataclass
class RunResult:
    # OK | RE | TLE | MLE | OLE | WALL (killed by the wall clock while below the CPU limit: inconclusive)
    verdict: str
    stdout: str
    stderr: str
    cpu: float              # user+sys CPU seconds of the child
    wall: float
    max_rss_mb: float
    exit_code: int | None

    @property
    def ok(self) -> bool:
        return self.verdict == "OK"


class _RusagePopen(subprocess.Popen):
    """Popen that reaps the child with wait4() so we get its own rusage (thread-safe)."""

    rusage = None

    def _try_wait(self, wait_flags):  # noqa: D401 - CPython private hook, present 3.3+
        try:
            pid, sts, ru = os.wait4(self.pid, wait_flags)
        except ChildProcessError:
            return self.pid, 0
        if pid == self.pid:
            self.rusage = ru
        return pid, sts


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:  # already gone; macOS answers EPERM (not ESRCH) for a group whose only member is a zombie
        pass


# ------------------------------------------------------------------------------------- memory probe

class _RusageInfoV0(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime")]


def _make_rss_reader():
    """pid -> current memory use in bytes (None if unknown)."""
    if IS_MAC:
        try:
            fn = ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage
            fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
        except (OSError, AttributeError):
            return None

        def read_mac(pid: int) -> int | None:
            info = _RusageInfoV0()
            if fn(pid, 0, ctypes.byref(info)) != 0:
                return None
            return max(info.ri_resident_size, info.ri_phys_footprint)
        return read_mac

    page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

    def read_linux(pid: int) -> int | None:
        try:
            with open(f"/proc/{pid}/statm", "rb") as fh:
                return int(fh.read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            return None
    return read_linux


def _read_own_hwm() -> int:
    """Peak resident memory of this process (VmHWM, bytes; 0 if unknown)."""
    try:
        with open("/proc/self/status", "rb") as fh:
            for line in fh:
                if line.startswith(b"VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _make_hwm_reader():
    """Linux: pid -> peak resident memory of the program it runs now (VmHWM, bytes), None while it is still the
    copy of this process made by fork() (before exec) or when unknown.

    ru_maxrss cannot be used alone: Linux carries the peak of the pre-exec memory over exec(), so every child of
    a big parent process looks big (a 300 MB parent makes `pass` an MLE)."""
    if IS_MAC:
        return None
    try:
        own = Path("/proc/self/cmdline").read_bytes()
    except OSError:
        return None

    def read(pid: int) -> int | None:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                if fh.read() == own:
                    return None
            with open(f"/proc/{pid}/status", "rb") as fh:
                for line in fh:
                    if line.startswith(b"VmHWM:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None
    return read


class _Watchdog:
    """A single background thread that kills children exceeding their wall-clock or memory limit."""

    PERIOD = 0.02

    def __init__(self):
        self._cond = threading.Condition()
        self._jobs: dict[int, dict] = {}
        self._thread: threading.Thread | None = None
        self._rss = _make_rss_reader()
        self._hwm = _make_hwm_reader()

    def watch(self, pid: int, deadline: float, mem_bytes: int) -> dict:
        entry = {"deadline": deadline, "mem": mem_bytes, "reason": None, "hwm": 0}
        with self._cond:
            self._jobs[pid] = entry
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="run-watchdog", daemon=True)
                self._thread.start()
            self._cond.notify()
        return entry

    def unwatch(self, pid: int) -> None:
        with self._cond:
            self._jobs.pop(pid, None)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._jobs:
                    self._cond.wait()
                jobs = list(self._jobs.items())
            now = time.monotonic()
            for pid, entry in jobs:
                try:
                    if entry["reason"]:
                        continue
                    reason = None
                    if self._hwm is not None:
                        hwm = self._hwm(pid)
                        if hwm is not None and hwm > entry["hwm"]:
                            entry["hwm"] = hwm
                    if now > entry["deadline"]:
                        reason = "wall"
                    elif entry["mem"] and self._hwm is not None:
                        if entry["hwm"] > entry["mem"]:
                            reason = "mem"
                    elif entry["mem"] and self._rss is not None:
                        rss = self._rss(pid)
                        if rss is not None and rss > entry["mem"]:
                            reason = "mem"
                    if reason:
                        entry["reason"] = reason
                        _killpg(pid)
                except Exception:  # noqa: BLE001 - the watchdog must never die
                    pass
            time.sleep(self.PERIOD)


_WATCHDOG = _Watchdog()

# macOS charges every g++-built process ~10 MiB of max RSS (dyld patches the shared cache for the program's
# operator new/delete), a Linux judge ~1-3.5 MiB. MLE is decided on the difference (calibrated once).
LINUX_RSS_BASE_MB = 3.0
_rss_offset: list[float] = []
_rss_offset_lock = threading.Lock()


def _rss_offset_mb() -> float:
    if not IS_MAC:
        return 0.0
    with _rss_offset_lock:
        if not _rss_offset:
            base = 0.0
            try:
                SETTINGS.build_dir.mkdir(parents=True, exist_ok=True)
                src = SETTINGS.build_dir / "rss-probe.cpp"
                src.write_text("int main() { return 0; }\n")
                exe = SETTINGS.build_dir / f"rss-probe-{os.getpid()}"
                subprocess.run([SETTINGS.cxx, *base_cxx_flags(), "-o", str(exe), str(src)],
                               capture_output=True, check=True)
                p = _RusagePopen([str(exe)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                p.wait()
                base = p.rusage.ru_maxrss / (1024 * 1024) if p.rusage else 0.0
                exe.unlink(missing_ok=True)
            except (OSError, subprocess.CalledProcessError):
                pass
            _rss_offset.append(max(0.0, base - LINUX_RSS_BASE_MB))
        return _rss_offset[0]


def _wrap_with_limits(cmd: list[str], cpu_seconds: float, memory_mb: int, stack_mb: int | None = None) -> list[str]:
    """Apply rlimits via a tiny sh wrapper that exec()s the target (thread-safe, unlike preexec_fn).

    exec keeps the pid, so wait4() still reports the solution's own rusage.
    """
    hard_cpu = math.floor(cpu_seconds) + 1  # smallest whole second above the limit: TLE is decided by cpu > limit
    script = f"ulimit -t {hard_cpu} 2>/dev/null; ulimit -c 0 2>/dev/null; "
    # Output cap. Units are 512 B (dash) or 1 KiB (bash): either way the cap is a bit above OUT_CAP.
    script += f"ulimit -f {(OUT_CAP >> 9) + 64} 2>/dev/null; "
    if stack_mb:  # a probe of the default stack (Judge.ub_probe)
        script += f"ulimit -s {stack_mb * 1024} 2>/dev/null; "
    else:  # judges usually allow deep recursion; avoid false RE from a small local stack
        script += "ulimit -s hard 2>/dev/null || ulimit -s unlimited 2>/dev/null; "
    if not IS_MAC and memory_mb:  # RLIMIT_AS is not enforced on macOS; the watchdog polls RSS there
        script += f"ulimit -v {(memory_mb + 64) * 1024 * 4} 2>/dev/null; "
    script += 'exec "$@"'
    return ["/bin/sh", "-c", script, "sh", *cmd]


def _drain(proc: subprocess.Popen, entry: dict, r_out: int, r_err: int,
           hard_deadline: float) -> tuple[bytearray, int, bytes]:
    """Read stdout/stderr until EOF and reap the child: (first OUT_CAP+1 bytes of stdout, stdout size, stderr tail).
    A stdout longer than OUT_CAP gets the process group killed (OLE)."""
    out, size, err = bytearray(), 0, b""
    exited, next_poll = None, 0.0
    with selectors.DefaultSelector() as sel:
        sel.register(r_out, selectors.EVENT_READ, True)
        sel.register(r_err, selectors.EVENT_READ, False)
        while sel.get_map():
            for key, _ in sel.select(0.05):
                chunk = os.read(key.fd, 1 << 16)
                if not chunk:
                    sel.unregister(key.fd)
                elif key.data:
                    size += len(chunk)
                    if len(out) <= OUT_CAP:
                        out += chunk[:OUT_CAP + 1 - len(out)]
                    if size > OUT_CAP and entry["reason"] is None:
                        entry["reason"] = "ole"
                        _killpg(proc.pid)
                else:
                    err = (err + chunk)[-ERR_KEEP:]
            now = time.monotonic()
            if now >= next_poll:  # pipes still open: has the child itself exited (children of it hold them)?
                next_poll = now + 0.05
                if exited is None:
                    if _has_exited(proc.pid):
                        exited = now
                        _killpg(proc.pid)
                elif now - exited > 1.0:
                    break  # a process outside the group keeps the pipes open: stop reading
            if now > hard_deadline:  # the watchdog killed the group long ago and still no EOF: stop reading
                _killpg(proc.pid)
                break
    proc.wait()  # reaps with wait4() (rusage); proc.poll() would reap without it
    return out, size, err


def _has_exited(pid: int) -> bool:
    """Without reaping it (the final wait4() collects the rusage)."""
    if not hasattr(os, "waitid"):  # old Python on macOS: rely on EOF and the hard bound in _drain
        return False
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True  # already reaped
    except OSError:
        return False


def _solution_env() -> dict[str, str]:
    """clean_env() plus the settings that make local runs behave like the judge's (see py_int_max_str_digits)."""
    env = clean_env()
    if SETTINGS.py_int_max_str_digits != "":
        env["PYTHONINTMAXSTRDIGITS"] = SETTINGS.py_int_max_str_digits
    return env


def run_cmd(
    cmd: list[str],
    stdin: str,
    cpu_limit: float,
    memory_mb: int = 256,
    wall_limit: float | None = None,
    cwd: Path | None = None,
    stack_mb: int | None = None,
) -> RunResult:
    """Run `cmd` feeding `stdin`. TLE when CPU time > cpu_limit; MLE when max RSS > memory_mb. stack_mb: a stack
    limit instead of the largest one allowed."""
    wall_limit = wall_limit if wall_limit is not None else cpu_limit * 3 + 2
    mem_kill = ((memory_mb + 32) << 20) if memory_mb else 0
    with tempfile.TemporaryFile() as fin:
        fin.write(stdin.encode())
        fin.flush()
        fin.seek(0)
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
        start = time.monotonic()
        try:
            proc = _RusagePopen(_wrap_with_limits(cmd, cpu_limit, memory_mb, stack_mb), stdin=fin, stdout=w_out,
                                stderr=w_err, cwd=cwd, start_new_session=True, env=_solution_env())
        except BaseException:
            os.close(r_out)
            os.close(r_err)
            raise
        finally:
            os.close(w_out)
            os.close(w_err)
        entry = _WATCHDOG.watch(proc.pid, start + wall_limit, mem_kill)
        try:
            out, out_size, err = _drain(proc, entry, r_out, r_err, start + wall_limit + 5)
        finally:
            _WATCHDOG.unwatch(proc.pid)
            os.close(r_out)
            os.close(r_err)
        wall = time.monotonic() - start

    ru = proc.rusage
    cpu = (ru.ru_utime + ru.ru_stime) if ru else wall
    rss = (ru.ru_maxrss / (1024 * 1024) if IS_MAC else ru.ru_maxrss / 1024) if ru else 0.0
    if not IS_MAC and rss * (1 << 20) <= _read_own_hwm() + (1 << 20):
        # ru_maxrss may be this process's memory inherited through fork(): only a value above our own peak is
        # the child's; otherwise take the peak the watchdog read from the child itself (0 = too short to read)
        rss = entry["hwm"] / (1 << 20)
    code = proc.returncode
    reason = entry["reason"]

    hit_cpu_rlimit = code == -signal.SIGXCPU or (code == -signal.SIGKILL and reason is None
                                                 and cpu >= cpu_limit * 0.9)
    if cpu > cpu_limit or hit_cpu_rlimit:
        verdict = "TLE"
    elif reason == "wall":
        verdict = "WALL"
    elif reason == "mem" or (memory_mb and rss - _rss_offset_mb() > memory_mb):
        verdict = "MLE"
    elif reason == "ole" or code == -signal.SIGXFSZ or out_size > OUT_CAP:
        verdict = "OLE"
    elif code != 0:
        verdict = "RE"
    else:
        verdict = "OK"
    if verdict != "OK":
        out = out[:2000]  # only kept for diagnostics; a flood must not be copied around
    return RunResult(
        verdict=verdict,
        stdout=out.decode(errors="replace"),
        stderr=err.decode(errors="replace"),
        cpu=cpu,
        wall=wall,
        max_rss_mb=rss,
        exit_code=code,
    )


# ---------------------------------------------------------------- compilation

_compile_guard = threading.Lock()
_compile_locks: dict[Path, threading.Lock] = {}
COMPILE_NOTES: dict[str, str] = {}   # solution name -> which fallback made it compile

_PRAGMA_TARGET_RE = re.compile(rb"^[ \t]*#[ \t]*pragma[ \t]+GCC[ \t]+target\b.*$", re.M)
_ATTR_TARGET_RE = re.compile(rb"__attribute__\s*\(\(\s*target\s*\([^)]*\)\s*\)\)")


class CompileError(RuntimeError):
    pass


def base_cxx_flags(variant: str = "") -> list[str]:
    """variant "" is the normal build; "checked" adds libstdc++ bounds checks and "stack8m" keeps the default 8 MiB
    stack: probe builds that expose undefined behaviour (see Judge.ub_probe)."""
    flags = shlex.split(SETTINGS.cxx_flags)
    if not any(f.startswith("-ffp-contract") for f in flags):
        flags.append("-ffp-contract=off")  # aarch64 GCC fuses a*b+c by default; x86-64 judges (no -mfma) do not
    if IS_MAC and variant != "stack8m":
        flags.append("-Wl,-stack_size,0x10000000")  # 256 MiB main-thread stack (macOS caps `ulimit -s` at 64 MiB)
    if variant == "checked":
        flags.append("-D_GLIBCXX_ASSERTIONS")  # vector/string/array operator[] out of range -> abort with a message
    return flags


# GCC 14+ libstdc++ implements the <bit> helpers with generic builtins that reject signed arguments, so
# e.g. `__bit_width(long long)` stops compiling although older GCC (likely the judge's) accepts it. This macro,
# a documented libstdc++ opt-out, brings back the older library code paths.
_OLD_LIBSTDCXX = "-D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS"


def _attempts(src: bytes, variant: str = "") -> list[tuple[str, bytes, list[str]]]:
    """(label, source, flags) to try in order: as is; without x86-only target pragmas; with the older
    libstdc++ code paths; newer GNU standards (each also with the older code paths)."""
    base = base_cxx_flags(variant)
    clean = _ATTR_TARGET_RE.sub(b"", _PRAGMA_TARGET_RE.sub(b"", src))
    out = [("as-is", src, base)]
    if clean != src:
        out.append(("without-target-pragma", clean, base))
    out.append(("old-libstdc++", clean, base + [_OLD_LIBSTDCXX]))
    for std in ("gnu++17", "gnu++20", "gnu++23"):
        flags = [f for f in base if not f.startswith("-std=")] + [f"-std={std}"]
        out += [(std, clean, flags), (f"{std} old-libstdc++", clean, flags + [_OLD_LIBSTDCXX])]
    seen, uniq = set(), []
    for label, code, flags in out:
        key = (code, tuple(flags))
        if key not in seen:
            seen.add(key)
            uniq.append((label, code, flags))
    return uniq


def _lock_for(path: Path) -> threading.Lock:
    with _compile_guard:
        return _compile_locks.setdefault(path, threading.Lock())


def executable(sol: Solution, variant: str = "") -> list[str]:
    """Command line that runs the solution (compiling C++ once, cached by source and flags); `variant` selects a
    probe build (base_cxx_flags)."""
    if sol.lang == "py":
        # The 4300-digit int <-> str limit is set by the environment (PY_INT_MAX_STR_DIGITS, see _solution_env).
        return [SETTINGS.python, str(sol.path)]
    if sol.lang != "cpp":
        raise ValueError(f"unsupported language: {sol.lang}")
    src = sol.path.read_bytes()
    flags_key = " ".join(base_cxx_flags(variant))
    digest = hashlib.sha1(src + SETTINGS.cxx.encode() + flags_key.encode()).hexdigest()[:12]
    binary = SETTINGS.build_dir / f"{sol.name}{'-' + variant if variant else ''}-{digest}"
    with _lock_for(binary):
        if binary.exists():
            return [str(binary)]
        SETTINGS.build_dir.mkdir(parents=True, exist_ok=True)
        errors = []
        for label, code, flags in _attempts(src, variant):
            source = sol.path
            if code != src:
                source = SETTINGS.build_dir / f"{binary.name}-{label.replace(' ', '_')}.cpp"
                source.write_bytes(code)
            tmp = binary.with_name(f"{binary.name}.tmp{os.getpid()}-{threading.get_ident()}")
            res = subprocess.run([SETTINGS.cxx, *flags, "-o", str(tmp), str(source)], capture_output=True, text=True)
            if res.returncode == 0:
                os.replace(tmp, binary)
                if label != "as-is" and not variant:
                    COMPILE_NOTES[sol.name] = label
                return [str(binary)]
            errors.append(f"[{label}] {res.stderr[-2000:]}")
        raise CompileError(f"{sol.name}: " + errors[0][-3000:])


def gcov_binary() -> str | None:
    """The gcov matching the C++ compiler (g++-15 -> gcov-15), or None."""
    import shutil
    cxx = SETTINGS.cxx
    m = re.fullmatch(r"(.*?)g\+\+(-\d+)?", Path(cxx).name)
    names = [f"{m.group(1)}gcov{m.group(2) or ''}"] if m else []
    names.append("gcov")
    for name in names:
        cand = str(Path(cxx).with_name(name)) if os.sep in cxx else name
        found = shutil.which(cand)
        if found:
            return found
    return None


def coverage_build(sol: Solution) -> tuple[Path, list[str], Path] | None:
    """An -O0 --coverage build of a C++ solution in its own folder: (folder, command, source copy), or None."""
    if sol.lang != "cpp" or gcov_binary() is None:
        return None
    src = sol.path.read_bytes()
    folder = SETTINGS.build_dir / "cov" / f"{sol.name}-{hashlib.sha1(src + SETTINGS.cxx.encode()).hexdigest()[:12]}"
    exe, source = folder / "prog", folder / f"{sol.name}.cpp"
    with _lock_for(exe):
        if exe.exists():
            return folder, [str(exe)], source
        folder.mkdir(parents=True, exist_ok=True)
        source.write_bytes(_ATTR_TARGET_RE.sub(b"", _PRAGMA_TARGET_RE.sub(b"", src)))
        std = [f for f in shlex.split(SETTINGS.cxx_flags) if f.startswith("-std=")] or ["-std=c++17"]
        stack = ["-Wl,-stack_size,0x10000000"] if IS_MAC else []
        for flags in (std, std + [_OLD_LIBSTDCXX], ["-std=gnu++20", _OLD_LIBSTDCXX]):
            res = subprocess.run([SETTINGS.cxx, "-O0", "--coverage", *flags, *stack, "-o", "prog.tmp", source.name],
                                 cwd=folder, capture_output=True, text=True)
            if res.returncode == 0:
                os.replace(folder / "prog.tmp", exe)
                return folder, [str(exe)], source
    return None


_GCOV_LINE = re.compile(r"^\s*([^:]+):\s*(\d+):(.*)$")
_TRIVIAL = {"", "{", "}", "};", "else", "else {", "} else {", "} else"}


def uncovered_lines(build: tuple[Path, list[str], Path], tests: list[str], cpu_limit: float, memory_mb: int,
                    budget: float = 20.0) -> tuple[int, int, list[tuple[int, str]]] | None:
    """Run the coverage build on `tests` (within `budget` seconds): (tests run, executable lines, lines never
    executed as (line number, code)), or None."""
    folder, cmd, source = build
    gcov = gcov_binary()
    if gcov is None:
        return None
    with _lock_for(folder / "measure"):
        for f in list(folder.glob("*.gcda")) + list(folder.glob("*.gcov")):
            f.unlink()
        t0, ran = time.monotonic(), 0
        for test in tests:
            if time.monotonic() - t0 > budget:
                break
            run_cmd(cmd, test, cpu_limit=cpu_limit, memory_mb=memory_mb)
            ran += 1
        gcdas = list(folder.glob("*.gcda"))
        if not ran or not gcdas:
            return None
        for gcda in gcdas:
            subprocess.run([gcov, gcda.name], cwd=folder, capture_output=True, text=True, timeout=60)
        report = folder / f"{source.name}.gcov"
        if not report.exists():
            return None
        executable_lines, never = 0, []
        for line in report.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _GCOV_LINE.match(line)
            if not m or m.group(2) == "0":
                continue
            count, code = m.group(1).strip(), m.group(3).strip()
            if count == "-":
                continue
            executable_lines += 1
            if count in ("#####", "=====") and code not in _TRIVIAL and not code.startswith("//"):
                never.append((int(m.group(2)), code))
        return ran, executable_lines, never


def run_solution(sol: Solution, stdin: str, cpu_limit: float, memory_mb: int) -> RunResult:
    return run_cmd(executable(sol), stdin, cpu_limit=cpu_limit, memory_mb=memory_mb)
