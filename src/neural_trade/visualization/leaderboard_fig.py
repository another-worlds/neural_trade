"""The leaderboard figure (NT-031, D-014): configurations ranked by the dev-fold net Sharpe after
costs, with the table of every row below.

Bars (one lane per configuration, rank 1 at the top):

* the bar is the dev net Sharpe (the ranking column). Colour says eligibility, never a horizon
  (theme.py: SERIES[:3] are reserved for h0-h2): the winner in the status colour GOOD **with a star
  marker** and "winner" in its label; an eligible row in a neutral ink; a disqualified or not-comparable
  row dimmed **and hatched** ("/"), with "DISQUALIFIED" or "not comparable" in its label;
* both spreads where they exist, as separate whiskers: the fold sd (between dev-fold means, D-046's
  unit of inference) on the bar, in ink; the seed sd (mean over folds of the sd across a fold's seeds)
  just above it, in its own colour. A row with neither (one cell) says "no spread (1 cell)"; a row
  with no scored dev cell says so;
* the test-fold net Sharpe as an open diamond just below, labelled "test, not used for ranking" (D-020).

Every row label carries the cost profile its net Sharpe was computed with (and ``[r]`` when a recorded
rescore fed it, NT-171), and the subtitle states the board's profile (the header line of :func:`neural_trade.experiments.leaderboard.cost_header`).
The table keeps every column the leaderboard computes (D-014: no simplified tier); every cell is
wrapped to its column's character budget (``COLUMN_CHARS``) and the column widths, the row height and
the figure size follow from those budgets, so no text is cut off.

:func:`write_png` writes a PNG (kaleido when installed, else headless Microsoft Edge, as
``scripts/notebooks/render.py`` does); ``neural-trade leaderboard --out`` uses it.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import List, Optional, Sequence

from neural_trade.visualization import theme as T
from neural_trade.visualization.theme import apply

from neural_trade.experiments.leaderboard import (TABLE_HEADER, LeaderboardRow, board_notes, cost_header,
                                                  rescore_mark, row_name, table_cells)

logger = logging.getLogger(__name__)

# characters per line of each table column, in TABLE_HEADER order
COLUMN_CHARS = (10, 22, 24, 28, 30, 14, 14, 14, 14, 12, 44, 18, 14, 14, 14, 14, 30, 8, 12, 8, 10, 12, 20, 36)
CHAR_PX, CELL_PAD_PX, LINE_PX = 7.0, 16, 15     # generous for 11 px system-ui text
LANE_PX = 64                                   # one configuration's lane in the bar panel
MARGIN_B, MARGIN_R, GAP_PX = 30, 24, 95

ELIGIBLE = T.NEUTRAL
WINNER = T.GOOD
DISQUALIFIED = T.MUTED
FOLD_SD = T.INK
SEED_SD = T.OTHER_SERIES[1]
TEST_MARK = T.OTHER_SERIES[0]


def _fmt(v, fmt: str = "{:+.3f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def wrap_cell(text: str, width: int) -> List[str]:
    """The lines of one cell: split after '; ' (one guard-rail per line), then wrapped to ``width``
    characters, breaking a word longer than the line."""
    chunks = [c + (";" if i < len(text.split("; ")) - 1 else "") for i, c in enumerate(text.split("; "))]
    lines: List[str] = []
    for c in chunks:
        lines += textwrap.wrap(c, width=width, break_long_words=True, break_on_hyphens=False) or [""]
    return lines


def _escape(text: str) -> str:
    """'<' and '>' as entities (plotly reads a '<' as the start of a tag); nothing else changes."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _cell_html(lines: Sequence[str]) -> str:
    return "<br>".join(_escape(x) for x in lines)


def _label(r: LeaderboardRow, multi: bool = False) -> str:
    tags = []
    if r.is_winner:
        tags.append("winner")
    if r.disqualified:
        tags.append("DISQUALIFIED")
    if r.status != "failed" and not r.cost_comparable:
        tags.append("not comparable")
    cost = r.cost_profile.short() if r.cost_profile is not None else r.cost_text.split(":")[0]
    return (f"#{r.rank} {row_name(r, multi)} · {cost}{rescore_mark(r)}"
            + (f" [{', '.join(tags)}]" if tags else ""))


def leaderboard_figure(rows: Sequence[LeaderboardRow], *, title: Optional[str] = None, height: Optional[int] = None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    scenarios = list(dict.fromkeys(r.scenario for r in rows))
    multi = len(scenarios) > 1          # several scenarios on one board (NT-179): rows read "scenario / configuration"
    scenario = ", ".join(scenarios) if scenarios else "(no runs)"
    n = max(1, len(rows))
    # ---- table geometry from the character budgets
    chars = tuple(max(w, 40) if (i == 1 and multi) else w for i, w in enumerate(COLUMN_CHARS))
    header_lines = [wrap_cell(h, w) for h, w in zip(TABLE_HEADER, chars)]
    body = [[wrap_cell(v, w) for v, w in zip(table_cells(r, with_scenario=multi), chars)] for r in rows]
    col_px = [w * CHAR_PX + CELL_PAD_PX for w in chars]
    header_h = max(len(x) for x in header_lines) * LINE_PX + 12
    cell_h = max([len(c) for row in body for c in row] or [1]) * LINE_PX + 12
    table_px = header_h + cell_h * len(rows) + 10
    labels_by_rank = [_label(r, multi) for r in rows]
    margin_l = int(max([len(x) for x in labels_by_rank] or [10]) * CHAR_PX) + 24
    width = int(margin_l + sum(col_px) + MARGIN_R)
    bars_px = 70 + LANE_PX * n
    plot_h = bars_px + GAP_PX + table_px
    # title, the wrapped cost header, the legend, then the panel title: each on its own band
    # the board's notes (superseded cells, duplicates, mixed thresholds files: NT-168, NT-364) follow the cost header
    sub_lines = [x for text in (cost_header(rows), *board_notes(rows))
                 for x in textwrap.wrap(text, width=max(60, int((width - 40) / CHAR_PX)))]
    subtitle = "<br>".join(_escape(x) for x in sub_lines)
    title_px = 40 + 16 * len(sub_lines)
    margin_t = title_px + 70
    fig = make_subplots(rows=2, cols=1, row_heights=[bars_px, table_px], vertical_spacing=GAP_PX / plot_h,
                        specs=[[{"type": "xy"}], [{"type": "table"}]],
                        subplot_titles=("Dev-fold net Sharpe after costs (ranking column) with fold sd and seed sd "
                                        "-- test-fold Sharpe shown, not used for ranking",
                                        "Every row (guard-rails, cost profile, both roles' numbers, provenance)"))
    if not rows:
        T.note_on_empty(fig, "no runs in this scenario's index yet")
        return apply(fig, title=title or f"Leaderboard: {scenario}", height=height or 520)

    ordered = list(reversed(rows))          # rank 1 drawn at the top
    ys = list(range(len(ordered)))
    labels = [_label(r, multi) for r in ordered]

    def dev_v(r):
        v = r.dev.values.get("sharpe_net")
        return v if v is not None and v == v and abs(v) != float("inf") else None

    def hover(r):
        gr = "; ".join(f"{g.name} {'OK' if g.passed else 'FAIL'} ({g.detail})" for g in r.guard_rails) or "n/a"
        return (f"{row_name(r, multi)} (rank {r.rank}, {r.status})<br>dev net Sharpe {_fmt(r.dev.values.get('sharpe_net'))}{rescore_mark(r)} "
                f"(fold sd {_fmt(r.dev.spread.get('sharpe_net'), '{:.3f}')}, seed sd "
                f"{_fmt(r.dev.seed_spread.get('sharpe_net'), '{:.3f}')}, {r.dev.n_folds} folds x {r.dev.n_seeds} seeds, "
                f"{r.dev.n_rows} cells)<br>cost profile: {_escape(r.cost_text)}<br>guard-rails: {_escape(gr)}")

    classes = (("winner (top row passing every guard-rail)", lambda r: r.is_winner, WINNER, 0.9, ""),
               ("eligible", lambda r: not r.is_winner and not r.disqualified, ELIGIBLE, 0.75, ""),
               ("disqualified or not comparable (hatched)", lambda r: r.disqualified, DISQUALIFIED, 0.45, "/"))
    for name, pick, color, alpha, shape in classes:
        idx = [i for i, r in enumerate(ordered) if pick(r)]
        if not idx:
            continue
        fig.add_trace(go.Bar(
            y=[ys[i] for i in idx], x=[dev_v(ordered[i]) or 0.0 for i in idx], orientation="h", width=0.5,
            name=f"dev net Sharpe: {name}",
            marker=dict(color=T.rgba(color, alpha), line=dict(color=color, width=1.2),
                        pattern=dict(shape=shape, fgcolor=T.INK_2, size=7, solidity=0.25)),
            customdata=[hover(ordered[i]) for i in idx], hovertemplate="%{customdata}<extra></extra>"), 1, 1)

    def whisker(name, key, offset, color, symbol):
        idx = [i for i, r in enumerate(ordered) if dev_v(r) is not None and getattr(r.dev, key).get("sharpe_net")
               is not None]
        if not idx:
            return
        fig.add_trace(go.Scatter(
            y=[ys[i] + offset for i in idx], x=[dev_v(ordered[i]) for i in idx], mode="markers", name=name,
            marker=dict(symbol=symbol, size=12, color=color, line=dict(color=color, width=2)),
            error_x=dict(type="data", array=[getattr(ordered[i].dev, key)["sharpe_net"] for i in idx],
                         color=color, thickness=2, width=6, visible=True),
            customdata=[f"{row_name(ordered[i], multi)}: {name} {getattr(ordered[i].dev, key)['sharpe_net']:.3f}"
                        for i in idx], hovertemplate="%{customdata}<extra></extra>"), 1, 1)

    whisker("fold sd (between dev-fold means, D-046)", "spread", 0.0, FOLD_SD, "line-ns")
    whisker("seed sd (mean over folds of the sd across a fold's seeds)", "seed_spread", 0.3, SEED_SD, "line-ns")

    notes = [(i, "no spread (1 cell)" if r.dev.n_rows == 1 else f"no spread ({r.dev.n_rows} cells)")
             for i, r in enumerate(ordered) if dev_v(r) is not None and r.dev.spread.get("sharpe_net") is None
             and r.dev.seed_spread.get("sharpe_net") is None]
    notes += [(i, f"no scored dev cell ({r.status})") for i, r in enumerate(ordered) if dev_v(r) is None]
    if notes:
        fig.add_trace(go.Scatter(
            # in the (empty) seed-sd lane above the bar, written from the bar's end toward zero, so it
            # never sits on the hatching and never runs off the axis
            y=[ys[i] + 0.3 for i, _ in notes], x=[dev_v(ordered[i]) or 0.0 for i, _ in notes], mode="text",
            text=[f"  {t}  " for _, t in notes],
            textposition=["middle right" if (dev_v(ordered[i]) or 0.0) < 0 else "middle left" for i, _ in notes],
            textfont=dict(color=T.INK, size=11),
            name="spread note", showlegend=False, hoverinfo="skip"), 1, 1)

    win = [i for i, r in enumerate(ordered) if r.is_winner]
    if win:
        fig.add_trace(go.Scatter(
            y=[ys[i] for i in win], x=[dev_v(ordered[i]) or 0.0 for i in win], mode="markers",
            name="winner marker", marker=dict(symbol="star", size=18, color=WINNER, line=dict(color=T.INK, width=1)),
            hovertemplate="winner<extra></extra>"), 1, 1)

    test_idx = [i for i, r in enumerate(ordered) if r.test.values.get("sharpe_net") is not None]
    if test_idx:
        fig.add_trace(go.Scatter(
            y=[ys[i] - 0.3 for i in test_idx], x=[ordered[i].test.values["sharpe_net"] for i in test_idx],
            mode="markers", name="test net Sharpe (test, not used for ranking)",
            marker=dict(symbol="diamond-open", size=11, color=TEST_MARK, line=dict(width=2)),
            customdata=[f"{row_name(ordered[i], multi)}: test net Sharpe {_fmt(ordered[i].test.values['sharpe_net'])} "
                        f"({ordered[i].test.n_folds} folds / {ordered[i].test.n_rows} cells) -- test, not used for "
                        "ranking" for i in test_idx], hovertemplate="%{customdata}<extra></extra>"), 1, 1)
    fig.add_vline(x=0, line=dict(color=T.NEUTRAL, width=1, dash="6px,3px"), row=1, col=1)   # dotted = training (D-014)
    fig.update_yaxes(tickvals=ys, ticktext=labels, range=[-0.6, len(ordered) - 0.4], automargin=False, row=1, col=1)
    fig.update_xaxes(title_text="dev net Sharpe after costs (annualised)", row=1, col=1)
    fig.update_layout(barmode="overlay")

    row_colors = [T.rgba(T.MUTED, 0.18) if r.disqualified else (T.rgba(WINNER, 0.12) if r.is_winner
                  else "rgba(0,0,0,0)") for r in rows]
    fig.add_trace(go.Table(
        columnwidth=col_px,
        header=dict(values=[_cell_html(h) for h in header_lines], fill_color=T.SURFACE,
                    font=dict(color=T.INK, size=11), align="left", height=header_h),
        cells=dict(values=[[_cell_html(body[r][c]) for r in range(len(rows))] for c in range(len(TABLE_HEADER))],
                   fill_color=[row_colors] * len(TABLE_HEADER), font=dict(color=T.INK_2, size=11),
                   align="left", height=cell_h)), 2, 1)

    fig = apply(fig, title=title or f"Leaderboard: {scenario}", subtitle=subtitle,
                height=height or int(plot_h + margin_t + MARGIN_B))
    total_h = fig.layout.height
    fig.update_layout(width=width, margin=dict(l=margin_l, r=MARGIN_R, t=margin_t, b=MARGIN_B),
                      legend=dict(orientation="h", yref="container", y=1 - (title_px + 4) / total_h,
                                  yanchor="top", x=0.0, xanchor="left"))
    return fig


#: how long a headless-Edge screenshot may take to appear after the launcher returns, and how long its size must stay
#: unchanged before it counts as written (NT-427)
SCREENSHOT_WAIT_S = 30.0
SCREENSHOT_STABLE_S = 1.0
#: how long a temporary file the browser may still hold is retried before it is left behind
CLEANUP_WAIT_S = 10.0
EDGE_CANDIDATES = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                   r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")


def find_edge() -> Optional[str]:
    """The Microsoft Edge executable (PATH first, then its two install folders), or None."""
    return shutil.which("msedge") or shutil.which("msedge.exe") or next(
        (p for p in EDGE_CANDIDATES if Path(p).is_file()), None)


def wait_for_file(path, *, wait_s: float = SCREENSHOT_WAIT_S, stable_s: float = SCREENSHOT_STABLE_S,
                  poll_s: float = 0.1) -> bool:
    """Wait up to ``wait_s`` for ``path`` to exist with a size above 0 that stays unchanged for ``stable_s``. True
    when it did; the wait is bounded, so a browser that never writes costs at most ``wait_s``."""
    path = Path(path)
    t0 = time.monotonic()
    last, since = -1, t0
    while True:
        now = time.monotonic()
        try:
            size = path.stat().st_size if path.is_file() else 0
        except OSError:
            size = 0
        if size != last:
            last, since = size, now
        elif size > 0 and now - since >= stable_s:
            return True
        if now - t0 >= wait_s:
            return False
        time.sleep(poll_s)


def remove_when_free(path, *, wait_s: float = CLEANUP_WAIT_S, poll_s: float = 0.25) -> bool:
    """Delete a file or folder that a browser may still hold (Windows refuses to delete an open file), retrying for up
    to ``wait_s``. True when it is gone; never raises."""
    path = Path(path)
    t0 = time.monotonic()
    while True:
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except OSError:
            pass
        if not path.exists():
            return True
        if time.monotonic() - t0 >= wait_s:
            logger.debug("temporary path still held after %.0f s, left behind: %s", wait_s, path)
            return False
        time.sleep(poll_s)


def _windows_processes():
    """(pid, image name) of every process, from one toolhelp snapshot: milliseconds, no command lines read."""
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)                       # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        raise OSError("no process snapshot")
    try:
        entry = _Entry()
        entry.dwSize = ctypes.sizeof(_Entry)
        more = k32.Process32FirstW(wintypes.HANDLE(snap), ctypes.byref(entry))
        while more:
            yield int(entry.th32ProcessID), entry.szExeFile
            more = k32.Process32NextW(wintypes.HANDLE(snap), ctypes.byref(entry))
    finally:
        k32.CloseHandle(wintypes.HANDLE(snap))


def _windows_command_line(pid: int) -> Optional[str]:
    """The command line of one process (NtQueryInformationProcess, class 60), or None when it cannot be read."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    handle = k32.OpenProcess(0x1000, False, int(pid))                 # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        query = ctypes.WinDLL("ntdll").NtQueryInformationProcess
        size = wintypes.ULONG(0)
        query(wintypes.HANDLE(handle), 60, None, 0, ctypes.byref(size))  # asks for the size
        if not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if query(wintypes.HANDLE(handle), 60, buf, size, ctypes.byref(size)) != 0:
            return None

        class _Unicode(ctypes.Structure):
            _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                        ("Buffer", ctypes.c_void_p)]

        text = _Unicode.from_buffer(buf)
        return ctypes.wstring_at(text.Buffer, text.Length // 2) if text.Buffer and text.Length else None
    finally:
        k32.CloseHandle(wintypes.HANDLE(handle))


def _command_lines(names=None):
    """(pid, command line) of the processes this user can read, as an iterator; on Windows only those whose image name
    is in ``names`` (case-insensitive) when given.

    Windows: one toolhelp snapshot (pid and image name, milliseconds), then the command line of the named processes
    only (NT-462 repair: psutil read all 799 command lines in 162-250 s on the loaded machine); a CIM query through
    PowerShell when that fails. Elsewhere /proc (Linux) or ``ps`` (other POSIX), where ``names`` is not used."""
    if os.name == "nt":
        wanted = {n.lower() for n in names} if names else None
        try:
            for pid, image in list(_windows_processes()):
                if wanted is None or image.lower() in wanted:
                    cmd = _windows_command_line(pid)
                    if cmd:
                        yield pid, cmd
            return
        except Exception:  # no snapshot: the slower CIM listing
            logger.debug("no toolhelp snapshot; listing through CIM", exc_info=True)
        ps = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-CimInstance Win32_Process | "
              "Select-Object ProcessId, Name, CommandLine | ConvertTo-Json -Compress")
        try:
            raw = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                                 timeout=60).stdout.decode("utf-8", "replace")
            rows = json.loads(raw or "[]")
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        for row in rows if isinstance(rows, list) else [rows]:
            if row.get("CommandLine") and (wanted is None or str(row.get("Name", "")).lower() in wanted):
                yield int(row["ProcessId"]), row["CommandLine"]
        return
    if Path("/proc").is_dir():
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
                except OSError:
                    continue
                if cmd:
                    yield int(d.name), cmd
        return
    try:
        out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True,
                             timeout=30).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit():
            yield int(pid), cmd


def processes_holding(token: str, *, names=None) -> List[int]:
    """The ids of the processes whose command line contains ``token`` (case-insensitive), this one excluded; on
    Windows only among the processes whose image name is in ``names``, when given (see :func:`_command_lines`)."""
    token, me = str(token).lower(), os.getpid()
    if not token.strip():
        return []                                      # an empty token would match every process
    return [pid for pid, cmd in _command_lines(names) if pid != me and token in cmd.lower()]


def _kill(pid: int) -> None:
    """Stop one process; never raises (it may be gone already, or not ours to stop). Windows: TerminateProcess
    (``os.kill`` raises SystemError there for some processes)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            handle = k32.OpenProcess(0x0001, False, int(pid))          # PROCESS_TERMINATE
            if handle:
                try:
                    k32.TerminateProcess(wintypes.HANDLE(handle), 1)
                finally:
                    k32.CloseHandle(wintypes.HANDLE(handle))
        else:
            os.kill(pid, 9)
    except Exception:
        logger.debug("could not stop process %s", pid, exc_info=True)


#: how long a process just stopped is given to end before it counts as still running
KILL_GRACE_S = 2.0


def _start_mark(pid: int):
    """When process ``pid`` started (an opaque value), to tell it from a later process that reuses its id; None when
    it is gone or the system gives no cheap answer (then a reused id counts as the same process)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            handle = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            try:
                created, t1, t2, t3 = (wintypes.FILETIME() for _ in range(4))
                code = wintypes.DWORD()
                if not k32.GetExitCodeProcess(wintypes.HANDLE(handle), ctypes.byref(code)) or code.value != 259:
                    return None                                         # 259 = STILL_ACTIVE
                k32.GetProcessTimes(wintypes.HANDLE(handle), ctypes.byref(created), ctypes.byref(t1),
                                    ctypes.byref(t2), ctypes.byref(t3))
                return (created.dwHighDateTime << 32) | created.dwLowDateTime
            finally:
                k32.CloseHandle(wintypes.HANDLE(handle))
        stat = Path(f"/proc/{int(pid)}/stat")
        if stat.is_file():
            fields = stat.read_text().rsplit(")", 1)[1].split()
            return None if fields[0] == "Z" else int(fields[19])     # state, then field 22: the start time
        os.kill(int(pid), 0)
        return 0                                                       # alive; no start time without /proc
    except Exception:
        return None


def _still_running(pid: int, mark) -> bool:
    """Is the process that had ``mark`` (from :func:`_start_mark`) still running under ``pid``? A cheap check by id:
    no listing of every process."""
    now = _start_mark(pid)
    return now is not None and (mark is None or now == mark)


def stop_profile_processes(profile, *, wait_s: float = CLEANUP_WAIT_S, poll_s: float = 0.1, names=None) -> bool:
    """Stop every process whose command line carries the browser profile folder ``profile`` (NT-462): the headless
    browser and its children, which outlive the launcher. Nothing else is touched: the folder is unique to one call,
    and processes are matched by it, never by the program's name. True when none of them is left; never raises.

    Every process a listing finds is stopped at least once, however long the listing took: ``wait_s`` bounds the
    retries, not the first attempt (on a loaded Windows machine one listing has taken over 10 s). After a stop the
    found ids are checked one by one, which is cheap; the listing is repeated only while time is left (a child may
    have started while its parent was being stopped). An id is told from a later process that reuses it by the
    process's start time (Windows, Linux); on other systems a reused id would count as still running. ``names``: the
    image names to look among (Windows; :func:`processes_holding`)."""
    t0 = time.monotonic()
    found: dict = {}                                    # pid -> start mark, every process stopped so far
    while True:
        try:
            pids = processes_holding(str(Path(profile)), names=names)
        except Exception:  # a listing that fails must not turn a picture into an error
            logger.debug("could not list the processes of %s", profile, exc_info=True)
            if not found:
                return False                            # nothing known: cannot say none is left
            pids = []
        new = [pid for pid in pids if pid not in found or _still_running(pid, found[pid])]
        for pid in new:
            found.setdefault(pid, _start_mark(pid))
            _kill(pid)
        # a stop takes effect a moment later (SIGKILL is delivered asynchronously): a stopped process gets
        # KILL_GRACE_S to end even when the deadline has passed
        until = max(t0 + wait_s, time.monotonic() + KILL_GRACE_S) if new else t0 + wait_s
        while any(_still_running(pid, mark) for pid, mark in found.items()) and time.monotonic() < until:
            time.sleep(poll_s)
        alive = [pid for pid, mark in found.items() if _still_running(pid, mark)]
        if alive:
            if time.monotonic() - t0 < wait_s:
                continue
            logger.warning("%d browser process(es) of %s still alive after %.0f s: %s", len(alive), profile,
                           time.monotonic() - t0, alive)
            return False
        if not new or time.monotonic() - t0 >= wait_s:
            return True                                 # everything found is stopped (no time left to list again)
        time.sleep(poll_s)


class _KillJob:
    """A Windows job object that stops every process in it when it is terminated or closed (NT-462).

    The launcher is started suspended, put into the job, then resumed, so every process it starts, and every process
    those start, is in the job before any of its code runs (job membership is inherited). :meth:`terminate` stops them
    all at once, wherever they are in the tree, whether their parent is still alive or not; closing the job does the
    same (``KILL_ON_JOB_CLOSE``), also when this interpreter dies. Built only on Windows; :meth:`create` returns None
    elsewhere or when a call fails, and the caller falls back to :func:`stop_profile_processes`."""

    CREATE_SUSPENDED = 0x4

    def __init__(self, handle):
        self.handle = handle

    @classmethod
    def create(cls) -> "Optional[_KillJob]":
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            class _Basic(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class _Extended(ctypes.Structure):
                _fields_ = [("Basic", _Basic), ("IoInfo", ctypes.c_uint64 * 6),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return None
            info = _Extended()
            info.Basic.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(wintypes.HANDLE(job))
                return None
            return cls(job)
        except Exception:  # no job: the profile scan still stops the browser
            logger.debug("could not create a job object", exc_info=True)
            return None

    def adopt_and_resume(self, proc) -> bool:
        """Put the suspended ``proc`` into the job and let it run. True when it is in the job; it runs either way."""
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = wintypes.HANDLE(int(proc._handle))
        adopted = bool(k32.AssignProcessToJobObject(wintypes.HANDLE(self.handle), handle))
        if ctypes.WinDLL("ntdll").NtResumeProcess(handle) != 0:
            raise OSError("could not resume the Edge launcher")
        return adopted

    def terminate(self) -> None:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.TerminateJobObject(wintypes.HANDLE(self.handle), 1)
        k32.CloseHandle(wintypes.HANDLE(self.handle))
        self.handle = None


def edge_screenshot(edge, html_path, png, *, width: int, height: int, tries: int = 3,
                    wait_s: float = SCREENSHOT_WAIT_S, stable_s: float = SCREENSHOT_STABLE_S,
                    cleanup_s: float = CLEANUP_WAIT_S, timeout_s: float = 120.0) -> bool:
    """Screenshot ``html_path`` to ``png`` with headless Microsoft Edge; True when the PNG exists (NT-427).

    On this machine the ``msedge.exe`` launcher returns within about 0.05 s and hands the page to a browser process,
    which writes the PNG about 1-2 s later (NT-417). So the PNG is waited for (:func:`wait_for_file`, bounded by
    ``wait_s``), and the fresh ``--user-data-dir`` profile is deleted only after the launcher has exited and the
    browser has released it (:func:`remove_when_free`). A running Edge would take over a call without its own profile
    and write nothing. The browser outlives the launcher, so when the call returns or raises (the picture written,
    none in time, an interrupt) every process whose command line carries this call's profile folder is stopped first
    (NT-462). On Windows every process the launcher starts runs in a job object of this call (:class:`_KillJob`),
    which is terminated, and no process is listed. Elsewhere, or when a job cannot be made, the processes of the
    launcher's image name whose command line carries the profile folder are stopped (:func:`stop_profile_processes`).
    The profile folder's removal is retried for ``cleanup_s``; a terminated browser that still holds it after that
    (minutes on a loaded machine) leaves it to :func:`remove_leftover_profiles`. Other Edge processes, and other
    calls' browsers, are never touched. ``edge`` is the executable, or a command list (tests pass a stub browser).
    The caller owns ``html_path`` and deletes it after this returns (with :func:`remove_when_free`). For many
    pictures, one browser for all of them is far cheaper (``scripts/notebooks/render.py``)."""
    png = Path(os.path.abspath(png))   # the browser has a working directory of its own (NT-462)
    cmd0 = [edge] if isinstance(edge, (str, Path)) else list(edge)
    for _ in range(tries):
        png.unlink(missing_ok=True)
        profile = Path(tempfile.mkdtemp(prefix="edge_profile_", dir=png.parent))
        proc, job = None, _KillJob.create()
        try:
            proc = subprocess.Popen(cmd0 + ["--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                                            "--no-default-browser-check", "--disable-extensions",
                                            f"--user-data-dir={profile}", f"--window-size={width},{height}",
                                            "--virtual-time-budget=8000", f"--screenshot={png}",
                                            Path(html_path).resolve().as_uri()],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=_KillJob.CREATE_SUSPENDED if job is not None else 0)
            if job is not None and not job.adopt_and_resume(proc):
                logger.debug("the Edge launcher is not in the job; its browser is stopped by its profile")
                job.terminate()
                job = None
            ok = wait_for_file(png, wait_s=wait_s, stable_s=stable_s)
        except OSError as exc:
            logger.warning("headless Edge did not start (%s): %r", edge, exc)
            ok = False
        finally:
            try:
                if job is not None:
                    job.terminate()                 # the launcher, the browser and all of theirs, at once
                if proc is not None and proc.poll() is None:
                    proc.kill()                     # the launcher is ours; it should have exited long ago
                    try:
                        proc.wait(timeout=timeout_s)
                    except subprocess.TimeoutExpired:
                        logger.warning("the Edge launcher (pid %s) did not end after kill", proc.pid)
            finally:
                if job is None:                     # no job: find the call's processes by its profile folder
                    stop_profile_processes(profile, wait_s=cleanup_s, names={Path(str(cmd0[0])).name})
                # with a job every process of the call is already stopped, so no listing: a terminated browser can
                # take minutes to tear down on a loaded machine and holds the folder meanwhile; the removal is
                # retried for cleanup_s and a folder still held is left to remove_leftover_profiles
                if not remove_when_free(profile, wait_s=cleanup_s):
                    logger.debug("the profile %s is still held; left for a later sweep", profile)
        if ok:
            return True
    return False


def remove_leftover_profiles(folder, *, wait_s: float = 2.0) -> int:
    """Delete the ``edge_profile_*`` folders that :func:`edge_screenshot` (or a render's browser) left in ``folder``
    because a terminated browser still held them (NT-462). Each is retried for ``wait_s``; one still held stays. Only
    this module's own folder names are touched. Returns how many are left."""
    left = 0
    for path in Path(folder).glob("edge_profile_*"):
        if path.is_dir() and not remove_when_free(path, wait_s=wait_s):
            left += 1
    return left


def write_png(fig, png, *, tries: int = 3, edge=None, wait_s: float = SCREENSHOT_WAIT_S) -> bool:
    """Write ``fig`` to ``png``: kaleido when installed, else headless Microsoft Edge (Windows), through
    :func:`edge_screenshot`, which waits for the browser's file (NT-427). True when the PNG exists; False (and a
    warning) when neither is available or no screenshot appeared within ``wait_s`` per try. ``edge``: the Edge
    executable or a command (default: :func:`find_edge`)."""
    png = Path(png).resolve()
    if edge is None:
        try:
            import kaleido  # noqa: F401
        except ImportError:
            pass
        else:
            fig.write_image(str(png))
            return png.is_file()
        edge = find_edge()
    if edge is None:
        logger.warning("leaderboard PNG not written (%s): neither kaleido nor Microsoft Edge is available", png)
        return False
    width, height = int(fig.layout.width or 1500), int(fig.layout.height or 600)
    html_path = png.with_suffix(".png.html")
    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True, default_width=f"{width}px",
                   config={"displayModeBar": False})
    try:
        if edge_screenshot(edge, html_path, png, width=width + 20, height=height + 20, tries=tries, wait_s=wait_s):
            return True
        logger.warning("leaderboard PNG not written (%s): Edge produced no screenshot", png)
        return False
    finally:
        remove_when_free(html_path)


def leaderboard(data, config=None, **kw):
    """``data``: the list of ``experiments.leaderboard.LeaderboardRow`` (Visualizations registry)."""
    return leaderboard_figure(data, **kw)


__all__ = ["COLUMN_CHARS", "edge_screenshot", "find_edge", "leaderboard", "leaderboard_figure",
           "remove_leftover_profiles", "remove_when_free", "wait_for_file", "wrap_cell", "write_png"]
