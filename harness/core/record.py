"""Result folders and the run-record schema.

One writer for every experiment's output, so results are comparable
across family folders and any derived quantity can be recomputed offline without a
re-run.

Layout, one folder per family folder and nothing outside it::

    results/loops/<folder>/
      config.json        every parameter, model tag, num_ctx, sampling params,
                         seed list, bin edges, git commit, start and end time
      proposals.jsonl    one row per proposal, the raw record
      rounds.jsonl       one row per round per seed
      curves.json        per-bin p, g, ell, alpha, beta, rho_g, rho_e_bar, counts
      summary.json       the quantities the folder asks for, mean and sd
      figures/           any plot this folder produces
      README.md          what was run, what came out, what to look at next

Several scenarios of one family folder become its subfolders.

Nothing here reads an older layout.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from harness.paths import LOOPS, REPO

RESULTS_ROOT = LOOPS

# Minimum keys on a proposal row. Everything downstream is recomputed from these,
# so a row missing one of them cannot be re-binned offline.
PROPOSAL_KEYS = (
    "seed", "round", "q_before", "delta", "q_after", "improving", "trigger",
    "condition", "mechanism", "model",
)


class ResultFolderExists(RuntimeError):
    """A finished run is never silently overwritten."""


def git_commit() -> Dict[str, Any]:
    """Commit and dirty flag, so a number can be traced to the code that made it."""
    root = REPO
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status)}


@dataclass
class RunFolder:
    """One family folder, or one scenario inside it.

    Parameters
    ----------
    issue_number:
        Unused, kept so that every runner calls this the same way.
    short_name:
        The folder's name, the runner's ``--family``.
    condition:
        Optional subfolder, for one scenario of a multi-scenario folder.
    overwrite:
        The only way past the guard on a folder that already holds a
        ``summary.json``.
    resume:
        Keep the rows already written and carry on appending to them. Mutually
        exclusive with ``overwrite``: one discards the earlier work and the other
        continues it, so asking for both is always a mistake.
    root:
        Overridable for tests.

    Appends are guarded by a lock, so several worker threads writing different
    seeds cannot interleave halves of two rows into one torn line.
    """

    issue_number: int | None
    short_name: str
    condition: Optional[str] = None
    overwrite: bool = False
    resume: bool = False
    root: Path = RESULTS_ROOT
    path: Path = field(init=False)
    _t0: float = field(init=False, repr=False)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.overwrite and self.resume:
            raise ValueError(
                "overwrite discards the rows already written and resume "
                "continues them, so the two cannot both be asked for.")
        base = Path(self.root) / self.short_name
        self.path = base / self.condition if self.condition else base
        if ((self.path / "summary.json").exists()
                and not self.overwrite and not self.resume):
            raise ResultFolderExists(
                f"{self.path} already holds a summary.json. Pass overwrite=True "
                f"to discard a finished run, resume=True to continue it, or use "
                f"a different scenario name.")
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "figures").mkdir(exist_ok=True)
        print(f"the rows of this run go to {self.path.resolve()}", flush=True)
        if self.overwrite:
            # Discard the previous run's rows. Appending to them would silently
            # mix two runs in one file, and the mixture looks like one run.
            for name in ("proposals.jsonl", "rounds.jsonl", "calls.jsonl",
                         "summary.json", "curves.json"):
                (self.path / name).unlink(missing_ok=True)
        self._t0 = time.time()
        self._lock = threading.Lock()

    # ------------------------------------------------------------ writing --
    def write_config(self, **params: Any) -> Path:
        cfg = dict(params)
        cfg.update({
            "issue_number": self.issue_number,
            "short_name": self.short_name,
            "condition": self.condition,
            "git": git_commit(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._t0)),
        })
        return self._dump("config.json", cfg)

    def append_proposal(self, row: Dict[str, Any]) -> None:
        missing = [k for k in PROPOSAL_KEYS if k not in row]
        if missing:
            raise ValueError(f"proposal row missing {missing}")
        self._append("proposals.jsonl", row)

    def append_round(self, row: Dict[str, Any]) -> None:
        self._append("rounds.jsonl", row)

    def append_call(self, row: Dict[str, Any]) -> None:
        """One model call, with its full output, into ``calls.jsonl``.

        Every call is logged, the failed ones included, so a scenario can be
        audited afterwards without a re-run. The prompts are stored too, which is
        what makes the held-out-quality audit possible by grep.
        """
        self._append("calls.jsonl", row)

    def write_curves(self, curves: Any) -> Path:
        return self._dump("curves.json", curves)

    def write_summary(self, summary: Dict[str, Any]) -> Path:
        out = dict(summary)
        out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out["elapsed_s"] = round(time.time() - self._t0, 1)
        return self._dump("summary.json", out)

    def write_readme(self, text: str) -> Path:
        p = self.path / "README.md"
        p.write_text(text.rstrip() + "\n", encoding="utf-8")
        return p

    def figure_path(self, name: str) -> Path:
        return self.path / "figures" / name

    # ------------------------------------------------------------ reading --
    def read_proposals(self) -> List[Dict[str, Any]]:
        return read_jsonl_tolerant(self.path / "proposals.jsonl")[0]

    def read_rounds(self) -> List[Dict[str, Any]]:
        return read_jsonl_tolerant(self.path / "rounds.jsonl")[0]

    def read_calls(self) -> List[Dict[str, Any]]:
        return read_jsonl_tolerant(self.path / "calls.jsonl")[0]

    def read_config(self) -> Dict[str, Any]:
        return json.loads((self.path / "config.json").read_text())

    def read_summary(self) -> Dict[str, Any]:
        return json.loads((self.path / "summary.json").read_text())

    def read_curves(self) -> Any:
        return json.loads((self.path / "curves.json").read_text())

    # ------------------------------------------------------------ private --
    def _dump(self, name: str, obj: Any) -> Path:
        p = self.path / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=_jsonable), encoding="utf-8")
        os.replace(tmp, p)
        return p

    def _append(self, name: str, row: Dict[str, Any]) -> None:
        """One row, flushed to disk before returning.

        A multi-hour run must be resumable from whatever reached the disk, so a
        row is durable as soon as its round finishes rather than at the end of
        the run. The lock keeps two seed workers from tearing a line.
        """
        line = json.dumps(row, default=_jsonable) + "\n"
        with self._lock:
            with open(self.path / name, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    # ------------------------------------------------------------- resume --
    def repair(self, name: str) -> List[str]:
        """Rewrite a JSONL file keeping only the lines that parse.

        A run killed mid-write leaves a partial final line with no newline, so
        the next append would join onto it and produce a second unparseable
        line. Dropping the bad line is therefore not enough: the file has to be
        rewritten before anything more is appended. Returns a note per line
        dropped, which the caller records rather than swallows.
        """
        p = self.path / name
        # Only the active file can carry a torn line. A part is written once by
        # the packing step from rows that already parsed, is never appended to,
        # and rewriting one here would duplicate its rows into the active file.
        size = p.stat().st_size if p.exists() else 0
        rows, notes = read_jsonl_tolerant(p, parts=False)
        if not notes:
            return []
        with self._lock:
            # Two jobs may share a scenario (the task list split in halves):
            # the rewrite uses a tmp name of its own, and it is abandoned when the file
            # grew since it was read, since the torn line is then another job's row in
            # flight and the rewrite would drop what it appended meanwhile.
            tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
            with open(tmp, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, default=_jsonable) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            if p.exists() and p.stat().st_size != size:
                os.remove(tmp)
                return []
            try:
                os.replace(tmp, p)
            except FileNotFoundError:
                return []
        return notes

    def resume_state(self, key: str = "seed",
                     index: str = "round") -> Tuple[Dict[Any, Dict[str, Any]], List[str]]:
        """Highest recorded row per seed in ``rounds.jsonl``, for restarting.

        Returns ``(last_row_by_seed, notes)``. A seed with no rows is absent from
        the mapping and starts fresh. Any line that did not parse is dropped, the
        file is repaired so the next append lands on a clean line, and the drop
        is reported in ``notes``.
        """
        notes = self.repair("rounds.jsonl")
        notes += self.repair("calls.jsonl")
        rows, _ = read_jsonl_tolerant(self.path / "rounds.jsonl")
        last: Dict[Any, Dict[str, Any]] = {}
        for r in rows:
            k = r.get(key)
            if k is None or index not in r:
                continue
            if k not in last or r[index] > last[k][index]:
                last[k] = r

        # rounds.jsonl is written before proposals.jsonl, so a kill in between
        # leaves one round without its proposal row. Rebuilding the proposals
        # from the rounds keeps the two files exactly consistent, which they
        # must be, since every curve is estimated from proposals.jsonl and every
        # resume decision is taken from rounds.jsonl.
        notes += self._rebuild_proposals(rows)
        return last, notes

    def _rebuild_proposals(self, rounds: List[Dict[str, Any]]) -> List[str]:
        self.repair("proposals.jsonl")
        have, _ = read_jsonl_tolerant(self.path / "proposals.jsonl")
        want = [r for r in rounds if r.get("proposed", True)]
        if len(have) == len(want):
            return []
        p = self.path / "proposals.jsonl"
        with self._lock:
            tmp = p.with_suffix(p.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for r in want:
                    fh.write(json.dumps(r, default=_jsonable) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
        return [f"proposals.jsonl rebuilt from rounds.jsonl: {len(have)} rows "
                f"on disk against {len(want)} proposed rounds"]

    def counts_by(self, name: str, *keys: str) -> Dict[Tuple[Any, ...], int]:
        """How many rows of ``name`` already exist per key tuple.

        The level probe resumes by topping each ``(seed, level)`` cell back up to
        its target, which needs the counts and not a round index. The file is
        repaired first, so a torn final line is not counted and is not appended
        onto.
        """
        self.repair(name)
        rows, _ = read_jsonl_tolerant(self.path / name)
        out: Dict[Tuple[Any, ...], int] = {}
        for r in rows:
            k = tuple(r.get(x) for x in keys)
            out[k] = out.get(k, 0) + 1
        return out


def _jsonable(obj: Any) -> Any:
    """numpy scalars and arrays, so a caller never has to remember to convert."""
    if hasattr(obj, "item") and getattr(obj, "size", None) == 1:
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def parts_of(path: Path) -> List[Path]:
    """Every file holding the rows of ``path``, in order.

    A rows file too large for a repository is split into
    ``<name>.partNNN.jsonl`` beside it by ``harness/tools/split_rows.py``, and a
    later run appends to ``<name>.jsonl`` again. The rows are therefore the
    parts in numeric order followed by that file, and a folder that was never
    split returns the single file.
    """
    path = Path(path)
    base = path.with_suffix("")
    files = sorted(base.parent.glob(f"{base.name}.part*.jsonl"))
    if path.exists():
        files.append(path)
    return files


def read_jsonl_tolerant(path: Path, parts: bool = True
                        ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every row that parses, plus a note for every line that does not.

    A run killed mid-append leaves a truncated final line. Dropping it and
    saying so is right; raising would make a recoverable run unrecoverable, and
    silently ignoring it would hide a genuinely corrupt file.
    """
    files = parts_of(path) if parts else ([Path(path)] if Path(path).exists() else [])
    if not files:
        return [], []
    rows: List[Dict[str, Any]] = []
    notes: List[str] = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            lines = fh.readlines()
        for i, line in enumerate(lines):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                where = "last" if i == len(lines) - 1 else f"line {i + 1}"
                notes.append(f"{f.name}: dropped unparseable {where} line "
                             f"({exc.msg}); resuming from the previous round")
    return rows, notes


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    files = parts_of(path)
    if not files:
        return iter(())

    def gen() -> Iterator[Dict[str, Any]]:
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
    return gen()


def load(folder: Path | str) -> Dict[str, Any]:
    """Read a finished folder back, whatever wrote it."""
    folder = Path(folder)
    out: Dict[str, Any] = {"path": folder}
    for name, key in (("config.json", "config"), ("summary.json", "summary"),
                      ("curves.json", "curves")):
        p = folder / name
        out[key] = json.loads(p.read_text()) if p.exists() else None
    out["proposals"] = list(read_jsonl(folder / "proposals.jsonl"))
    out["rounds"] = list(read_jsonl(folder / "rounds.jsonl"))
    out["calls"] = list(read_jsonl(folder / "calls.jsonl"))
    return out


def proposal_row(*, seed: int, round: int, q_before: float, delta: float,
                 q_after: float, trigger: int, condition: str, mechanism: str,
                 model: str, **extra: Any) -> Dict[str, Any]:
    """Build a schema-complete proposal row.

    ``delta`` is the **true** change, from the scoring script, filled in by the
    harness after the fact. It is never visible to either role. ``improving`` is
    derived here so the sign convention cannot drift between call sites: the
    paper counts a proposal that changes nothing as declining, with harm zero.
    """
    row = {
        "seed": seed, "round": round, "q_before": q_before, "delta": delta,
        "q_after": q_after, "improving": bool(delta > 0), "trigger": int(trigger),
        "condition": condition, "mechanism": mechanism, "model": model,
    }
    row.update(extra)
    return row


def call_row(*, role: str, system: str, user: str, reply, client=None,
             seed: Optional[int] = None, round: Optional[int] = None,
             condition: str = "", error: Optional[str] = None,
             **extra: Any) -> Dict[str, Any]:
    """A full record of one model call, for ``calls.jsonl``.

    ``role`` is ``generator`` or ``evaluator``. ``reply`` is an ``OllamaReply``,
    or ``None`` when the call failed, in which case ``error`` carries the reason.

    ``client`` may be ``None``. Not every role in a loop is a model: a gate that
    decides by running a simulation, or by running the tests it can see, makes a
    real decision that belongs in the record and has no model, no tokens and no
    sampling settings to report. Requiring a client here would either lose those
    rows or force a fake one, and a fake would put invented model metadata into
    the audit trail.

    On reasoning tokens: Ollama reports ``eval_count`` as the **total** output
    tokens, thinking and answer together, and gives no separate thinking count.
    The thinking text itself is returned, so its character count is recorded and
    a token estimate is derived from it. Both are stored, and the estimate is
    marked as an estimate.
    """
    row: Dict[str, Any] = {
        "role": role, "seed": seed, "round": round, "condition": condition,
        "model": getattr(client, "model", None),
        "base_url": getattr(client, "base_url", None),
        "num_ctx": getattr(client, "num_ctx", None),
        "temperature": getattr(client, "temperature", None),
        "system": system, "user": user,
    }
    if error is not None:
        row["error"] = error
    if reply is not None:
        thinking = reply.thinking or ""
        row.update({
            "content": reply.content,
            "thinking": thinking,
            "thinking_chars": len(thinking),
            "thinking_tokens_estimated": int(len(thinking) / 3.5) if thinking else 0,
            "prompt_eval_count": reply.prompt_eval_count,
            "eval_count": reply.eval_count,          # thinking + answer together
            "done_reason": reply.done_reason,
            "wall_s": round_to(reply.wall_s, 3),
            "attempts": reply.attempts,
            "parse_retries": reply.parse_retries,
            "tokens_per_s": (round_to(reply.eval_count / reply.wall_s, 1)
                             if reply.wall_s > 0 else None),
        })
        if getattr(reply, "cost_usd", None) is not None:   # a call through the Claude CLI
            row["cost_usd"] = reply.cost_usd
            row["model_id"] = getattr(reply, "model_id", None)
    row.update(extra)
    return row


def round_to(x: float, n: int) -> float:
    return float(f"%.{n}f" % x)
