"""Guards in ``scripts/analyze.py`` that protect an unattended agent run.

The script is what an agent actually invokes, so its failure modes matter as much
as the analysis itself:

- A duplicate run must be refused. One analysis is 15-25 real LLM calls, so an
  agent that retries because the command "looked stuck" would otherwise pay twice.
- A lock left behind by a killed process must be reclaimed, or that ticker is
  permanently unanalyzable until someone deletes the file by hand.
- Bad input must be reported as bad input, not masked by an environment problem.

No test here makes a network or LLM call.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "analyze.py"


def _load_script():
    """Import scripts/analyze.py by path — scripts/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("analyze_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = _load_script()


@pytest.fixture()
def lock_home(tmp_path, monkeypatch):
    """Point the lock directory at a tmp dir so tests never touch the real one."""
    monkeypatch.setitem(analyze.DEFAULT_CONFIG, "data_cache_dir", str(tmp_path))
    return tmp_path / "runs"


# --- the duplicate guard ---

@pytest.mark.unit
def test_second_run_for_same_ticker_and_date_is_refused(lock_home):
    """A live holder means refuse — with the standard 'already running' code."""
    with analyze.run_lock("NVDA", "2026-01-15"):
        assert (lock_home / "NVDA_2026_01_15.lock").exists()
        with pytest.raises(SystemExit) as excinfo, analyze.run_lock("NVDA", "2026-01-15"):
            pytest.fail("second lock must not be granted")
    assert excinfo.value.code == analyze.EXIT_ALREADY_RUNNING


@pytest.mark.unit
def test_lock_is_released_after_a_run(lock_home):
    with analyze.run_lock("NVDA", "2026-01-15"):
        pass
    assert not (lock_home / "NVDA_2026_01_15.lock").exists()
    # A second run is now free to proceed.
    with analyze.run_lock("NVDA", "2026-01-15"):
        pass


@pytest.mark.unit
def test_lock_is_released_even_when_the_run_raises(lock_home):
    with pytest.raises(RuntimeError), analyze.run_lock("NVDA", "2026-01-15"):
        raise RuntimeError("analysis blew up")
    assert not (lock_home / "NVDA_2026_01_15.lock").exists()


@pytest.mark.unit
def test_different_date_is_not_blocked(lock_home):
    with analyze.run_lock("NVDA", "2026-01-15"), analyze.run_lock("NVDA", "2026-01-16"):
        pass


@pytest.mark.unit
def test_different_ticker_is_not_blocked(lock_home):
    with analyze.run_lock("NVDA", "2026-01-15"), analyze.run_lock("AAPL", "2026-01-15"):
        pass


@pytest.mark.unit
def test_path_hostile_tickers_get_a_safe_filename(lock_home):
    """`GC=F` and `BTC-USD` must not escape or break the lock directory."""
    with analyze.run_lock("GC=F", "2026-01-15"):
        locks = list(lock_home.glob("*.lock"))
        assert len(locks) == 1
        assert locks[0].parent == lock_home
        assert "=" not in locks[0].name


# --- stale lock reclamation ---

@pytest.mark.unit
def test_stale_lock_from_a_dead_process_is_reclaimed(lock_home):
    """A killed run must not block that ticker forever."""
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()

    lock_home.mkdir(parents=True, exist_ok=True)
    stale = lock_home / "NVDA_2026_01_15.lock"
    stale.write_text(json.dumps({"pid": dead.pid, "ticker": "NVDA", "date": "2026-01-15"}))

    with analyze.run_lock("NVDA", "2026-01-15"):
        holder = json.loads(stale.read_text())
        assert holder["pid"] == os.getpid()  # we took it over
    assert not stale.exists()


@pytest.mark.unit
def test_unreadable_lock_is_treated_as_stale(lock_home):
    """A truncated or corrupt lock file must not wedge the ticker permanently."""
    lock_home.mkdir(parents=True, exist_ok=True)
    corrupt = lock_home / "NVDA_2026_01_15.lock"
    corrupt.write_text("{not json")

    with analyze.run_lock("NVDA", "2026-01-15"):
        assert json.loads(corrupt.read_text())["pid"] == os.getpid()


# --- exit codes, via the real command line ---

def _run_cli(*args, env_extra=None):
    env = {**os.environ, "OPENAI_API_KEY": "", **(env_extra or {})}
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True, text=True, env=env,
    )


@pytest.mark.unit
@pytest.mark.parametrize("args,reason", [
    (["--ticker", "NVDA", "--date", "2026/01/15"], "malformed date"),
    (["--ticker", "NVDA", "--date", "2099-01-01"], "future date"),
    (["--ticker", "NVDA", "--analysts", "technicals"], "unknown analyst"),
    (["--ticker", "NVDA", "--depth", "0"], "depth below 1"),
    (["--ticker", "BTC-USD", "--analysts", "fundamentals"], "no analysts left"),
])
def test_bad_input_beats_environment_errors(args, reason):
    """Input problems report as input problems even when no API key is set.

    Otherwise a typo'd analyst name would surface as "set your API key", sending
    the caller after the wrong problem.
    """
    result = _run_cli(*args)
    assert result.returncode == analyze.EXIT_BAD_INPUT, f"{reason}: {result.stderr}"
    # stderr also carries progress logging, so match the error line anywhere.
    assert "error: " in result.stderr


@pytest.mark.unit
def test_missing_api_key_reported_before_any_work():
    result = _run_cli("--ticker", "NVDA", "--date", "2026-01-15")
    assert result.returncode == analyze.EXIT_NO_API_KEY
    assert "OPENAI_API_KEY" in result.stderr


@pytest.mark.unit
def test_stdout_stays_clean_for_machine_reading():
    """Errors go to stderr only, so `--json` output is always parseable."""
    result = _run_cli("--ticker", "NVDA", "--date", "bogus", "--json")
    assert result.stdout == ""
