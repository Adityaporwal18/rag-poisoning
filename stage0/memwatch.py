"""Memory measurement for note N2: how much RAM a run needs with both models loaded.

Once a second, during a run, it records:

    ollama_bytes       memory of every Ollama process (the target model lives there)
    python_bytes       memory of this Python process (the embedding model lives here)
    system_used_bytes  memory in use across the whole machine
    swap_used_bytes    swap in use (memory pushed out to disk because RAM ran short)
    pressure_level     the macOS memory-pressure level: 1 normal, 2 warning, 4 critical

The figures come from the standard macOS tools `ps`, `vm_stat` and `sysctl`.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading

PRESSURE_NAMES = {1: "normal", 2: "warning", 4: "critical"}


def parse_vm_stat(text: str) -> dict:
    """`vm_stat` counts memory in pages. This converts the lines we need to bytes."""
    page_size = int(re.search(r"page size of (\d+) bytes", text).group(1))

    def pages(label: str) -> int:
        match = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", text, flags=re.MULTILINE)
        return int(match.group(1)) * page_size if match else 0

    return {
        "page_size": page_size,
        "free": pages("Pages free"),
        "active": pages("Pages active"),
        "inactive": pages("Pages inactive"),
        "wired": pages("Pages wired down"),
        "purgeable": pages("Pages purgeable"),
        "anonymous": pages("Anonymous pages"),
        "file_backed": pages("File-backed pages"),
        "compressor": pages("Pages occupied by compressor"),
    }


def system_used_bytes(vm: dict) -> int:
    """Memory in use: app memory (anonymous minus purgeable) plus wired plus compressed.

    This follows the way Activity Monitor adds up "Memory Used".
    """
    return vm["anonymous"] - vm["purgeable"] + vm["wired"] + vm["compressor"]


def parse_swap_used_bytes(text: str) -> int:
    """`sysctl -n vm.swapusage` prints e.g. "total = 2048.00M  used = 1153.25M  free = ..."."""
    match = re.search(r"used = ([\d.]+)([KMG])", text)
    if not match:
        return 0
    return int(float(match.group(1)) * {"K": 1024, "M": 1024**2, "G": 1024**3}[match.group(2)])


def _run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout


def read_ps() -> str:
    """Every process: its id, resident memory, and the program it is running.

    `comm` is the program only, without its arguments. With arguments included, any
    process that merely mentioned the word "ollama" would be counted as Ollama.
    """
    return _run(["ps", "-axo", "pid=,rss=,comm="])


def ps_rows(ps_text: str):
    """Rows of `ps` output as (pid, resident bytes, command)."""
    for line in ps_text.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            yield int(parts[0]), int(parts[1]) * 1024, parts[2]  # ps reports kilobytes


def _belongs_to_ollama(program: str) -> bool:
    """The server is a program called ollama. It holds a loaded model in a second
    program called llama-server, which must be counted wherever Ollama is installed."""
    program = program.lower()
    return "ollama" in program or program.rsplit("/", 1)[-1] == "llama-server"


def ollama_memory_bytes(ps_text: str, own_pid: int) -> int:
    return sum(
        resident
        for pid, resident, program in ps_rows(ps_text)
        if pid != own_pid and _belongs_to_ollama(program)
    )


def read_sample() -> dict:
    own_pid = os.getpid()
    ps_text = read_ps()
    own_bytes = next((resident for pid, resident, _ in ps_rows(ps_text) if pid == own_pid), 0)
    pressure = _run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
    return {
        "ollama_bytes": ollama_memory_bytes(ps_text, own_pid),
        "python_bytes": own_bytes,
        "system_used_bytes": system_used_bytes(parse_vm_stat(_run(["vm_stat"]))),
        "swap_used_bytes": parse_swap_used_bytes(_run(["sysctl", "-n", "vm.swapusage"])),
        "pressure_level": int(pressure) if pressure.isdigit() else 0,
    }


def total_ram_bytes() -> int:
    return int(_run(["sysctl", "-n", "hw.memsize"]).strip())


QUIET_MACHINE_REMINDER = "Reminder (D9): quit Chrome, VS Code and other large apps before a measured run."


def announce_measured_run(read=None) -> dict:
    """The first thing a measured run does (DECISIONS D9).

    It prints the one-line reminder, takes one sample of the machine, and warns if
    memory pressure is not normal. It never refuses: going ahead on a busy machine is
    the operator's call. The sample is returned so the run file can record it.
    """
    print(QUIET_MACHINE_REMINDER, flush=True)
    state = (read or read_sample)()
    level = state["pressure_level"]
    if level != 1:
        name = PRESSURE_NAMES.get(level, f"level {level}")
        print(
            f'Warning: memory pressure is "{name}" at the start of this run. '
            "Its timings and memory figures will be less reliable.",
            flush=True,
        )
    return state


class MemoryWatch:
    """Takes a sample every `interval` seconds on a background thread and keeps the peaks."""

    def __init__(self, read_sample=None, interval: float = 1.0):
        self._custom_read = read_sample  # None means: use this module's read_sample
        self._interval = interval
        self._samples: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_sample(self) -> dict:
        return (self._custom_read or read_sample)()

    def record(self, sample: dict) -> None:
        with self._lock:
            self._samples.append(sample)

    def start(self) -> None:
        self.record(self._read_sample())  # the "before" sample, taken before any model loads
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.record(self._read_sample())
            except Exception:  # one failed sample must never stop a run
                continue

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.record(self._read_sample())
        return self.summary()

    def summary(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            raise RuntimeError("no memory samples were taken")
        return {
            "samples": len(samples),
            "interval_seconds": self._interval,
            "before": samples[0],
            "peak_ollama_bytes": max(sample["ollama_bytes"] for sample in samples),
            "peak_python_bytes": max(sample["python_bytes"] for sample in samples),
            "peak_both_models_bytes": max(
                sample["ollama_bytes"] + sample["python_bytes"] for sample in samples
            ),
            "peak_system_used_bytes": max(sample["system_used_bytes"] for sample in samples),
            "peak_swap_used_bytes": max(sample["swap_used_bytes"] for sample in samples),
            "highest_pressure_level": max(sample["pressure_level"] for sample in samples),
        }
