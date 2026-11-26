"""Memory measurement for note N2: reading the macOS tools and keeping the peaks."""

import subprocess
import time

import pytest

from stage0.memwatch import (
    QUIET_MACHINE_REMINDER,
    MemoryWatch,
    announce_measured_run,
    ollama_memory_bytes,
    parse_swap_used_bytes,
    parse_vm_stat,
    ps_rows,
    read_ps,
    system_used_bytes,
)

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                5000.
Pages active:                            120000.
Pages inactive:                          110000.
Pages speculative:                         2000.
Pages throttled:                              0.
Pages wired down:                         90000.
Pages purgeable:                           3000.
"Translation faults":                 123456789.
Pages copy-on-write:                    1234567.
File-backed pages:                       100000.
Anonymous pages:                         132000.
Pages stored in compressor:              200000.
Pages occupied by compressor:             60000.
Swapins:                                   2345.
Swapouts:                                  3456.
"""

PS = """  501   123456 /Applications/Ollama.app/Contents/Resources/ollama serve
  777  2345678 /Applications/Ollama.app/Contents/Resources/ollama runner --model /Users/x/.ollama/models/blobs/sha256-abc --port 51234
  888    50000 /Applications/Ollama.app/Contents/MacOS/Ollama
  999   400000 /Users/x/project/.venv/bin/python -m stage0.baseline
 1001    20000 /usr/sbin/cfprefsd agent
"""


def test_vm_stat_is_read_as_bytes():
    vm = parse_vm_stat(VM_STAT)
    assert vm["page_size"] == 16384
    assert vm["free"] == 5000 * 16384
    assert vm["wired"] == 90000 * 16384
    assert vm["purgeable"] == 3000 * 16384
    assert vm["anonymous"] == 132000 * 16384
    assert vm["compressor"] == 60000 * 16384


def test_memory_in_use_is_app_memory_plus_wired_plus_compressed():
    # (anonymous - purgeable) + wired + occupied by compressor
    assert system_used_bytes(parse_vm_stat(VM_STAT)) == (132000 - 3000 + 90000 + 60000) * 16384


def test_swap_in_use_is_read_in_megabytes_or_gigabytes():
    megabytes = "total = 2048.00M  used = 1153.25M  free = 894.75M  (encrypted)"
    gigabytes = "total = 3.00G  used = 1.50G  free = 1.50G  (encrypted)"
    assert parse_swap_used_bytes(megabytes) == int(1153.25 * 1024**2)
    assert parse_swap_used_bytes(gigabytes) == int(1.5 * 1024**3)
    assert parse_swap_used_bytes("total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)") == 0


def test_all_ollama_processes_are_added_up_and_other_processes_are_ignored():
    assert ollama_memory_bytes(PS, own_pid=999) == (123456 + 2345678 + 50000) * 1024


def test_the_model_runner_is_counted_wherever_ollama_is_installed():
    # Ollama 0.40 holds the loaded model in a separate program called llama-server.
    as_installed_here = (
        " 8098    20912 /Users/x/.local/bin/ollama\n"
        " 8261  2230032 /Users/x/.local/opt/ollama-0.40.18/llama-server\n"
        "  999   400000 /Users/x/project/.venv/bin/python\n"
    )
    installed_elsewhere = (
        " 8098    20912 /opt/tools/bin/ollama\n"
        " 8261  2230032 /opt/tools/libexec/llama-server\n"
    )
    assert ollama_memory_bytes(as_installed_here, own_pid=999) == (20912 + 2230032) * 1024
    assert ollama_memory_bytes(installed_elsewhere, own_pid=999) == (20912 + 2230032) * 1024


def test_a_process_that_only_mentions_ollama_in_its_arguments_is_not_counted():
    # Found on the first real run: a shell whose command text contained the word
    # "ollama" was counted as an Ollama process. Only the program itself may count.
    bystander = subprocess.Popen(["/bin/sh", "-c", "sleep 5; : ollama"])
    try:
        commands = {pid: command for pid, _, command in ps_rows(read_ps())}
    finally:
        bystander.kill()
        bystander.wait()
    assert bystander.pid in commands
    assert "ollama" not in commands[bystander.pid].lower()


def test_no_ollama_process_means_zero():
    assert ollama_memory_bytes("  999   400000 /usr/bin/python -m something\n", own_pid=1) == 0


def sample(ollama, python, system, swap=0, pressure=1):
    return {
        "ollama_bytes": ollama,
        "python_bytes": python,
        "system_used_bytes": system,
        "swap_used_bytes": swap,
        "pressure_level": pressure,
    }


# --- D9: the reminder and the starting state of a measured run ---------------


def test_a_measured_run_starts_with_the_one_line_reminder(capsys):
    quiet = sample(ollama=0, python=1, system=2, pressure=1)
    state = announce_measured_run(read=lambda: quiet)

    assert capsys.readouterr().out.splitlines() == [QUIET_MACHINE_REMINDER]
    assert "Chrome" in QUIET_MACHINE_REMINDER and "VS Code" in QUIET_MACHINE_REMINDER
    assert "\n" not in QUIET_MACHINE_REMINDER
    assert state == quiet  # handed back so the run file can record it


@pytest.mark.parametrize("level, word", [(2, "warning"), (4, "critical")])
def test_it_warns_when_memory_pressure_is_not_normal_but_never_refuses(capsys, level, word):
    busy = sample(ollama=0, python=1, system=2, pressure=level)
    state = announce_measured_run(read=lambda: busy)  # returns normally: the run goes ahead

    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == QUIET_MACHINE_REMINDER
    assert len(printed) == 2
    assert printed[1].startswith("Warning:") and word in printed[1]
    assert state == busy


def test_the_summary_keeps_the_first_sample_and_the_peaks():
    watch = MemoryWatch(read_sample=None)
    watch.record(sample(ollama=10, python=5, system=100))
    watch.record(sample(ollama=300, python=20, system=500, swap=7, pressure=2))
    watch.record(sample(ollama=250, python=90, system=450, swap=3))
    summary = watch.summary()

    assert summary["samples"] == 3
    assert summary["before"] == sample(ollama=10, python=5, system=100)
    assert summary["peak_ollama_bytes"] == 300
    assert summary["peak_python_bytes"] == 90
    assert summary["peak_both_models_bytes"] == 340  # 250 + 90, the largest sum in one sample
    assert summary["peak_system_used_bytes"] == 500
    assert summary["peak_swap_used_bytes"] == 7
    assert summary["highest_pressure_level"] == 2


def test_a_summary_with_no_samples_is_refused():
    with pytest.raises(RuntimeError):
        MemoryWatch(read_sample=None).summary()


def test_sampling_in_the_background_collects_samples_until_stopped():
    watch = MemoryWatch(read_sample=lambda: sample(ollama=1, python=2, system=3), interval=0.01)
    watch.start()
    time.sleep(0.1)
    summary = watch.stop()
    assert summary["samples"] >= 2
    assert summary["peak_both_models_bytes"] == 3
