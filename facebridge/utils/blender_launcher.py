"""Helpers for launching FaceBridge Blender tooling."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BlenderProcess:
    executable: str
    command_line: str
    blend_file: str | None


@dataclass
class BlenderAuditLaunch:
    ok: bool
    message: str
    process: subprocess.Popen | None = None
    limits_path: str | None = None
    report_path: str | None = None
    done_path: str | None = None


def launch_shape_key_audit(blend_file: str | None = None) -> tuple[bool, str]:
    launch = start_shape_key_audit(blend_file)
    return launch.ok, launch.message


def start_shape_key_audit(blend_file: str | None = None) -> BlenderAuditLaunch:
    """Start the shape-key audit using the currently open Blender .blend file.

    Blender does not expose a built-in remote execution channel. This finds a
    running Blender process, extracts its executable and opened .blend path, and
    launches a second Blender instance with the audit script.
    """
    processes = find_running_blender()
    if not processes:
        return BlenderAuditLaunch(False, "No running Blender process found.")

    process = next((p for p in processes if p.blend_file), processes[0])
    if not process.executable or not os.path.isfile(process.executable):
        return BlenderAuditLaunch(False, "Found Blender, but could not resolve blender.exe.")
    selected_blend = blend_file or process.blend_file
    if selected_blend and not os.path.isfile(selected_blend):
        return BlenderAuditLaunch(False, f"Blend file not found:\n{selected_blend}")
    if not selected_blend:
        return BlenderAuditLaunch(
            False,
            "Blender is running, but no .blend file was found in its command line. "
            "Select the saved .blend file to run the audit.",
        )

    script = Path(__file__).resolve().parents[1] / "tools" / "blender_shape_key_audit.py"
    if not script.is_file():
        return BlenderAuditLaunch(False, f"Audit script not found:\n{script}")

    output_dir = Path(selected_blend).resolve().parent / "facebridge_shape_audit"
    limits_path = output_dir / "facebridge_profile_limits.json"
    report_path = output_dir / "audit_report.json"
    done_path = output_dir / "audit_done.json"

    for stale_path in (limits_path, report_path, done_path):
        try:
            stale_path.unlink(missing_ok=True)
        except Exception:
            pass

    try:
        audit_process = subprocess.Popen(
            [process.executable, selected_blend, "--python", str(script)],
            close_fds=True,
        )
    except Exception as exc:  # noqa: BLE001
        return BlenderAuditLaunch(False, f"Could not launch Blender audit:\n{exc}")

    return BlenderAuditLaunch(
        True,
        (
            "Started Blender shape-key audit in a new Blender instance.\n\n"
            f"Blend file:\n{selected_blend}"
        ),
        process=audit_process,
        limits_path=str(limits_path),
        report_path=str(report_path),
        done_path=str(done_path),
    )


def find_running_blender() -> list[BlenderProcess]:
    if sys.platform.startswith("win"):
        return _find_running_blender_windows()
    return _find_running_blender_unix()


def _find_running_blender_windows() -> list[BlenderProcess]:
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            "Get-CimInstance Win32_Process -Filter \"name = 'blender.exe'\" | "
            "Select-Object ExecutablePath,CommandLine | ConvertTo-Json -Compress"
        ),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []

    text = result.stdout.strip()
    if not text:
        return []

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict):
        rows = [data]
    elif isinstance(data, list):
        rows = data
    else:
        return []

    processes = []
    for row in rows:
        command_line = str(row.get("CommandLine") or "")
        executable = str(row.get("ExecutablePath") or "")
        processes.append(
            BlenderProcess(
                executable=executable,
                command_line=command_line,
                blend_file=_extract_blend_path(command_line),
            )
        )
    return processes


def _find_running_blender_unix() -> list[BlenderProcess]:
    try:
        result = subprocess.run(
            ["pgrep", "-af", "blender"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []

    processes = []
    for line in result.stdout.splitlines():
        command_line = line.split(" ", 1)[1] if " " in line else line
        executable = command_line.split(" ", 1)[0]
        processes.append(
            BlenderProcess(
                executable=executable,
                command_line=command_line,
                blend_file=_extract_blend_path(command_line),
            )
        )
    return processes


def _extract_blend_path(command_line: str) -> str | None:
    for match in re.finditer(r'"([^"]+\.blend)"|(\S+\.blend)', command_line, re.IGNORECASE):
        path = match.group(1) or match.group(2)
        if os.path.isfile(path):
            return path
    return None
