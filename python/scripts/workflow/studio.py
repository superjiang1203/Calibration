"""One local browser workspace for camera capture, calibration and IMU preview."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from threading import Lock, Thread
from tempfile import mkdtemp
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from ..remote import add_target_arguments, connect, load_profile
from .config import PROJECT_ROOT
from .daily_log import DailyLog


COMMANDS = {
    "galaxy": ("capture",),
    "intrinsics": ("run", "capture", "calibrate", "verify", "factory"),
    "stereo": ("run", "capture", "calibrate", "verify"),
    "marker": ("run", "capture", "calibrate", "detect", "verify", "validate-marker"),
    "pivot": ("run", "capture", "calibrate"),
    "imu": ("preview",),
    "imu_calibration": ("preview",),
    "vcamera": ("capture", "devices", "inspect", "frame"),
}
PREVIEW_PROFILES = {"galaxy": "configs/cameras/galaxy.json",
                    "vcamera": "configs/cameras/vcamera_color.json"}
CAPTURE_TYPES = {"marker": "marker_geometry", "pivot": "marker_pivot"}
CAPTURE_OPTIONS = {
    "marker": ("preset", "camera", "camera_intrinsics", "marker_edges", "marker_references"),
    "pivot": ("preset", "camera", "camera_intrinsics", "geometry", "pivot_imu_mount", "imu_port"),
}
PATH_FIELDS = {"preset", "session", "calibration_dir", "geometry", "intrinsics",
               "frame", "camera_intrinsics", "stereo_rig", "factory_output", "imu_port", "camera", "imu_source", "marker_dictionary",
               "pivot_imu_mount", "tracking_imu_mount", "tracking_imu_mode", "marker_edges", "marker_references"}


def marker_presets():
    """Offer bundled marker profiles without requiring camera SDKs on the Studio host."""
    from .config import marker_profiles

    profiles = marker_profiles(PROJECT_ROOT / "configs/markers")
    return {profile["path"].relative_to(PROJECT_ROOT).as_posix():
            {"title": profile["title"], "reference": str(ref), "ids": profile["ids"]}
            for ref, profile in sorted(profiles.items(), reverse=True)}


def launch_studio_browser(url, profile):
    # A private Chromium profile gives Studio an owned process, including on
    # browsers that refuse window.close() for tabs opened by the OS.
    candidates = [shutil.which(name) for name in
                  ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser")]
    if os.name == "nt":
        for key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = os.environ.get(key)
            if root:
                candidates.extend(str(Path(root) / name) for name in
                                  ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"))
    for candidate in dict.fromkeys(candidates):
        if candidate and Path(candidate).is_file():
            try:
                return subprocess.Popen([
                    candidate, f"--user-data-dir={profile}", "--no-first-run",
                    "--no-default-browser-check", f"--app={url}",
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                continue
    webbrowser.open(url)
    print("使用默认浏览器打开 Studio。浏览器可能要求手动关闭页签。", flush=True)
    return None


class RecentPaths:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()

    def _read(self):
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def read(self):
        return {
            mode: {key: value for key, value in fields.items()
                   if key in PATH_FIELDS and isinstance(value, str)}
            for mode, fields in self._read().items() if mode in COMMANDS and isinstance(fields, dict)
        }

    def _write(self, saved):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, mode, key, value):
        if (not isinstance(mode, str) or mode not in COMMANDS
                or not isinstance(key, str) or key not in PATH_FIELDS or not isinstance(value, str)
                or len(value) > 4096 or any(c in value for c in "\0\r\n")):
            raise ValueError("文件路径设置无效")
        self.save_fields(mode, {key: value})

    def save_fields(self, mode, options):
        with self.lock:
            saved = self._read()
            fields = saved.get(mode, {})
            saved[mode] = dict(fields if isinstance(fields, dict) else {}, **options)
            self._write(saved)

    def capture_resume(self, mode):
        resume = self._read().get(f"{mode}_resume")
        if isinstance(resume, dict) and isinstance(resume.get("session"), str):
            return resume
        return None

    def save_capture_resume(self, mode, resume, completed_sessions=()):
        with self.lock:
            saved = self._read()
            saved[f"{mode}_resume"] = resume
            fields = saved.get(mode)
            if isinstance(fields, dict) and fields.get("session") in completed_sessions:
                fields.pop("session")
            self._write(saved)


def marker_supplement_counts(value):
    if not isinstance(value, dict) or not isinstance(value.get("missing_counts"), dict):
        return {}
    return {marker_id: count for marker_id, count in value["missing_counts"].items()
            if isinstance(marker_id, str) and marker_id.isascii() and marker_id.isdecimal()
            and type(count) is int and count > 0}


def find_capture_resume(mode, root, list_names, read_metadata, saved=None):
    """Select the latest capture of this type so completed runs clear the field."""
    if saved:
        path = root.joinpath(saved["session"])
        candidates = (path,)
    else:
        candidates = (root / "data" / name for name in sorted(list_names(root / "data"), reverse=True)
                      if re.fullmatch(r"\d{8}_\d{6}_\d{6}", name))
    for path in candidates:
        try:
            metadata = json.loads(read_metadata(path / "capture_metadata.json"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            if saved:
                return saved
            continue
        if (not isinstance(metadata, dict) or metadata.get("calibration_type") != CAPTURE_TYPES[mode]
                or (mode == "marker" and "capture_group" not in metadata)):
            continue
        if metadata.get("calibration_complete") or (
            not saved and metadata.get("capture_complete") and "calibration_complete" not in metadata
        ):
            return None
        capture_complete = bool(metadata.get("capture_complete"))
        remaining = {} if capture_complete else marker_supplement_counts(metadata.get("capture_supplement"))
        result = dict(saved or {}, session=str(path),
                      capture_complete=capture_complete)
        if mode == "marker":
            result["marker_references"] = metadata.get("marker_references", "")
            if metadata.get("stereo"):
                result.update(camera="galaxy_pair", camera_intrinsics=str(path))
        if remaining:
            result["missing_counts"] = remaining
        else:
            result.pop("missing_counts", None)
        if not saved:
            if isinstance(metadata.get("capture_config"), str):
                result["preset"] = metadata["capture_config"]
            sensors = metadata.get("sensors") or []
            if sensors and sensors[0].get("sensor_type") == "vcamera":
                result["camera"] = "vcamera"
        if mode == "pivot":
            options = metadata.get("pivot_capture_options", {})
            if isinstance(options, dict):
                result.update({key: options[key] for key in CAPTURE_OPTIONS[mode]
                               if isinstance(options.get(key), str)})
            if "geometry" not in result and isinstance(metadata.get("pivot_geometry"), str):
                result["geometry"] = metadata["pivot_geometry"]
            setup = metadata.get("pivot_imu_setup")
            if isinstance(setup, dict):
                for key, field in (("pivot_imu_mount", "report"), ("imu_port", "port")):
                    if key not in result and isinstance(setup.get(field), str):
                        result[key] = setup[field]
        return result
    return None


class Studio:
    def __init__(self, args, config, recent=None):
        self.args, self.config = args, config
        self.lock = Lock()
        self.logs = deque(maxlen=100)
        self.daily = DailyLog(PROJECT_ROOT / "logs")
        self.diagnostics = DailyLog(PROJECT_ROOT / "logs" / "diagnostics")
        self.process = None
        self.mode = self.url = self.exit_code = None
        self.phase = None
        self.session = self.result = None
        self.closing = False
        self.recent = recent
        self.capture_resumes = {mode: recent.capture_resume(mode) if recent else None for mode in CAPTURE_TYPES}
        self.capture_options = None
        self.completed_sessions = dict.fromkeys(CAPTURE_TYPES)
        self.resume_revisions = dict.fromkeys(CAPTURE_TYPES, 0)

    def snapshot(self):
        with self.lock:
            snapshot = dict(
                mode=self.mode,
                url=self.url,
                running=self.process is not None,
                exit_code=self.exit_code,
                phase=self.phase,
                session=self.session,
                result=self.result,
                logs=list(self.logs),
                **{f"{mode}_resume": resume for mode, resume in self.capture_resumes.items()},
                **{f"completed_{mode}_session": path for mode, path in self.completed_sessions.items()},
            )
        snapshot.update(self.preview_state(snapshot["running"], snapshot["url"]))
        return snapshot

    def stereo_presets(self):
        """Read the execution host's saved Galaxy settings, scoped to each stereo preset."""
        def collect(root, names, read):
            result = {}
            for name in names:
                if not name.endswith(".json"):
                    continue
                path = root / "configs" / "extrinsics" / name
                try:
                    data = json.loads(read(path).decode("utf-8-sig"))
                    labels = [s["label"] for s in data["sensors"]
                              if Path(s["sensor_config"]).stem == "galaxy"]
                    options = data.get("calibration", {})
                    fixed = options.get("fixed_intrinsics", {}) if options.get("use_known_intrinsics") is not False else {}
                    values = [str(path.parent / fixed[key]) if fixed.get(key) else "" for key in labels]
                    result[path.relative_to(root).as_posix()] = values if len(values) == 2 else next(iter(values), None)
                except (OSError, KeyError, TypeError, ValueError):
                    continue
            return result

        if not self.args.ssh:
            folder = PROJECT_ROOT / "configs" / "extrinsics"
            return collect(PROJECT_ROOT, (p.name for p in folder.glob("*.json")), Path.read_bytes)
        profile = load_profile(self.args.ssh_config, self.args.ssh)
        root = PurePosixPath(profile["project_dir"])
        with connect(profile["host"], profile["user"], profile.get("password"),
                     port=profile.get("port", 22)) as ssh, ssh.open_sftp() as ftp:
            def read(path):
                with ftp.open(str(path), "rb") as stream:
                    return stream.read()
            return collect(root, ftp.listdir(str(root / "configs" / "extrinsics")), read)

    def restore_capture_resumes(self):
        with self.lock:
            revisions, saved = dict(self.resume_revisions), dict(self.capture_resumes)

        def restore(root, list_names, read_metadata):
            return {mode: find_capture_resume(mode, root, list_names, read_metadata, resume)
                    for mode, resume in saved.items()}

        try:
            if self.args.ssh:
                from paramiko import SSHException

                profile = load_profile(self.args.ssh_config, self.args.ssh)
                root = PurePosixPath(profile["project_dir"])
                try:
                    with connect(profile["host"], profile["user"], profile.get("password"),
                                 port=profile.get("port", 22)) as ssh, ssh.open_sftp() as sftp:
                        def read_metadata(path):
                            with sftp.open(str(path), "rb") as handle:
                                return handle.read().decode("utf-8-sig")
                        restored = restore(root, lambda path: sftp.listdir(str(path)), read_metadata)
                except SSHException:
                    return
            else:
                restored = restore(
                    PROJECT_ROOT, lambda path: [entry.name for entry in path.iterdir()],
                    lambda path: path.read_text(encoding="utf-8-sig"),
                )
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, ImportError):
            return
        with self.lock:
            for mode, resume in restored.items():
                previous = saved[mode]
                if self.resume_revisions[mode] != revisions[mode] or resume == previous:
                    continue
                completed = []
                if previous and resume is None:
                    completed.append(previous["session"])
                    manual = self.recent.read().get(mode, {}).get("session") if self.recent else None
                    if self.same_capture_session(manual, previous["session"]):
                        completed.append(manual)
                self.set_capture_resume(mode, resume, completed)

    def set_capture_resume(self, mode, resume, completed_sessions=()):
        self.capture_resumes[mode] = resume
        self.resume_revisions[mode] += 1
        if self.recent and mode == "marker":
            try:
                self.recent.save_capture_resume(mode, resume, completed_sessions)
            except OSError as error:
                self.logs.append(f"无法保存导航棒续采选项：{error}")

    @staticmethod
    def same_capture_session(a, b):
        if not a or not b:
            return False
        a, b = (PurePosixPath(value.replace("\\", "/")) for value in (a, b))
        return a == b or (not a.is_absolute() and a.parts == b.parts[-len(a.parts):]) or (
            not b.is_absolute() and b.parts == a.parts[-len(b.parts):])

    @staticmethod
    def preview_state(running, url):
        if not running:
            return {"camera_locked": False, "settings_pending": False}
        if url:
            try:
                with build_opener(ProxyHandler({})).open(url + "status", timeout=0.8) as response:
                    data = json.load(response)
                pending = bool(data.get("settings_pending"))
                return {"camera_locked": bool(data["camera_active"]) or pending,
                        "settings_pending": pending}
            except (OSError, ValueError, KeyError):
                pass
        return {"camera_locked": True, "settings_pending": False}

    def switch_task(self):
        state = self.snapshot()
        if state["camera_locked"]:
            raise ValueError("请先断开当前任务的所有相机，并等待参数调整完成。")
        with self.lock:
            self.phase = "switched"
        self.stop(shutdown=True)

    def start(self, mode, *, command=None, session=None, calibration_dir=None,
              preset=None, geometry=None, intrinsics=None, frame=None, camera=None,
              camera_intrinsics=None, stereo_right=None, factory_output=None, imu_source=None, imu_port=None, marker_dictionary=None,
              pivot_imu_mount=None, tracking_imu_mount=None, marker_edges=None, marker_references=None):
        with self.lock:
            if self.closing:
                raise ValueError("工作台正在退出。")
            if self.process is not None:
                raise ValueError("请先结束当前采集或关闭 IMU 预览，等待相机释放。")
            if mode not in COMMANDS:
                raise ValueError("未知模式")
            command = COMMANDS[mode][0] if command is None else command
            if command not in COMMANDS[mode]:
                raise ValueError("该模式不支持此操作")
            for path in (session, calibration_dir, preset, geometry, intrinsics, frame, camera_intrinsics, stereo_right,
                         factory_output, imu_port, pivot_imu_mount, tracking_imu_mount, marker_edges):
                if path is not None and (not isinstance(path, str) or not path.strip() or any(c in path for c in "\0\r\n")):
                    raise ValueError("请输入有效路径")
            if marker_edges is not None and not (mode == "marker" and command in ("run", "calibrate")):
                raise ValueError("实测边长只用于 Marker 几何求解。")
            if marker_references is not None and (mode != "marker" or not isinstance(marker_references, str)
                    or not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", marker_references)):
                raise ValueError("请在 Marker 几何标定中选择至少一支导航棒。")
            offline = command in ("calibrate", "verify", "detect")
            if offline and not session:
                raise ValueError("请输入已有采集会话路径")
            if session and not (offline or mode in (*CAPTURE_TYPES, "imu_calibration")):
                raise ValueError("该操作不支持会话路径")
            if bool(calibration_dir) != (command in ("verify", "validate-marker")):
                raise ValueError("复核需要指定标定结果目录")
            tracking = mode in PREVIEW_PROFILES and command == "capture"
            if marker_dictionary is not None and (
                not isinstance(marker_dictionary, str) or not marker_dictionary.startswith("DICT_")
                or not tracking or geometry or intrinsics
            ):
                raise ValueError("直接识别只在相机预览中使用，并需要选择码字典。")
            if ((mode not in ("imu", "imu_calibration", "pivot") and not tracking and (geometry or intrinsics))
                    or (mode in ("imu", "imu_calibration") and preset) or (mode == "pivot" and intrinsics)):
                raise ValueError("参数与当前模式不匹配")
            if mode == "pivot" and not geometry:
                raise ValueError("请选择已经标定好的 Marker 几何 YAML。")
            if tracking_imu_mount is not None and not (tracking and geometry and not marker_dictionary):
                raise ValueError("IMU 辅助需要选择相机的几何识别与末端标定 YAML。")
            if ((mode not in ("imu", "imu_calibration") and imu_source is not None)
                    or (imu_port is not None and mode not in ("imu", "imu_calibration")
                        and not (mode == "pivot" and pivot_imu_mount) and not tracking_imu_mount)
                    or (pivot_imu_mount is not None and mode != "pivot")):
                raise ValueError("串口选项用于 IMU 预览或已启用 IMU 辅助的竖轴定位。")
            if tracking and (bool(intrinsics) != (bool(geometry) and mode == "galaxy")):
                raise ValueError("Galaxy 追踪需要几何 YAML 和内参 YAML。RGB 预览自动读取 SDK 内参。")
            if bool(frame) != (mode == "vcamera" and command == "frame"):
                raise ValueError("保存测试帧需要指定 PNG 路径")
            if stereo_right is not None and (mode != "stereo" or not camera_intrinsics):
                raise ValueError("Galaxy Stereo 外参需要成对设置左右内参。")
            if camera == "galaxy_pair":
                if not ((mode == "marker" and not offline and camera_intrinsics) or
                        (mode == "galaxy" and tracking and not marker_dictionary and not tracking_imu_mount)):
                    raise ValueError("Galaxy Stereo 需要成套的内外参结果目录，追踪时还需指定几何 YAML。")
            elif camera is not None and (camera not in ("galaxy", "vcamera") or mode not in ("intrinsics", "marker", "pivot", "imu", "imu_calibration")):
                raise ValueError("此任务不支持该相机选项")
            capture_override = mode in ("marker", "pivot") and command in ("run", "capture", "validate-marker") and camera is not None
            if mode == "stereo" and camera_intrinsics and command == "verify":
                raise ValueError("复核使用结果目录中的内参。")
            if mode != "stereo" and command != "validate-marker" and bool(camera_intrinsics) != (capture_override and camera in ("galaxy", "galaxy_pair")):
                raise ValueError("显式选择 Galaxy 时请输入配套内参 YAML；Vcamera 从 SDK 读取")
            if (command == "factory" and camera != "vcamera") or bool(factory_output) != (command == "factory"):
                raise ValueError("导出图漾出厂内参需要指定 YAML 输出路径")
            if mode == "intrinsics" and camera == "vcamera" and command not in ("factory", "capture"):
                raise ValueError("Vcamera 普通内参使用 SDK 出厂参数")
            location = (
                [
                    "--ssh",
                    self.args.ssh,
                    "--ssh-config",
                    str(self.args.ssh_config.resolve()),
                ]
                if self.args.ssh
                else ["--local"]
            )
            if mode in ("imu", "imu_calibration"):
                config = self.config["imu"]
                source = imu_source or config.get("source", "icm42670")
                if source not in ("icm42670", "rion_imu406") or (imu_port and source != "rion_imu406"):
                    raise ValueError("请选择有效的 IMU 数据源和串口。")
                entry = "python.scripts.imu_calibration.launch"
                arguments = [
                    "--no-browser",
                    "--port",
                    "0",
                    "--geometry",
                    geometry or config["geometry"],
                    "--camera",
                    camera or "galaxy",
                    "--imu-source",
                    source,
                    *location,
                ]
                if mode == "imu":
                    arguments.append("--preview-only")
                if source == "rion_imu406":
                    rion = config.get("rion", {})
                    arguments.extend(("--imu-port", imu_port or rion.get("port") or "auto",
                                      "--imu-baud", str(rion.get("baud", 115200)),
                                      "--imu-address", str(rion.get("address", 0))))
                if session:
                    if source != "rion_imu406":
                        raise ValueError("跨会话续采目前仅支持瑞芬 IMU406 重力标定。")
                    arguments.extend(("--mount-session", session))
                if camera != "vcamera":
                    arguments.extend(("--intrinsics", intrinsics or config["intrinsics"]))
                if self.args.ssh:
                    arguments.extend(
                        ("--remote-port", str(config.get("remote_port", 0)))
                    )
                if config.get("serial"):
                    arguments.extend(("--serial", config["serial"]))
            elif mode == "intrinsics" and command == "factory":
                entry = "python.scripts.calibrate"
                arguments = ["inspect-vcamera", "--config", preset or PREVIEW_PROFILES["vcamera"],
                             "--factory-intrinsics", factory_output, *location]
            elif (mode in PREVIEW_PROFILES or mode == "intrinsics" and camera == "vcamera") and command == "capture":
                entry = "python.scripts.calibrate"
                profile = PREVIEW_PROFILES["vcamera"] if mode == "intrinsics" else self.config.get(mode, PREVIEW_PROFILES[mode])
                arguments = ["capture", "--config", preset or profile, *location]
                if camera == "galaxy_pair" and not geometry:
                    arguments.extend(("--camera", camera))
                if marker_dictionary:
                    arguments.extend(("--marker-dictionary", marker_dictionary))
                if geometry:
                    arguments.extend(("--tracking-geometry", geometry))
                    if intrinsics:
                        arguments.extend(("--tracking-rig" if camera == "galaxy_pair" else "--tracking-intrinsics", intrinsics))
                    if tracking_imu_mount:
                        arguments.extend(("--tracking-imu-mount", tracking_imu_mount,
                                          "--tracking-imu-port", imu_port or "auto"))
            elif mode == "vcamera":
                entry = "python.scripts.calibrate"
                arguments = ["inspect-vcamera", *location]
                if command == "devices":
                    arguments.append("--list-devices")
                else:
                    arguments.extend(("--config", preset or self.config.get(mode, PREVIEW_PROFILES[mode])))
                if frame:
                    arguments.extend(("--save-frame", frame))
            else:
                entry = "python.scripts.calibrate"
                arguments = [
                    command,
                    "--config",
                    preset or self.config[mode],
                    *location,
                ]
                if session is not None:
                    arguments.extend(("--session", session.strip()))
                if calibration_dir:
                    arguments.extend(("--calibration-dir", calibration_dir))
                if marker_edges:
                    arguments.extend(("--marker-edges", marker_edges))
                if marker_references:
                    arguments.extend(("--marker-references", marker_references))
                if mode == "pivot":
                    arguments.extend(("--pivot-geometry", geometry.strip()))
                    if pivot_imu_mount:
                        arguments.extend(("--pivot-imu-mount", pivot_imu_mount,
                                          "--pivot-imu-port", imu_port or "auto"))
                if mode == "stereo" and camera_intrinsics:
                    arguments.extend(("--stereo-galaxy", camera_intrinsics))
                    if stereo_right:
                        arguments.extend(("--stereo-right", stereo_right))
                if capture_override:
                    arguments.extend(("--camera", camera))
                    if camera_intrinsics:
                        arguments.extend(("--camera-intrinsics", camera_intrinsics))
            code = (
                "import runpy,signal,sys\n"
                "def stop(*args): raise KeyboardInterrupt\n"
                "if hasattr(signal,'SIGBREAK'): signal.signal(signal.SIGBREAK,stop)\n"
                "runpy.run_module(sys.argv.pop(1),run_name='__main__')"
            )
            group = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", code, entry, *arguments],
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={
                    **os.environ,
                    "CALIBRATION_EMBEDDED": "1",
                    "CALIBRATION_CAPTURE_WEB": "1",
                    "CALIBRATION_STUDIO_MODE": mode,
                    "PYTHONIOENCODING": "utf-8",
                },
                **group,
            )
            self.process, self.mode, self.url, self.exit_code = (
                process,
                mode,
                None,
                None,
            )
            self.logs.clear()
            preview_only = mode in PREVIEW_PROFILES or mode == "imu" or (
                mode == "intrinsics" and command == "capture" and camera == "vcamera")
            self.task_log = self.diagnostics if preview_only else self.daily
            self.task_log.write(mode, f"=== 开始 {command} | pid={process.pid} | "
                                      f"target={self.args.ssh or 'local'} | session={session or '-'} | "
                                      f"config={preset or (self.config.get(mode, '-') if mode not in ('imu', 'imu_calibration') else 'imu')} ===")
            if mode == "stereo" and self.recent:
                try:
                    self.recent.save_fields(mode, {"preset": preset or self.config[mode]})
                except OSError as error:
                    self.logs.append(str(error))
            if tracking and self.recent:
                options = {"preset": preset or profile, "marker_dictionary": marker_dictionary or "", "camera": camera or ""}
                if not marker_dictionary and (camera != "galaxy_pair" or geometry):
                    options.update(geometry=geometry or "", tracking_imu_mode="ekf" if tracking_imu_mount else "vision")
                    if intrinsics:
                        options["stereo_rig" if camera == "galaxy_pair" else "intrinsics"] = intrinsics
                    if tracking_imu_mount:
                        options.update(tracking_imu_mount=tracking_imu_mount, imu_port=imu_port or "auto")
                try:
                    self.recent.save_fields(mode, options)
                except OSError as error:
                    self.logs.append(f"相机预览选项保存失败：{error}")
            if mode == "marker" and self.recent and command in ("capture", "run", "validate-marker"):
                try:
                    self.recent.save_fields(mode, {"camera": camera or "",
                                            "stereo_rig" if camera == "galaxy_pair" else "camera_intrinsics": camera_intrinsics or ""})
                except OSError as error:
                    self.logs.append(str(error))
            if mode == "marker" and command in ("run", "calibrate") and self.recent:
                try:
                    self.recent.save_fields(mode, {"preset": preset or self.config[mode],
                                                  "marker_references": marker_references or "",
                                                  "marker_edges": marker_edges or ""})
                except OSError as error:
                    self.logs.append(f"Marker 边长选项保存失败：{error}")
            if mode == "marker" and calibration_dir and self.recent:
                try:
                    self.recent.save_fields(mode, {"calibration_dir": calibration_dir})
                except OSError as error:
                    self.logs.append(str(error))
            self.phase = "validation" if mode == "marker" and calibration_dir else "solve" if offline else None
            self.session, self.result = session, None
            self.capture_options = None
            if mode in CAPTURE_TYPES and command not in ("verify", "validate-marker"):
                self.completed_sessions[mode] = None
                options = {
                    "preset": preset or self.config[mode],
                    "camera": camera or "",
                    "camera_intrinsics": camera_intrinsics or "",
                    "geometry": geometry or "",
                    "pivot_imu_mount": pivot_imu_mount or "",
                    "imu_port": (imu_port or "auto") if pivot_imu_mount else "",
                    "marker_edges": marker_edges or "",
                    "marker_references": marker_references or "",
                }
                self.capture_options = {key: options[key] for key in CAPTURE_OPTIONS[mode]}
            self.monitor_thread = Thread(target=self.monitor, args=(process,), daemon=True)
            self.monitor_thread.start()

    def monitor(self, process):
        geometry_saved = False
        with process.stdout:
            for line in process.stdout:
                raw = line.rstrip("\r\n")
                line = raw.strip()
                log = self.diagnostics if line.startswith("PERF ") else self.task_log
                log.write(self.mode, raw)
                if not line:
                    continue
                if line.startswith("PERF "):
                    continue
                if self.mode == "stereo" and sys.stdout and not line.startswith("CALIBRATION_"):
                    try:
                        print(raw, flush=True)
                    except (OSError, ValueError):
                        pass  # A closed launch terminal must not interrupt the worker pipe.
                with self.lock:
                    mode = self.mode
                    phase_prefix = f"CALIBRATION_{mode.upper()}_PHASE="
                    if mode in ("stereo", "intrinsics") and line == "CALIBRATION_CHECKERBOARD_PHASE=solve":
                        self.phase, self.url = "solve", None
                    elif mode in CAPTURE_TYPES and line.startswith(phase_prefix):
                        phase = line.removeprefix(phase_prefix)
                        if phase in ("solve", "paused"):
                            self.phase, self.url = phase, None
                            resume = self.capture_resumes[mode]
                            if phase == "solve" and self.session:
                                if resume and self.same_capture_session(resume["session"], self.session):
                                    resume = dict(resume, capture_complete=True)
                                    resume.pop("missing_counts", None)
                                    self.set_capture_resume(mode, resume)
                                elif mode == "pivot" and resume is None:
                                    self.set_capture_resume(mode, dict(self.capture_options or {},
                                                                       session=self.session, capture_complete=True))
                    elif mode == "marker" and line.startswith("CALIBRATION_MARKER_SUPPLEMENT="):
                        try:
                            remaining = marker_supplement_counts(json.loads(line.partition("=")[2]))
                        except ValueError:
                            remaining = {}
                        if remaining and self.session:
                            self.phase, self.url = "needs_supplement", None
                            resume = self.capture_resumes[mode]
                            if not resume or not self.same_capture_session(resume["session"], self.session):
                                resume = self.capture_options or {}
                            self.set_capture_resume(mode, dict(resume, session=self.session, capture_complete=False,
                                                               missing_counts=remaining))
                    elif line.startswith("CALIBRATION_CAPTURE_PORT="):
                        self.url = (
                            "http://127.0.0.1:" + str(int(line.split("=")[1])) + "/"
                        )
                    elif match := re.fullmatch(
                        r"(?:Remote capture: |LIVE_URL )?(http://127\.0\.0\.1:\d+)/?",
                        line,
                    ):
                        self.url = match[1] + "/"
                    else:
                        if line.startswith("Capture session: "):
                            self.session = line.partition(": ")[2]
                            if self.capture_options is not None and self.phase != "solve":
                                self.set_capture_resume(mode, dict(self.capture_options, session=self.session,
                                                                   capture_complete=False))
                        if line.startswith(("Results: ", "Calibration results: ", "Saved geometry: ", "Saved OpenCV YAML: ")):
                            self.result = line.partition(": ")[2]
                        if self.mode == "marker" and line.startswith("Saved geometry: "):
                            geometry_saved = True
                        self.logs.append(line)
        code = process.wait()
        self.task_log.write(self.mode, f"=== 结束 pid={process.pid} code={code} ===")
        with self.lock:
            mode = self.mode
            if code == 0 and self.session and (geometry_saved or (mode == "pivot" and self.phase == "solve")):
                self.completed_sessions[mode] = self.session
                resume = self.capture_resumes[mode]
                completed = [self.session]
                if resume and self.same_capture_session(resume["session"], self.session):
                    completed.append(resume["session"])
                    resume = None
                if self.recent:
                    manual = self.recent.read().get(mode, {}).get("session")
                    if self.same_capture_session(manual, self.session):
                        completed.append(manual)
                self.set_capture_resume(mode, resume, completed)
            self.process, self.url, self.exit_code = None, None, code

    def stop(self, *, shutdown=False, timeout=12):
        with self.lock:
            process = self.process
            if process is None:
                return
            if self.mode not in ("imu", "imu_calibration") and not shutdown:
                raise ValueError("在采集页点击「结束采集」，以保存会话并完成当前任务。")
            monitor = self.monitor_thread
            capture_url = self.url if shutdown and self.mode in CAPTURE_TYPES else None
        paused = False
        if capture_url and process.poll() is None:
            try:
                request = Request(capture_url + "abort", method="POST")
                with build_opener(ProxyHandler({})).open(request, timeout=2):
                    paused = True
            except OSError:
                pass
        if not paused and process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            except ProcessLookupError:
                pass
        if shutdown:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            monitor.join(timeout=3)

    def shutdown(self):
        with self.lock:
            if self.closing:
                raise ValueError("工作台正在退出。")
            self.closing = True
        self.stop(shutdown=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_target_arguments(parser, PROJECT_ROOT)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/studio.json"
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    scope = (str(args.config.resolve()), args.ssh, str(args.ssh_config) if args.ssh else None)
    scope_key = hashlib.sha256(json.dumps(scope).encode()).hexdigest()[:24]
    recent = RecentPaths(PROJECT_ROOT / "configs" / "studio.local" / f"{scope_key}.json")
    studio = Studio(args, json.loads(args.config.read_text(encoding="utf-8-sig")), recent)
    Thread(target=studio.restore_capture_resumes, daemon=True).start()
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, status, content, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/status":
                self.send(
                    200, json.dumps(studio.snapshot()).encode(), "application/json"
                )
            elif self.path == "/stereo-presets":
                try:
                    profiles = studio.stereo_presets()
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    self.send(503, json.dumps({"error": str(error)}).encode(), "application/json")
                    return
                self.send(200, json.dumps(profiles).encode(), "application/json")
            elif self.path == "/presets":
                self.send(200, json.dumps({
                    "target": args.ssh or "本机", "presets": {**PREVIEW_PROFILES, **studio.config},
                    "recent_paths": recent.read(),
                    "marker_presets": marker_presets(),
                }).encode(), "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.headers.get("Origin")
                != f"http://127.0.0.1:{self.server.server_port}"
            ):
                self.send_error(403)
                return
            try:
                if self.path.startswith("/start/"):
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= size <= 8192:
                        raise ValueError("请求长度无效")
                    options = json.loads(self.rfile.read(size)) if size else {}
                    if not isinstance(options, dict) or options.keys() - {
                        "command", "session", "calibration_dir", "preset", "geometry", "intrinsics", "frame",
                        "camera", "camera_intrinsics", "stereo_right", "factory_output", "imu_source", "imu_port", "marker_dictionary",
                        "pivot_imu_mount", "tracking_imu_mount", "marker_edges", "marker_references",
                    }:
                        raise ValueError("任务参数无效")
                    studio.start(self.path.removeprefix("/start/"), **options)
                elif self.path == "/recent-path":
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8192:
                        raise ValueError("请求长度无效")
                    options = json.loads(self.rfile.read(size))
                    if not isinstance(options, dict) or options.keys() != {"mode", "key", "value"}:
                        raise ValueError("文件路径设置无效")
                    recent.save(**options)
                elif self.path == "/stop":
                    studio.stop()
                elif self.path == "/switch":
                    studio.switch_task()
                elif self.path == "/shutdown":
                    try:
                        studio.shutdown()
                        self.send(200, b"{}", "application/json")
                    finally:
                        if studio.closing:
                            Thread(target=self.server.shutdown, daemon=True).start()
                    return
                else:
                    self.send_error(404)
                    return
            except (ValueError, KeyError, OSError) as error:
                studio.diagnostics.write("studio", f"request failed {self.path.partition('?')[0]} {error}")
                self.send(
                    409, json.dumps({"error": str(error)}).encode(), "application/json"
                )
                return
            self.send(202, b"{}", "application/json")

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Calibration workspace: {url}", flush=True)
        profile = None
        browser = None
        console_handler = None
        previous_signals = {}

        def interrupt(*_):
            raise KeyboardInterrupt

        try:
            if os.name == "nt":
                import ctypes

                @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
                def close_console(event):
                    if event != 2:  # CTRL_CLOSE_EVENT from the console window.
                        return 0
                    try:
                        if browser is not None and browser.poll() is None:
                            browser.terminate()
                        studio.stop(shutdown=True, timeout=3)
                    except OSError:
                        pass
                    return 0

                if ctypes.windll.kernel32.SetConsoleCtrlHandler(close_console, True):
                    console_handler = close_console
            else:
                for signum in (signal.SIGHUP, signal.SIGTERM):
                    previous_signals[signum] = signal.signal(signum, interrupt)
            if not args.no_browser:
                profile = mkdtemp(prefix="calibration-studio-browser-")
                browser = launch_studio_browser(url, profile)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            try:
                studio.stop(shutdown=True)
            finally:
                if browser is not None and browser.poll() is None:
                    browser.terminate()
                    try:
                        browser.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        browser.kill()
                        browser.wait()
                if profile is not None:
                    shutil.rmtree(profile, ignore_errors=True)
                if console_handler is not None:
                    ctypes.windll.kernel32.SetConsoleCtrlHandler(console_handler, False)
                for signum, handler in previous_signals.items():
                    signal.signal(signum, handler)
    return 0
