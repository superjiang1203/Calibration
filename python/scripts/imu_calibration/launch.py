"""Start the camera preview over SSH and open its H5 page locally."""

import argparse
import io
import os
import shlex
import subprocess
import sys
import time
import webbrowser
import zipfile
from getpass import getpass
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Event, Thread
from urllib.request import ProxyHandler, build_opener

from ..remote import connect, load_profile, run_remote, tunnel
from .relay import forward

ROOT = Path(__file__).resolve().parents[3]


def remote_yaml_path(value):
    if isinstance(value, str) and value.startswith(("/", "\\")) and not value.startswith(("//", "\\\\")):
        return value.replace("\\", "/")
    return None


def upload(ssh, directory, geometry, intrinsics, remote_python):
    files = {
        "geometry.yaml": geometry,
        "python/common/GalaxyCamera.py": ROOT / "python/common/GalaxyCamera.py",
        "python/common/VcameraCamera.py": ROOT / "python/common/VcameraCamera.py",
        "python/scripts/sensor_capture/galaxy_controls.py": ROOT
        / "python/scripts/sensor_capture/galaxy_controls.py",
        "python/scripts/sensor_capture/image_zoom.js": ROOT
        / "python/scripts/sensor_capture/image_zoom.js",
        "python/scripts/marker_calibration/checkerboard.py": ROOT
        / "python/scripts/marker_calibration/checkerboard.py",
    }
    if intrinsics is not None:
        files["intrinsics.yml"] = intrinsics
    for path in Path(__file__).resolve().parent.iterdir():
        if path.is_file() and path.suffix in (".py", ".html"):
            files[path.relative_to(ROOT).as_posix()] = path
    archive = io.BytesIO()
    with ssh.open_sftp() as sftp, zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, path in files.items():
            remote_path = remote_yaml_path(path)
            if remote_path is None:
                bundle.write(path, name)
            else:
                try:
                    with sftp.open(remote_path, "rb") as source:
                        bundle.writestr(name, source.read())
                except OSError as error:
                    raise ValueError(f"Cannot read YAML on SSH host: {remote_path}: {error}") from error
    archive.seek(0)
    with ssh.open_sftp() as sftp:
        sftp.putfo(archive, f"{directory}/preview.zip")
    run_remote(
        ssh, remote_python, "-m", "zipfile", "-e", f"{directory}/preview.zip", directory
    )


def launch_local(args, producer):
    stopping = Event()
    with subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "python.scripts.imu_calibration.preview",
            "--geometry",
            str(args.geometry.resolve()),
            *(["--intrinsics", str(args.intrinsics.resolve())] if args.intrinsics else []),
            "--serial",
            args.serial,
            "--camera",
            args.camera,
            "--imu-source",
            args.imu_source,
            *(["--mount-session", str((ROOT / args.mount_session).resolve())] if args.mount_session else []),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            *(["--preview-only"] if args.preview_only else []),
            "--start-paused",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:

        def read_preview():
            for line in process.stdout:
                print(line.rstrip(), flush=True)
                if line.startswith("LIVE_URL "):
                    url = line.split()[1]
                    relay = Thread(target=forward, args=(producer, url, stopping))
                    workers.append(relay)
                    relay.start()
                    if not args.no_browser:
                        webbrowser.open(url)

        workers = []
        reader = Thread(target=read_preview)
        reader.start()
        try:
            return process.wait()
        except KeyboardInterrupt:
            return 0
        finally:
            stopping.set()
            if process.poll() is None:
                process.terminate()
            reader.join()
            for worker in workers:
                worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--intrinsics")
    parser.add_argument("--ssh", metavar="PROFILE")
    parser.add_argument("--local", action="store_true")
    parser.add_argument(
        "--ssh-config", type=Path, default=ROOT / "configs/ssh.local.json"
    )
    parser.add_argument("--host")
    parser.add_argument("--user")
    parser.add_argument("--remote-python")
    parser.add_argument("--serial", default="MAF26040019")
    parser.add_argument("--camera", choices=("galaxy", "vcamera"), default="galaxy")
    parser.add_argument("--imu-source", choices=("icm42670", "rion_imu406"), default="icm42670")
    parser.add_argument("--imu-port", default="auto")
    parser.add_argument("--mount-session")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--imu-baud", type=int, default=115200)
    parser.add_argument("--imu-address", type=int, default=0)
    parser.add_argument("--port", type=int, default=8879)
    parser.add_argument("--remote-port", type=int, default=8789)
    parser.add_argument(
        "--bridge",
        type=Path,
    )
    parser.add_argument("--password-prompt", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.camera == "galaxy" and args.intrinsics is None:
        parser.error("Galaxy requires --intrinsics")
    if args.camera == "vcamera":
        args.intrinsics = None
    rion = args.imu_source == "rion_imu406"
    for name in ("geometry", "intrinsics"):
        value = getattr(args, name)
        if value is not None and (not args.ssh or remote_yaml_path(value) is None):
            setattr(args, name, Path(value).resolve())
    for path in (args.geometry, args.intrinsics):
        if isinstance(path, str):
            continue
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    if rion:
        from importlib.util import find_spec

        if args.local and find_spec("serial") is None:
            parser.error("IMU406 requires pyserial in the Studio Python environment.")
        if not args.imu_port.strip() or args.imu_baud <= 0 or not 0 <= args.imu_address <= 254:
            parser.error("Invalid IMU406 serial port, baud rate or address.")
        producer = [sys.executable, "-u", "-m", "python.scripts.imu_calibration.rion",
                    "--port", args.imu_port, "--baud", str(args.imu_baud),
                    "--address", str(args.imu_address)]
    if args.local:
        if args.ssh:
            parser.error("--local and --ssh are mutually exclusive")
        if not rion:
            relative = "Release/imu_attitude_bridge.exe" if os.name == "nt" else "imu_attitude_bridge"
            bridge = args.bridge or ROOT / "output/imu_attitude/build" / relative
            if not bridge.is_file():
                parser.error(f"ICM42670 / JY931 bridge not found: {bridge}")
            producer = [str(bridge.resolve())]
        return launch_local(args, producer)
    try:
        profile = load_profile(args.ssh_config, args.ssh) if args.ssh else {}
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    host = args.host or profile.get("host", "192.168.1.33")
    user = args.user or profile.get("user", "cair")
    args.remote_python = args.remote_python or profile.get(
        "python", "/home/cair/miniconda3/envs/mod_camera_v2/bin/python"
    )
    if profile and (host, user) != (profile["host"], profile["user"]):
        parser.error("Use a separate SSH profile for a different host or user")
    password = (
        getpass("SSH password: ") if args.password_prompt else profile.get("password")
    )
    with connect(host, user, password, port=profile.get("port", 22)) as ssh:
        if rion:
            if args.imu_port != "auto" and not args.imu_port.startswith("/dev/"):
                parser.error("Linux IMU406 serial port must be auto or a /dev/ path.")
            run_remote(ssh, args.remote_python, "-c", "import serial")
            remote_imu = ["--imu-port", args.imu_port, "--imu-baud", str(args.imu_baud),
                          "--imu-address", str(args.imu_address)]
        else:
            bridge = remote_yaml_path(str(args.bridge)) if args.bridge else profile.get("imu_bridge")
            if not isinstance(bridge, str) or not bridge.startswith("/") or bridge.lower().endswith(".exe"):
                parser.error("Set the Linux IMU bridge absolute path in the SSH profile's imu_bridge field.")
            run_remote(ssh, "test", "-x", bridge)
            remote_imu = ["--imu-bridge", bridge]
        project_dir = profile.get("project_dir") or run_remote(ssh, "pwd")
        mount_output = str(PurePosixPath(project_dir) / "data")
        if args.mount_session:
            if PureWindowsPath(args.mount_session).drive:
                parser.error("IMU 续采路径须指向远端执行主机。")
            session = PurePosixPath(project_dir) / args.mount_session.replace("\\", "/")
            remote_imu.extend(("--mount-session", str(session)))
        directory = run_remote(ssh, "mktemp", "-d", "/tmp/imu-calibration.XXXXXXXX")
        server = None
        channel = None
        try:
            upload(ssh, directory, args.geometry, args.intrinsics, args.remote_python)
            command = shlex.join(
                [
                    args.remote_python,
                    "-u",
                    "-m",
                    "python.scripts.imu_calibration.preview",
                    "--geometry",
                    "geometry.yaml",
                    *(["--intrinsics", "intrinsics.yml"] if args.intrinsics else []),
                    "--serial",
                    args.serial,
                    "--camera",
                    args.camera,
                    "--imu-source",
                    args.imu_source,
                    *remote_imu,
                    "--mount-output",
                    mount_output,
                    "--settings-root",
                    project_dir,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.remote_port),
                    *(["--preview-only"] if args.preview_only else []),
                    "--start-paused",
                ]
            )
            quoted = shlex.quote(directory)
            # Keep the preview attached to this SSH session so disconnects
            # hang up the remote terminal and stop its camera and serial reader.
            _, output, _ = ssh.exec_command(f"cd {quoted} && exec {command} >preview.log 2>&1", get_pty=True)
            channel = output.channel
            for _ in range(40):
                log = run_remote(ssh, "sh", "-c", 'if [ -f "$1" ]; then cat "$1"; fi',
                                 "preview-log", f"{directory}/preview.log")
                port_line = next(
                    (line for line in log.splitlines() if line.startswith("LIVE_URL ")),
                    None,
                )
                if port_line:
                    break
                if "Traceback" in log or channel.exit_status_ready():
                    raise RuntimeError(log)
                time.sleep(0.2)
            else:
                raise RuntimeError(log or "Remote IMU preview did not start")
            server = tunnel(ssh, args.port, int(port_line.rsplit(":", 1)[1]))
            url = f"http://127.0.0.1:{server.server_address[1]}"
            opener = build_opener(ProxyHandler({}))
            for _ in range(30):
                try:
                    with opener.open(f"{url}/status", timeout=1):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(run_remote(ssh, "cat", f"{directory}/preview.log"))
            print(url, flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            while ssh.get_transport().is_active():
                time.sleep(1)
                try:
                    with opener.open(f"{url}/status", timeout=1):
                        continue
                except OSError:
                    log = run_remote(ssh, "tail", "-n", "25", f"{directory}/preview.log")
                    saved = next((line for line in reversed(log.splitlines())
                                  if line.startswith("Results: ")), None)
                    if saved:
                        print(saved, flush=True)
                        break
                    if "IMU_PREVIEW_FINISHED" in log.splitlines():
                        break
                    if channel.exit_status_ready():
                        raise RuntimeError(log or "Remote IMU preview exited")
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:
                server.shutdown()
                server.server_close()
            if channel is not None:
                try:
                    if not channel.exit_status_ready():
                        channel.sendall(b"\x03")
                        deadline = time.monotonic() + 3
                        while not channel.exit_status_ready() and time.monotonic() < deadline:
                            time.sleep(.1)
                except OSError:
                    pass
                finally:
                    channel.close()


if __name__ == "__main__":
    main()
