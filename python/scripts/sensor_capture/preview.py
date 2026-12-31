"""Capture controls shared by local OpenCV windows and SSH browser capture."""

import json
import os
import sys
import time
from collections import deque
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2
from .galaxy_controls import photometry_path, restore_photometry


def require_gui_support():
    gui = next((line.split(':', 1)[1].strip() for line in
                cv2.getBuildInformation().splitlines() if line.strip().startswith('GUI:')), 'UNKNOWN')
    if gui in ('NONE', 'NO', ''):
        raise RuntimeError(f'OpenCV has no GUI support (GUI={gui}). Current Python: {sys.executable}. '
                           'Install GUI-enabled OpenCV in this environment using '
                           'python -m pip install -r requirements-calibration.txt.')


class CaptureView:
    def __init__(self):
        self.web = os.environ.get("CALIBRATION_CAPTURE_WEB") == "1"
        self.images = {}
        self.image_scales = {}
        self.frames = {}
        self.tip_roi_enabled = False
        self.tracking_available = False
        self.tracking_enabled = False
        self.corner_measurement = None
        self.tip_roi = None
        self.tip_roi_frame = (None, "no_pose", None)
        self.published = 0.0
        self.next_preview = 0.0
        self.preview_timing = None
        self.browser_rate = (0., "unknown")
        self.reset_rates()
        self.imu_alignment = None
        self.save = Event()
        self.saving = False
        self.background_save = False
        self.video_requested = Event()
        self.video_directory = None
        self.video_writer = None
        self.video_path = None
        self.video_temporary = None
        self.video_previous = None
        self.video_start = 0.0
        self.video_frames = 0
        self.finish = Event()
        self.pause = Event()
        self.save_on_pause = True
        self.pausable = False
        self.previous_group = Event()
        self.next_group = Event()
        self.group_status = None
        self.capture_split = None
        self._requested_capture_split = None
        self.marker_save_feedback = None
        self.server = None
        self.requests = Queue()
        self.lock = Lock()
        self.logs = deque(maxlen=60)
        self.state = "disconnected"
        self.controls = {}
        self.title = "相机采集"
        self.device_states = {}
        self.pair_ready = None
        self.host_pair_delta_ms = None
        self.required_frames = 1
        self.camera_slots = []
        self.settings_pending = False
        self.connection_pending = False

    def can_save(self):
        return (len(self.frames) >= self.required_frames and self.pair_ready is not False
                and not self.saving and not self.save.is_set() and self._requested_capture_split is None)

    def request_capture_split(self, split):
        with self.lock:
            if self.capture_split is None or self._requested_capture_split is not None or self.save.is_set() or self.saving:
                return False
            if split != self.capture_split["split"]:
                self._requested_capture_split = split
            return True

    def take_capture_split(self):
        with self.lock:
            requested = self._requested_capture_split
            if requested is not None:
                self.capture_split = dict(self.capture_split, split=requested)
                self._requested_capture_split = None
            return requested

    def reset_rates(self):
        self.rate_start = None
        self.frame_count = self.jpeg_count = 0
        self.read_total = self.processing_total = self.jpeg_total = self.worst_frame = 0.
        self.last_publication = self.published

    def record_frame(self, started, received, processed):
        """Summarize the loop without disk I/O or per-frame console traffic."""
        if not self.web:
            return
        now = time.monotonic()
        if self.rate_start is None:
            self.rate_start = self.last_processed = started
        self.worst_frame = max(self.worst_frame, now - self.last_processed)
        self.last_processed = now
        self.frame_count += 1
        self.read_total += received - started
        self.processing_total += processed - received
        if self.published != self.last_publication:
            self.last_publication = self.published
            self.jpeg_count += 1
            self.jpeg_total += self.jpeg_seconds
        elapsed = now - self.rate_start
        if elapsed >= 5:
            self.report_rates()
            self.rate_start = now

    def report_rates(self):
        if not self.frame_count:
            return
        elapsed = self.last_processed - self.rate_start
        browser_time, browser = self.browser_rate
        if self.last_processed - browser_time > 3:
            browser = "unknown"
        timing = self.preview_timing or {}
        def rate(count):
            return f"{count / elapsed:.1f}" if elapsed >= .5 else "unknown"

        acquisition = timing.get("acquisition_fps")
        read_rate = rate(self.frame_count) if acquisition is None else f"{acquisition:.1f}"
        print(f"PERF preview window_s={elapsed:.2f} frames={self.frame_count} "
              f"read_fps={read_rate} process_fps={rate(self.frame_count)} "
              f"pose_fps={timing.get('stereo_pose_fps')} publish_fps={rate(self.jpeg_count)} browser_fps={browser} "
              f"read_wait_ms={1000 * self.read_total / self.frame_count:.1f} "
              f"process_ms={1000 * self.processing_total / self.frame_count:.1f} "
              f"jpeg_ms={1000 * self.jpeg_total / max(1, self.jpeg_count):.1f} "
              f"max_gap_ms={1000 * self.worst_frame:.1f} skipped={timing.get('skipped_frames') or 0}",
              flush=True)
        self.reset_rates()

    def log(self, message):
        with self.lock:
            self.logs.append({"time": time.time(), "message": message})
        print(message, flush=True)

    def __enter__(self):
        if not self.web:
            require_gui_support()
            return self

        page = Path(__file__).with_name("preview.html").read_bytes()
        zoom_script = Path(__file__).with_name("image_zoom.js").read_bytes()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # Page switches and cancelled frame requests close the HTTP socket.
                    self.close_connection = True

            def do_GET(self):
                revision = None
                tip = None
                if self.path == "/":
                    content, kind = page, "text/html; charset=utf-8"
                elif self.path == "/image_zoom.js":
                    content, kind = zoom_script, "text/javascript; charset=utf-8"
                elif self.path.partition("?")[0] == "/frame.jpg":
                    query = parse_qs(urlsplit(self.path).query)
                    name = query.get("camera", [None])[0]
                    with view.lock:
                        frames, revision = view.frames, str(view.published)
                        if query.get("roi") == ["tip"]:
                            tip = view.tip_roi_frame if frames else (None, "no_pose", None)
                    content = tip[0] if tip else (frames.get(name) if name is not None else next(iter(frames.values()), None))
                    if query.get("after", [None])[0] == revision:
                        content = None
                    kind = "image/jpeg"
                elif self.path == "/tracking/samples" and view.corner_measurement:
                    measurement = view.corner_measurement
                    with measurement.lock:
                        samples = measurement.samples.copy() if not measurement.running and not measurement.error else []
                    content, kind = json.dumps(samples).encode(), "application/json"
                elif self.path == "/status":
                    rate = self.headers.get("X-Display-FPS")
                    if rate in ("hidden", "idle") or (rate and rate.isascii() and rate.isdigit() and len(rate) <= 4):
                        view.browser_rate = (time.monotonic(), rate)
                    with view.lock:
                        status = dict(
                            state=view.state,
                            logs=list(view.logs),
                            controls=view.controls,
                            video_enabled=view.video_directory is not None,
                            video_recording=view.video_writer is not None,
                            video_requested=view.video_requested.is_set(),
                            has_frame=bool(view.frames),
                            cameras=list(view.frames),
                            camera_slots=view.camera_slots,
                            frame_revision=view.published,
                            preview_timing=view.preview_timing,
                            imu_alignment=view.imu_alignment,
                            tip_roi_enabled=view.tip_roi_enabled,
                            tracking_available=view.tracking_available,
                            tracking_enabled=view.tracking_enabled,
                            corner_measurement=view.corner_measurement.status() if view.corner_measurement else None,
                            group=view.group_status,
                            capture_split=view.capture_split,
                            can_pause=view.pausable or view.group_status is not None,
                            marker_save_feedback=view.marker_save_feedback,
                            title=view.title,
                            devices=dict(view.device_states),
                            can_save=view.can_save(),
                            host_pair_delta_ms=view.host_pair_delta_ms if len(view.frames) == 2 else None,
                            saving=view.saving,
                            settings_pending=view.settings_pending,
                            connection_pending=view.connection_pending,
                            camera_active=view.connection_pending or (
                                any(value in ("connected", "connecting", "disconnecting") for value in view.device_states.values())
                                if view.device_states else view.state in ("connected", "connecting", "disconnecting")
                            ),
                        )
                    content, kind = json.dumps(status).encode(), "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200 if content else 204)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                if revision is not None:
                    self.send_header("X-Frame-Revision", revision)
                if tip is not None:
                    self.send_header("X-Tip-State", tip[1])
                    if tip[2] is not None:
                        self.send_header("X-Tip-Distance-Px", f"{tip[2]:.3f}")
                self.end_headers()
                if content:
                    self.wfile.write(content)

            def do_POST(self):
                if view.settings_pending and self.path not in ("/pause", "/abort"):
                    self.send_error(409, "Waiting for camera setting readback")
                    return
                if self.path in ("/capture/split/train", "/capture/split/test"):
                    split = self.path.rsplit("/", 1)[-1]
                    if not view.request_capture_split(split):
                        self.send_error(409, "Capture split unavailable or capture pending")
                        return
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path == "/tracking/measure":
                    with view.lock:
                        if (not view.corner_measurement or not view.tracking_enabled or view.connection_pending
                                or not view.can_save() or not view.corner_measurement.start()):
                            self.send_error(409)
                            return
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path in ("/tracking/on", "/tracking/off"):
                    with view.lock:
                        if (not view.tracking_available or view.connection_pending
                                or view.video_requested.is_set() or view.video_writer is not None):
                            self.send_error(409, "Tracking switch unavailable")
                            return
                        view.tracking_enabled = self.path == "/tracking/on"
                        if not view.tracking_enabled:
                            if view.corner_measurement:
                                view.corner_measurement.cancel("已关闭靶标追踪，请重新测量。")
                            view.tip_roi = None
                            view.tip_roi_enabled = False
                            view.imu_alignment = None
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path in ("/connect", "/disconnect", "/settings"):
                    payload = None
                    if self.path == "/settings" or self.headers.get("Content-Length", "0") != "0":
                        try:
                            size = int(self.headers.get("Content-Length", "0"))
                            if not 0 < size <= 1024:
                                raise ValueError
                            payload = json.loads(self.rfile.read(size))
                            if not isinstance(payload, dict):
                                raise ValueError("Expected an object")
                        except (ValueError, TypeError):
                            self.send_error(400)
                            return
                    if self.path == "/settings":
                        result = Future()
                        with view.lock:
                            if view.settings_pending or view.connection_pending:
                                self.send_error(409, "Camera operation in progress")
                                return
                            view.settings_pending = True
                        view.requests.put((self.path, (payload, result)))
                        try:
                            status, body = 200, {"settings": result.result(timeout=20)}
                        except Exception as error:
                            status, body = 409, {"error": str(error) or "等待设备回读超时"}
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.end_headers()
                        self.wfile.write(json.dumps(body).encode())
                        return
                    with view.lock:
                        if view.connection_pending or view.settings_pending:
                            self.send_error(409, "Camera operation in progress")
                            return
                        view.connection_pending = True
                    view.requests.put((self.path, payload))
                    self.send_response(202)
                    self.end_headers()
                    return
                if self.path not in (
                    "/save",
                    "/finish",
                    "/pause",
                    "/abort",
                    "/group/previous",
                    "/group/next",
                    "/video/start",
                    "/video/stop",
                ):
                    self.send_error(404)
                    return
                if self.path == "/save":
                    with view.lock:
                        ready = view.can_save()
                        if ready:
                            view.save.set()
                    if not ready:
                        self.send_error(409, "Waiting for all required camera frames or split change")
                        return
                    self.send_response(204)
                    self.end_headers()
                    return
                group_controls = {"/group/previous": "can_previous", "/group/next": "can_advance"}
                if self.path in group_controls:
                    if view.saving or view.save.is_set() or not (view.group_status or {}).get(group_controls[self.path]):
                        self.send_error(409, "Group navigation unavailable")
                        return
                    event = view.previous_group if self.path == "/group/previous" else view.next_group
                    self.send_response(204)
                    self.end_headers()
                    event.set()
                    return
                if self.path in ("/pause", "/abort") and not (view.pausable or view.group_status is not None):
                    self.send_error(409, "Pause requires a resumable capture")
                    return
                if self.path == "/finish" and view.group_status is not None and not view.group_status["complete"]:
                    self.send_error(409, "Marker capture coverage is incomplete")
                    return
                if self.path.startswith("/video/"):
                    if view.video_directory is None or (self.path == "/video/start" and not view.can_save()):
                        self.send_error(409, "Video recording requires a ready camera preview")
                        return
                    with view.lock:
                        if self.path == "/video/start":
                            view.video_requested.set()
                        else:
                            view.video_requested.clear()
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path == "/abort":
                    view.save_on_pause = False
                event = view.pause if self.path in ("/pause", "/abort") else view.finish
                self.send_response(204)
                self.end_headers()
                event.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"CALIBRATION_CAPTURE_PORT={self.server.server_port}", flush=True)
        return self

    def prepare(self, adapters, opener):
        """Perform all device operations on the capture thread."""
        if not self.web:
            if not adapters:
                adapters.extend(opener())
                self.restore_controls(adapters)
            return bool(adapters)
        try:
            action, payload = self.requests.get_nowait()
        except Empty:
            return bool(adapters)
        if action == "/connect" and not adapters and not self.finish.is_set():
            started = time.monotonic()
            self.state = "connecting"
            self.log("正在初始化相机 SDK 并打开配置的设备…")
            try:
                adapters.extend(opener())
                self.restore_controls(adapters)
                self.state = "connected"
                self.log(f"相机已打开，等待首帧（{time.monotonic() - started:.2f} 秒）")
                self.refresh_controls(adapters)
            except Exception as error:
                self.state = "failed"
                self.log(
                    f"相机连接失败（{time.monotonic() - started:.2f} 秒）：{error}"
                )
        elif action == "/disconnect" and adapters:
            self.report_rates()
            self.state = "disconnecting"
            self.save.clear()
            with self.lock:
                self.frames = {}
            self.images.clear()
            for adapter, _ in reversed(adapters):
                try:
                    adapter.close()
                except Exception as error:
                    self.log(f"关闭相机失败：{error}")
            adapters.clear()
            self.controls = {}
            self.state = "disconnected"
            self.log("已结束采集流并关闭相机")
        elif action == "/settings":
            self.complete_setting(payload, adapters)
        if action in ("/connect", "/disconnect"):
            self.connection_pending = False
        return bool(adapters)

    def prepare_sources(self, adapters, groups):
        """Manage each independently openable device on the capture thread."""
        from .sources import open_sources

        if not self.web:
            return self.prepare(adapters, lambda: open_sources([s for group in groups.values() for s in group]))
        try:
            action, payload = self.requests.get_nowait()
        except Empty:
            return bool(adapters)
        if action == "/settings":
            self.complete_setting(payload, adapters)
            return bool(adapters)
        self.report_rates()
        selected = (payload or {}).get("device")
        for key, sensors in groups.items():
            if selected is not None and key != selected:
                continue
            labels = {sensor["label"] for sensor in sensors}
            current = next((pair for pair in adapters if pair[1][0]["label"] in labels), None)
            if action == "/connect" and current is None:
                self.device_states[key] = "connecting"
                try:
                    opened = open_sources(sensors)
                    adapters.extend(opened)
                    self.restore_controls(opened)
                    self.device_states[key] = "connected"
                    self.log(f"{key} 已连接，等待首帧。")
                except Exception as error:
                    self.device_states[key] = "failed"
                    self.log(f"{key} 连接失败：{error}")
            elif action == "/disconnect" and current is not None:
                self.stop_video()
                self.save.clear()
                self.pair_ready = False
                self.host_pair_delta_ms = None
                adapters.remove(current)
                self.device_states[key] = "disconnected"
                try:
                    current[0].close()
                except Exception as error:
                    self.log(f"{key} 关闭失败：{error}")
                for label in labels:
                    name = f"Sensor calibration: {label}"
                    self.images.pop(name, None)
                    with self.lock:
                        self.frames = {title: frame for title, frame in self.frames.items() if title != name}
        self.refresh_controls(adapters)
        self.state = ("connected" if adapters else
                      "failed" if "failed" in self.device_states.values() else "disconnected")
        self.connection_pending = False
        return bool(adapters)

    def drop_source(self, adapters, key, error):
        """Reader has been stopped. Release only the failed device, leaving peers available."""
        current = next(pair for pair in adapters if pair[1][0]["label"] == key)
        self.pair_ready = False
        self.host_pair_delta_ms = None
        self.save.clear()
        self.device_states[key] = "failed"
        adapters.remove(current)
        self.log(f"{key} 取帧失败，{error}")
        try:
            current[0].close()
        except Exception as exc:
            self.log(f"{key} 关闭失败，{exc}")
        name = f"Sensor calibration: {key}"
        self.images.pop(name, None)
        with self.lock:
            self.frames.pop(name, None)
        self.refresh_controls(adapters)
        self.state = "connected" if adapters else "failed"

    def complete_setting(self, request, adapters):
        payload, result = request
        try:
            label, field = payload["label"], payload["field"]
            if field not in ("exposure_us", "gain") or label not in self.controls:
                raise ValueError("此设备或参数不支持实时调节")
            adapter, group = next((adapter, group) for adapter, group in adapters if group[0]["label"] == label)
            adapter.set_live_setting(field, float(payload["value"]))
            self.refresh_controls(adapters)
            self.log(f"{label} {field} 回读值：{self.controls[label][field]['cur']}")
        except Exception as error:
            self.log(f"修改相机参数失败：{error}")
            self.settings_pending = False
            result.set_exception(error)
        else:
            self.settings_pending = False
            result.set_result(self.controls)

    def control_path(self, sensor):
        return photometry_path(f"{sensor['sensor_type']}/{sensor.get('stream', '')}/{sensor['label']}")

    def restore_controls(self, adapters):
        for adapter, group in adapters:
            if not hasattr(adapter, "live_settings"):
                continue
            path = self.control_path(group[0])
            try:
                restore_photometry(path, adapter.live_settings, adapter.set_live_setting, self.log)
            except Exception as error:
                self.log(f"恢复相机参数失败：{error}")

    def refresh_controls(self, adapters):
        controls = {}
        for adapter, group in adapters:
            if not hasattr(adapter, "live_settings"):
                continue
            try:
                values = adapter.live_settings()
                if values:
                    controls[group[0]["label"]] = values
            except Exception as error:
                self.log(f"读取曝光和增益失败：{error}")
        self.controls = controls
        for name, settings in controls.items():
            values = " ".join(f"{field}={spec['cur']}" for field, spec in settings.items()
                              if isinstance(spec, dict) and 'cur' in spec)
            print(f"PERF camera {name} {values}", flush=True)

    def __exit__(self, *_args):
        self.report_rates()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        elif not self.web:
            cv2.destroyAllWindows()

    def open_window(self, title, width, height):
        if not self.web:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, width, height)
            self.image_scales[title] = 1.0
            cv2.setMouseCallback(title, self.zoom_window, title)

    def zoom_window(self, event, _x, _y, flags, title):
        modifiers = cv2.EVENT_FLAG_ALTKEY | cv2.EVENT_FLAG_CTRLKEY | cv2.EVENT_FLAG_SHIFTKEY
        if event != cv2.EVENT_MOUSEWHEEL or flags & modifiers != cv2.EVENT_FLAG_ALTKEY:
            return
        delta = (flags >> 16) & 0xffff
        if delta:
            scale = self.image_scales[title]
            self.image_scales[title] = max(1.0, min(8.0, scale * (1 / 1.15 if delta & 0x8000 else 1.15)))

    def show(self, title, image):
        if self.video_requested.is_set():
            try:
                self.write_video_frame(image)
            except (OSError, RuntimeError, cv2.error) as error:
                self.stop_video(save=False)
                self.log(f"录像失败：{error}")
        self.images[title] = image if self.web else None
        if not self.web:
            scale = self.image_scales.get(title, 1.0)
            if scale > 1:
                height, width = image.shape[:2]
                w, h = max(1, round(width / scale)), max(1, round(height / scale))
                x, y = (width - w) // 2, (height - h) // 2
                image = cv2.resize(image[y:y + h, x:x + w], (width, height))
            cv2.imshow(title, image)

    def write_video_frame(self, image):
        fps = 20
        now = time.monotonic()
        width, height = image.shape[1::-1]
        size = (width - width % 2, height - height % 2)
        frame = image[:size[1], :size[0]]
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        frame = frame.copy(order="C")
        if self.video_writer is None:
            self.video_directory.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"preview_{stamp}_{uuid4().hex[:8]}"
            self.video_path = self.video_directory / f"{filename}.mp4"
            self.video_temporary = self.video_directory / f"{filename}.partial.mp4"
            writer = cv2.VideoWriter(str(self.video_temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                writer.release()
                raise RuntimeError("无法创建 MP4 文件，请检查 OpenCV 视频后端和目录写入权限。")
            self.video_writer = writer
            self.video_start = now
            self.video_frames = 0
            self.video_previous = frame
            self.log("已开始录制相机预览。")
            print(f"Capture session: {self.video_directory}", flush=True)
        if frame.shape != self.video_previous.shape:
            self.stop_video()
            self.log("画面分辨率变化，当前录像已结束。")
            return
        target = int((now - self.video_start) * fps)
        while self.video_frames < target:
            self.video_writer.write(self.video_previous)
            self.video_frames += 1
        if self.video_frames == target:
            self.video_writer.write(frame)
            self.video_frames += 1
        self.video_previous = frame

    def stop_video(self, *, save=True):
        self.video_requested.clear()
        writer, self.video_writer = self.video_writer, None
        if writer is not None:
            writer.release()
        if self.video_temporary is None:
            return
        try:
            if save and writer is not None:
                self.video_temporary.replace(self.video_path)
                self.log(f"MP4 已保存：{self.video_path}")
            else:
                self.video_temporary.unlink(missing_ok=True)
        except OSError as error:
            self.log(f"MP4 文件处理失败：{error}")
        finally:
            self.video_temporary = self.video_path = self.video_previous = None

    def key(self):
        if not self.web:
            key = cv2.waitKey(1) & 0xFF
            titles = self.image_scales if self.pausable else self.images
            for title in titles:
                try:
                    visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    if not self.pausable:
                        raise
                    visible = 0
                if visible < 1:
                    if self.pausable:
                        self.save_on_pause = False
                        self.pause.set()
                        return -1
                    return 27
            if self.capture_split is not None:
                if key in (ord("t"), ord("T")):
                    self.request_capture_split("train")
                    return -1
                if key in (ord("v"), ord("V")):
                    self.request_capture_split("test")
                    return -1
            return key

        if self.finish.is_set():
            return 27
        if self.settings_pending:
            return -1
        if self.previous_group.is_set():
            self.previous_group.clear()
            return ord("p")
        if self.next_group.is_set():
            self.next_group.clear()
            return ord("n")
        now = time.monotonic()
        # Publish each new stereo pose immediately. Browser polling remains capped at 30 Hz.
        stereo = self.pair_ready and (self.preview_timing or {}).get("stereo_pose_fps") is not None
        if self.images and (stereo or now >= self.next_preview):
            interval = 1 / 30
            # Preserve the 30 Hz clock when a camera frame arrives between ticks.
            # Restart after a stall instead of replaying missed publications.
            if stereo or now - self.next_preview >= interval:
                self.next_preview = now + interval
            else:
                self.next_preview += interval
            frames = {}
            for name, image in self.images.items():
                ok, jpeg = cv2.imencode(".jpg", image)
                if ok:
                    frames[name] = jpeg.tobytes()
            if frames:
                first_preview = not self.frames
                tip_frame = (None, "no_pose", None)
                if self.tip_roi is not None:
                    roi, state, distance = self.tip_roi
                    if roi is not None:
                        ok, jpeg = cv2.imencode(".jpg", roi)
                        if ok:
                            tip_frame = (jpeg.tobytes(), state, distance)
                    else:
                        tip_frame = (None, state, distance)
                with self.lock:
                    self.frames, self.published = frames, now
                    self.jpeg_seconds = time.monotonic() - now
                    self.tip_roi_frame = tip_frame
                if first_preview:
                    self.log("已收到首张预览图")
        if self.save.is_set():
            with self.lock:
                self.saving = self.background_save
                self.save.clear()
            return ord(" ")
        return -1
