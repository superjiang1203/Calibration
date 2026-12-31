"""Capture a checkerboard session for sensor intrinsic or extrinsic calibration."""

from pathlib import Path
import time
from collections import deque
from contextlib import nullcontext
from threading import Event, Thread

import cv2
import numpy as np

from ..session_storage import sensor_image_directories, utc_now_iso, write_image, write_json
from ..sensor_capture.orbbec import OrbbecIRSource
from ..sensor_capture.sources import read_sources
from ..sensor_capture.preview import CaptureView
from ..sensor_capture.preview_frames import PreviewFrames, update_rate
from .detection import create_object_points, detect_checkerboard_realtime, draw_subpixel_corners, prepare_gray8, preview_image


def capture_session(config, session_path):
    with CaptureView() as view:
        if (imu := config.get('tracking_imu')) is None:
            return _capture_session(config, session_path, view)
        from ..imu_calibration.rion import receive

        stopping = Event()
        last_error = None

        def feed(packet):
            nonlocal last_error
            config['live_tracking'].imu.feed(packet)
            if packet.get('state') == 'disconnected':
                if packet['message'] != last_error:
                    last_error = packet['message']
                    view.log(f'IMU406 串口：{last_error}')
            elif packet['type'] == 'attitude':
                last_error = None

        worker = Thread(target=receive, args=(*imu, feed, stopping), daemon=True)
        worker.start()
        try:
            return _capture_session(config, session_path, view)
        finally:
            stopping.set()
            worker.join(timeout=2)


def _capture_session(config, session_path, view):
    session = Path(session_path).resolve()
    if session.exists() and any(session.iterdir()):
        raise FileExistsError(f'Capture directory is not empty: {session}')
    sensors, board, settings = config['sensors'], config['board'], config['capture']
    pattern = (board['pattern_cols'], board['pattern_rows']) if board else None
    if pattern:
        create_object_points(pattern, board['square_size_mm'])
    image_directories = sensor_image_directories(sensors)
    adapters = []
    metadata = {'schema_version': 2, 'calibration_type': config['mode'], 'created_at_utc': utc_now_iso(),
                'board': board, 'sensors': [dict(sensor, image_directory=image_directories[sensor['label']])
                                          for sensor in sensors],
                'images': {sensor['label']: [] for sensor in sensors}, 'pairs': []}
    saved_batches = 0
    last_saved = -float('inf')
    labels = [sensor['label'] for sensor in sensors]
    view.title = {
        'sensor_intrinsics': '普通内参 · 相机采集',
        'sensor_extrinsics': '双目外参 · 相机采集',
        'camera_preview': '实时相机预览',
    }[config['mode']]
    dual = len(sensors) == 2 and all(s['sensor_type'] == 'galaxy' for s in sensors)
    shared_ir = len(sensors) == 2 and all(s['sensor_type'] == 'orbbec' and s['stream'].startswith('ir_') for s in sensors) and sensors[0]['sensor_index'] == sensors[1]['sensor_index']
    if dual:
        from ..sensor_capture.preview_frames import PairedFrames
        view.log("Galaxy Stereo 并行取帧，收帧时间差仅供参考。拍摄时请停稳。")
    elif config['mode'] == 'sensor_extrinsics':
        if shared_ir:
            view.log(f"双红外按设备帧时间戳配对，允许差值 ≤ {settings['max_pair_delta_ms']} ms。")
        else:
            view.log("两台相机依次读图，无法比较曝光时刻。每次保存前请停稳，直至两路画面均已刷新并保存完成。")
    groups = {' / '.join(labels): sensors} if shared_ir else {s['label']: [s] for s in sensors}
    view.device_states = dict.fromkeys(groups, 'disconnected')
    view.required_frames = len(labels)
    view.camera_slots = [f"Sensor calibration: {label}" for label in labels]
    view.pair_ready = False
    failed = []
    tracking = config.get('live_tracking')
    ekf = getattr(tracking, 'ekf', None)
    tracking_active = view.tracking_enabled = view.tracking_available = tracking is not None
    has_tip = not dual and getattr(tracking, 'tip', None) is not None
    view.tip_roi_enabled = tracking_active and has_tip
    tracking_error = None
    arrivals = deque()
    solved = deque()
    if dual and sensors[0].get('preview_binning'):
        view.log('Galaxy Stereo · 2×2 硬件像素合并，2248×2248，预览内参已换算。')
    preview_only = config['mode'] == 'camera_preview'
    threaded_preview = view.web and preview_only and len(labels) == 1
    if threaded_preview and tracking is not None:
        from ..marker_calibration.corner_measurement import CornerMeasurement, refine_observations
        view.corner_measurement = CornerMeasurement()
    measurement = view.corner_measurement
    reader = None
    sequence = skipped = 0
    last_frame = None
    if not preview_only:
        metadata.update(capture_split='train', saved_views=[])
        view.capture_split = dict(split='train', train_images=0, validation_images=0)
    if view.web and preview_only and len(labels) == 1:
        view.video_directory = session

    def apply_capture_split():
        if preview_only:
            return
        split = view.take_capture_split()
        if split is not None and split != metadata['capture_split']:
            metadata['capture_split'] = split
            view.capture_split = dict(view.capture_split, split=split)
            view.log('已切换到标定组。' if split == 'train' else '已切换到验证组。')

    def on_read_error(adapter, group, error):
        failed.append((adapter, group))
        view.log(f'{", ".join(sensor["label"] for sensor in group)} 取帧失败：{error}')

    try:
        print('Space: save original images, including any detection failures for review. Q/Esc: finish.')
        if pattern:
            print('Stop the board and sensors before saving. For separate devices, exposure synchronization is not guaranteed.')
            print('T switches to calibration captures; V switches to independent validation captures.')
        while True:
            if not view.video_requested.is_set() and view.video_writer is not None:
                view.stop_video()
            if view.finish.is_set():
                break
            apply_capture_split()
            if reader is not None and not view.requests.empty():
                reader.close()
                reader = None
            if reader is None and not view.prepare_sources(adapters, groups):
                if measurement and measurement.running:
                    measurement.cancel('相机已断开，请重新测量。')
                arrivals.clear()
                view.preview_timing = None
                view.imu_alignment = None
                time.sleep(0.05)
                continue
            acquisition_fps = None
            read_started = time.monotonic()
            if dual:
                if reader is None:
                    reader = PairedFrames(adapters, settings['timeout_ms'])

                images, timestamps, delta_ms = reader.read(
                    lambda key, error: failed.append((key, error)))
                synchronized = False
                view.host_pair_delta_ms = delta_ms
                if failed:
                    reader.close()
                    reader = None
                    view.drop_source(adapters, *failed.pop())
                    continue
            elif threaded_preview:
                adapter, group = adapters[0]
                if reader is None:
                    reader = PreviewFrames(adapter, settings['timeout_ms'])
                    sequence = skipped = 0
                    last_frame = time.monotonic()
                    arrivals.clear()
                try:
                    frame = reader.take(sequence)
                except Exception as error:
                    on_read_error(adapter, group, error)
                    reader.close()
                    reader = frame = None
                images, timestamps, synchronized = {}, {}, False
                if frame is not None:
                    current, image, last_frame, acquisition_fps = frame
                    skipped += current - sequence - 1
                    sequence = current
                    images[labels[0]] = image
                    timestamps[labels[0]] = int(last_frame * 1e6)
                elif not failed and time.monotonic() - last_frame < max(0.5, settings['timeout_ms'] / 1000):
                    continue
            else:
                images, timestamps, synchronized = read_sources(
                    adapters, settings['timeout_ms'], on_error=on_read_error if view.web else None)
            view.tip_roi = None
            received = time.monotonic()
            processing_started = time.perf_counter()
            if not images:
                if measurement and measurement.running:
                    measurement.cancel('相机取帧中断，请重新测量。')
                arrivals.clear()
                view.preview_timing = None
            for adapter, group in failed:
                adapters.remove((adapter, group))
                key = next(key for key, configured in groups.items() if group[0]["label"] == configured[0]["label"])
                view.device_states[key] = 'failed'
                try:
                    adapter.close()
                except Exception as error:
                    view.log(f'{key} 关闭失败：{error}')
            if failed:
                view.stop_video()
                view.refresh_controls(adapters)
                failed.clear()
            view.pair_ready = all(label in images for label in labels)
            if view.pair_ready and synchronized:
                delta_ms = abs(timestamps[labels[1]] - timestamps[labels[0]]) / 1000
                view.pair_ready = delta_ms <= settings['max_pair_delta_ms']
            metadata['capture_mode'] = ('host_paired_galaxy' if dual else 'single_camera' if not pattern else
                                        'synchronized_ir' if synchronized else 'static_board_sequential_reads')
            detected = {}
            tracking_ms = None
            if preview_only and images:
                processing_fps = update_rate(arrivals, received)
                if not threaded_preview:
                    acquisition_fps = (min((v for v in reader.fps.values() if v is not None), default=None)
                                       if dual else processing_fps)
            if dual and tracking is not None:
                if view.pair_ready and view.tracking_enabled:
                    started = time.perf_counter()
                    try:
                        tracking.process([images[key] for key in labels])
                        tracking_error = None
                    except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as error:
                        tracking.reset()
                        if str(error) != tracking_error:
                            tracking_error = str(error)
                            view.log(f'双目追踪失败，{error}')
                    tracking_ms = (time.perf_counter() - started) * 1000
                else:
                    tracking.reset()
                now = time.monotonic()
                if view.pair_ready and tracking.solution is not None:
                    solved.append(now)
                while solved and now - solved[0] > 2:
                    solved.popleft()
            for label in labels:
                image = images.get(label)
                name = f'Sensor calibration: {label}'
                if image is None:
                    detected[label] = False
                    if view.web:
                        view.images.pop(name, None)
                        with view.lock:
                            view.frames = {title: frame for title, frame in view.frames.items() if title != name}
                        continue
                    preview = np.zeros((200, 480), np.uint8)
                    cv2.putText(preview, 'No frame received', (15, 60), cv2.FONT_HERSHEY_SIMPLEX, .7, 255, 2)
                elif not pattern:
                    display = image if image.dtype == np.uint8 else prepare_gray8(image)
                    preview, _ = preview_image(display, settings['preview_max_width'], settings['preview_max_height'],
                                               interpolation=cv2.INTER_LINEAR if threaded_preview or dual else cv2.INTER_AREA)
                    tip_roi = None
                    enabled = view.tracking_enabled
                    if enabled != tracking_active:
                        reset = getattr(tracking, 'reset', None)
                        if reset is not None:
                            reset()
                        tracking_active = enabled
                    if enabled and dual:
                        preview = tracking.draw(labels.index(label), image, preview, delta_ms)
                    elif enabled:
                        tracking_started = time.perf_counter()
                        try:
                            if reader is not None and not getattr(tracking, 'uses_yaml', True) and tracking.adapter is not reader.adapter:
                                with reader.device():
                                    tracking.configure_camera(reader.adapter)
                            if config.get('tracking_imu'):
                                preview = tracking.overlay(image, preview, adapters[0][0], timestamps[label] / 1e6)
                            else:
                                preview = tracking.overlay(image, preview, adapters[0][0])
                            if has_tip:
                                tip_roi = tracking.tip_roi
                            if measurement and measurement.running:
                                try:
                                    observations = refine_observations(image, tracking.observations)
                                    measurement.record(last_frame, observations)
                                except Exception as error:
                                    measurement.cancel(f'角点测量失败，{error}')
                            tracking_error = None
                            tracking_ms = (time.perf_counter() - tracking_started) * 1000
                        except (ValueError, KeyError, RuntimeError, cv2.error) as error:
                            if measurement:
                                measurement.cancel(f'追踪失败，{error}')
                            if hasattr(tracking, "with_hud"):
                                preview = tracking.with_hud(preview, ["Marker tracking unavailable; see camera log"])
                            else:
                                cv2.putText(preview, "Marker overlay unavailable; see camera log", (10, 25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                            if str(error) != tracking_error:
                                tracking_error = str(error)
                                view.log(f'Marker 追踪无法叠加：{error}')
                    with view.lock:
                        show_tracking = enabled and view.tracking_enabled
                        view.tip_roi_enabled = show_tracking and has_tip
                        view.tip_roi = tip_roi if view.tip_roi_enabled else None
                        view.imu_alignment = {'phase': ekf.status} if show_tracking and ekf is not None else None
                    view.preview_timing = {
                        'acquisition_fps': acquisition_fps, 'tracking_ms': tracking_ms,
                        'processing_fps': processing_fps,
                        'stereo_pose_fps': (len(solved) / 2 if dual and enabled and tracking is not None else None),
                        'skipped_frames': skipped if threaded_preview else None,
                        'processing_ms': (time.perf_counter() - processing_started) * 1000,
                        'imu_hz': ekf.imu_hz if show_tracking and ekf is not None else None,
                    }
                else:
                    gray = prepare_gray8(image)
                    found, corners, route, _, _ = detect_checkerboard_realtime(gray, pattern, max_dimension=config['calibration']['detect_max_dim'])
                    detected[label] = found
                    display = image if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8 else gray
                    preview, _ = preview_image(display, settings['preview_max_width'], settings['preview_max_height'])
                    if found:
                        axis_scale = np.array([preview.shape[1] / gray.shape[1], preview.shape[0] / gray.shape[0]], np.float32)
                        draw_subpixel_corners(preview, corners * axis_scale)
                    split_name = 'fit' if metadata['capture_split'] == 'train' else 'verify'
                    text = f"{label}: {'found' if found else 'not found'} / {len(metadata['images'][label])} saved ({split_name})"
                    if dual:
                        text += " | waiting for pair" if delta_ms is None else f" | host dt {delta_ms:.1f} ms"
                    cv2.putText(preview, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (180, 180, 180), 2)
                view.show(name, preview)
            processed = time.monotonic()
            key = view.key()
            if images:
                view.record_frame(read_started, received, processed)
            apply_capture_split()
            if key in (27, ord('q'), ord('Q')):
                break
            if key != ord(' '):
                continue
            if not view.pair_ready:
                view.log('未保存：当前没有收到全部所需相机的有效帧。')
                continue
            if time.monotonic() - last_saved < settings.get('min_interval_seconds', 1.0):
                print('Nothing saved: move the board to a different pose before saving again')
                continue
            save_started = time.monotonic()
            names = {}
            for label in labels:
                if label not in images:
                    continue
                name = f"{image_directories[label]}/{len(metadata['images'][label]):04d}.png"
                write_image(session / name, images[label])
                metadata['images'][label].append(name)
                names[label] = name
            written = time.monotonic()
            capture = {'images': names, 'detection_found': detected,
                       'timestamp_basis': 'host_receive' if dual else 'sensor_exposure' if synchronized else 'host_receive_or_device_mixed',
                       'timestamps_us': {label: timestamps[label] for label in names}}
            if not preview_only:
                capture['split'] = metadata['capture_split']
                metadata['saved_views'].append(capture)
            if len(names) == 2:
                # Compare device timestamps only within a synchronized IR pipeline.
                capture['capture_delta_ms'] = delta_ms if (synchronized or dual) else None
                metadata['pairs'].append(capture.copy())
            for entry in metadata['sensors']:
                label = entry['label']
                if label in images:
                    entry['image_size'] = [images[label].shape[1], images[label].shape[0]]
            for adapter, group in adapters:
                for sensor in group:
                    entry = next(item for item in metadata['sensors'] if item['label'] == sensor['label'])
                    stream = reader.readers[sensor['label']] if dual else reader
                    with stream.device() if stream is not None else nullcontext():
                        entry['capture_metadata'] = adapter.metadata(sensor['label']) if isinstance(adapter, OrbbecIRSource) else adapter.metadata()
                if synchronized:
                    metadata.update(adapter.sdk_pair_metadata())
            write_json(session / 'capture_metadata.json', metadata)
            print(f"PERF save images={len(names)} total_ms={(time.monotonic()-save_started)*1000:.1f} "
                  f"png_write_ms={(written-save_started)*1000:.1f}", flush=True)
            if not saved_batches:
                print(f'Capture session: {session}', flush=True)
            saved_batches += 1
            if not preview_only:
                counter = 'train_images' if capture['split'] == 'train' else 'validation_images'
                view.capture_split = dict(view.capture_split, **{counter: view.capture_split[counter] + 1})
            last_saved = time.monotonic()
            missing = [label for label, found in detected.items() if not found]
            if config['mode'] == 'sensor_extrinsics':
                group_name = '标定组' if capture['split'] == 'train' else '验证组'
                view.log(f'{group_name}已保存第 {view.capture_split[counter]} 对图像，'
                         f'累计 {len(metadata["pairs"])} 对。未检测到棋盘格的相机：{", ".join(missing) or "无"}。')
            else:
                print(f'Saved capture {saved_batches}'
                      + (f'; detection not found: {missing or "none"}' if pattern else ''), flush=True)
            count = settings.get('target_count', 0)
            if count and saved_batches >= count:
                break
    finally:
        if reader is not None:
            reader.close()
        view.stop_video()
        failures = []
        for adapter, _ in reversed(adapters):
            try:
                adapter.close()
            except Exception as error:
                failures.append(str(error))
        if failures:
            raise RuntimeError('Sensor cleanup failed: ' + '; '.join(failures))
    return session
