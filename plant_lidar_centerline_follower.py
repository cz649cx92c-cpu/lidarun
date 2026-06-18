#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_ROOT = Path(__file__).resolve().parent.parent / "control"
if str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))

from fw_mini_controller import BodyCommand, FWMiniController, IOCommand, SteeringCommand, auto_park  # noqa: E402
from fw_mini_status_reader import build_snapshot, decode_msg, open_can_bus  # noqa: E402
from row_geometry import RowEstimate, RowFollowerConfig, estimate_row  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402


@dataclass
class MotionSendState:
    unlock_sequence: list[bool]
    unlock_request_active: bool = False
    motion_unlock_armed: bool = True
    unlock_confirmed_until: float = 0.0
    motion_unlocked_session: bool = False
    unlock_force_started_at: float = 0.0
    last_unlock_pulse_ts: float = 0.0
    last_cmd_log_ts: float = 0.0
    last_sent_gear: str | None = None
    startup_unlock_pending: int = 8

    @classmethod
    def create(cls) -> "MotionSendState":
        return cls(unlock_sequence=[])

    def queue_unlock_sequence(self) -> None:
        sequence = [True, True, False, False]
        if not self.unlock_sequence:
            self.unlock_sequence = sequence.copy()
        else:
            self.unlock_sequence.extend(sequence)


def _normalize_feedback_gear(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    mapping = {
        "0": "neutral",
        "1": "park",
        "2": "neutral",
        "6": "4t4d",
        "8": "crab",
    }
    return mapping.get(text, text)


def _gear_code_for_log(gear: str) -> int:
    normalized = str(gear or "").strip().lower()
    if normalized == "crab":
        return 8
    if normalized in {"4t4d", "4wd", "6"}:
        return 6
    return 2


@dataclass
class ControlState:
    body: BodyCommand
    steering: SteeringCommand | None
    io: IOCommand
    sequence: int = 0


def _history_median(history: list[tuple[float, float]]) -> float:
    if not history:
        return 0.0
    return float(np.median(np.asarray([value for _ts, value in history], dtype=np.float64)))


class CommandSender:
    def __init__(
        self,
        interface: str,
        channel: str,
        bitrate: int,
        period_s: float,
        initial_state: ControlState,
        startup_unlock_cycles: int = 0,
        command_timeout_s: float = 0.0,
    ) -> None:
        self.interface = interface
        self.channel = channel
        self.bitrate = int(bitrate)
        self.period_s = float(period_s)
        self.command_timeout_s = max(0.0, float(command_timeout_s))
        self.startup_unlock_cycles = max(0, int(startup_unlock_cycles))
        self._unlock_pending = self.startup_unlock_cycles
        self._state = initial_state
        self._last_update_ts = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._controller: FWMiniController | None = None
        self._error: BaseException | None = None
        self._feedback: dict[str, Any] = {}
        self._unlock_sequence: list[bool] = []
        self._unlock_confirmed_until = 0.0
        self._motion_unlocked_session = False
        self._unlock_request_active = False
        self._motion_unlock_armed = True
        self._unlock_force_started_at = 0.0
        self._last_unlock_pulse_ts = 0.0
        self._last_sent_gear: str | None = None
        self._last_motion_log_ts = 0.0
        self._active_gear_sync_count = 0
        self._runtime_state: dict[str, Any] = {
            "waiting_unlock": False,
            "motion_active": False,
            "effective_unlock_ok": False,
            "gear_sync_wait": False,
            "gear_sync_count": 0,
            "sent_body_vx": 0.0,
            "sent_body_vy": 0.0,
            "sent_body_wz": 0.0,
            "unlock_now": False,
            "unlock_fallback": False,
            "unlock_wait_s": 0.0,
            "command_stale": False,
            "command_age_s": 0.0,
        }
        self._stop_requested = False

    def _log_runtime(self, message: str) -> None:
        print(f"[can] {message}", flush=True)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fwmini-can-sender", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        if self._error is not None:
            raise RuntimeError(f"failed to start CAN sender: {self._error}") from self._error

    def update(self, body: BodyCommand, steering: SteeringCommand | None, io: IOCommand) -> None:
        with self._lock:
            self._state = ControlState(body=body, steering=steering, io=io, sequence=self._state.sequence + 1)
            self._last_update_ts = time.monotonic()

    def request_unlock(self, cycles: int = 8) -> None:
        with self._lock:
            self._unlock_pending = max(self._unlock_pending, int(cycles))

    def feedback_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = dict(self._feedback)
            snapshot["_runtime"] = dict(self._runtime_state)
            return snapshot

    def _queue_unlock_sequence(self, repeat: int = 1) -> None:
        sequence = [True, True, False, False] * max(1, int(repeat))
        if not self._unlock_sequence:
            self._unlock_sequence = sequence.copy()
        else:
            self._unlock_sequence.extend(sequence)

    def _run(self) -> None:
        try:
            self._log_runtime("CommandSender thread starting")
            controller = FWMiniController(self.interface, self.channel, self.bitrate)
            self._controller = controller
            self._ready.set()
            next_tick = time.monotonic()
            while not self._stop.is_set():
                with self._lock:
                    state = self._state
                    command_age_s = time.monotonic() - self._last_update_ts
                    if self._unlock_pending > 0:
                        self._queue_unlock_sequence(max(1, self._unlock_pending // 4))
                        self._unlock_pending = 0

                command_stale = self.command_timeout_s > 0.0 and command_age_s > self.command_timeout_s
                if command_stale and state.body.gear not in {"park", "neutral"}:
                    state = ControlState(
                        body=BodyCommand(gear=state.body.gear, vx=0.0, vy=0.0, wz=0.0),
                        steering=state.steering,
                        io=state.io,
                        sequence=state.sequence,
                    )

                io_feedback = self._feedback.get("io_fb", {})
                gear = state.body.gear
                steering_feedback = self._feedback.get("steering_ctrl_fb", {})
                if gear != self._last_sent_gear:
                    self._log_runtime(f"gear request {self._last_sent_gear}->{gear}")
                    controller.send_body(BodyCommand(gear=gear, vx=0.0, vy=0.0, wz=0.0))
                    if gear != "4t4d" and state.steering is not None:
                        controller.send_steering(SteeringCommand(gear=gear, speed=0.0, angle=state.steering.angle))
                    self._last_sent_gear = gear
                    self._active_gear_sync_count = 0

                reported_unlock_ok = bool(io_feedback.get("unlock_ok", False))
                now = time.monotonic()
                self._active_gear_sync_count = 1000
                if reported_unlock_ok:
                    self._unlock_confirmed_until = now + 2.0
                    self._motion_unlocked_session = True
                    self._unlock_request_active = False
                    self._unlock_force_started_at = 0.0
                effective_unlock_ok = (
                    self._motion_unlocked_session
                    or reported_unlock_ok
                    or now < self._unlock_confirmed_until
                )
                motion_active = state.body.gear not in {"park", "neutral"} and any(
                    abs(value) > 1e-6 for value in (state.body.vx, state.body.vy, state.body.wz)
                )
                waiting_unlock = motion_active and not effective_unlock_ok
                if motion_active and self._motion_unlock_armed:
                    self._unlock_request_active = True
                    self._queue_unlock_sequence()
                    self._motion_unlock_armed = False
                    self._unlock_force_started_at = now
                    self._last_unlock_pulse_ts = now
                elif self._unlock_request_active and not effective_unlock_ok and not self._unlock_sequence:
                    self._queue_unlock_sequence()
                    self._last_unlock_pulse_ts = now
                elif not motion_active:
                    self._motion_unlock_armed = True
                    self._unlock_force_started_at = 0.0
                    self._last_unlock_pulse_ts = 0.0

                unlock_wait_s = 0.0
                unlock_fallback = False
                if motion_active and not effective_unlock_ok:
                    if self._unlock_force_started_at <= 0.0:
                        self._unlock_force_started_at = now
                    unlock_wait_s = now - self._unlock_force_started_at
                    if unlock_wait_s >= 0.6:
                        effective_unlock_ok = True
                        waiting_unlock = False
                        unlock_fallback = True
                        self._motion_unlocked_session = True

                gear_sync_wait = False
                if motion_active and not self._unlock_sequence and now - self._last_unlock_pulse_ts >= 0.8:
                    self._queue_unlock_sequence()
                    self._last_unlock_pulse_ts = now

                body_cmd = state.body
                steering_cmd = state.steering
                if body_cmd.gear != "crab":
                    controller.send_body(body_cmd)
                if steering_cmd is not None and steering_cmd.gear != "4t4d":
                    controller.send_steering(steering_cmd)

                io_cmd = state.io
                unlock_now = self._unlock_sequence.pop(0) if self._unlock_sequence else False
                if motion_active and state.body.gear in {"4t4d", "crab"}:
                    unlock_now = True
                if unlock_now:
                    io_cmd = IOCommand(
                        light_mode=state.io.light_mode,
                        unlock=True,
                        low_beam=state.io.low_beam,
                        turn=state.io.turn,
                        brake=state.io.brake,
                    )
                if io_cmd.active() or unlock_now or bool(self._unlock_sequence):
                    controller.send_io(io_cmd)
                if motion_active and now - self._last_motion_log_ts >= 1.0:
                    self._log_runtime(
                        "send "
                        f"gear={body_cmd.gear} vx={body_cmd.vx:+.3f} "
                        f"wz={body_cmd.wz:+.2f} unlock={unlock_now} "
                        f"fb_unlock={reported_unlock_ok} steer_sync={str(steering_feedback.get('gear', '-'))}"
                    )
                    self._last_motion_log_ts = now

                with self._lock:
                    self._runtime_state = {
                        "waiting_unlock": waiting_unlock,
                        "motion_active": motion_active,
                        "effective_unlock_ok": effective_unlock_ok,
                        "gear_sync_wait": gear_sync_wait,
                        "gear_sync_count": self._active_gear_sync_count,
                        "sent_body_vx": body_cmd.vx,
                        "sent_body_vy": body_cmd.vy,
                        "sent_body_wz": body_cmd.wz,
                        "send_steering_angle": None if steering_cmd is None else float(steering_cmd.angle),
                        "send_steering_zeroed": bool(steering_cmd is not None and abs(float(steering_cmd.angle)) < 1e-6),
                        "unlock_now": unlock_now,
                        "unlock_fallback": unlock_fallback,
                        "unlock_wait_s": unlock_wait_s,
                        "command_stale": command_stale,
                        "command_age_s": command_age_s,
                    }

                msgs = controller.poll(limit=10)
                if msgs:
                    with self._lock:
                        for msg in msgs:
                            self._feedback[msg["name"]] = msg["data"]
                next_tick += self.period_s
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.monotonic()
        except BaseException as exc:
            self._log_runtime(f"CommandSender error: {exc!r}")
            self._error = exc
            self._ready.set()
        finally:
            self._log_runtime(f"CommandSender thread exiting stop_requested={self._stop_requested}")
            controller = self._controller
            if controller is not None:
                try:
                    if self._stop_requested:
                        auto_park(controller, self.period_s)
                finally:
                    controller.close()

    def stop(self) -> None:
        self._stop_requested = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._error is not None:
            raise RuntimeError(f"CAN sender stopped with error: {self._error}") from self._error


class CANFeedbackReader:
    def __init__(self, interface: str, channel: str, bitrate: int) -> None:
        _, self.bus = open_can_bus(interface, channel, bitrate, passive=True)
        self.latest: dict[str, Any] = {}

    def poll(self, timeout: float = 0.0, limit: int = 50) -> dict[str, Any]:
        count = 0
        while count < limit:
            msg = self.bus.recv(timeout=timeout if count == 0 else 0.0)
            if msg is None:
                break
            decoded = decode_msg(msg.arbitration_id, bytes(msg.data))
            if decoded:
                self.latest[decoded["name"]] = decoded["data"]
            count += 1
        return self.latest

    def snapshot(self) -> dict[str, Any]:
        return build_snapshot(self.latest) if self.latest else {}

    def close(self) -> None:
        self.bus.shutdown()


class PlantRowFollower(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("plant_lidar_centerline_follower")
        self.args = args
        self.scan_lock = threading.Lock()
        self.last_scan: LaserScan | None = None
        self.last_scan_time = 0.0
        self.last_estimate = RowEstimate(found=False)
        self.last_good_row_width = float(args.row_width)
        self.last_found_time = 0.0
        self.last_filtered_center_y = 0.0
        self.last_good_center_y = 0.0
        self.last_error_y = 0.0
        self.last_direct_error_y = 0.0
        self.last_reverse_line_error_y = 0.0
        self.valid_mode_streak = 0
        self.last_cmd_vx = 0.0
        self.last_cmd_wz = 0.0
        self.last_steering_angle = 0.0
        self.last_steering_feedback_angle = 0.0
        self.wz_not_following_count = 0
        self.side_lock = "unknown"
        self.side_lock_score = {"left": 0, "right": 0, "both": 0}
        self.stable_center_line: tuple[float, float] | None = None
        self.last_debug: dict[str, Any] = {}
        self.last_good_cmd = BodyCommand(gear=args.gear, vx=0.0, vy=0.0, wz=0.0)
        self.send_state = MotionSendState.create()
        self.center_history: list[tuple[float, float]] = []
        self.row_cfg = RowFollowerConfig(
            row_width=float(args.row_width),
            min_row_width=float(args.min_row_width),
            max_row_width=float(args.max_row_width),
            lookahead_x=float(args.lookahead_x),
            forward_min=float(args.forward_min),
            forward_max=float(args.forward_max),
            lateral_limit=float(args.lateral_limit),
            range_min=float(args.range_min),
            range_max=float(args.range_max),
            bin_size=float(args.bin_size),
            min_points=int(args.min_points),
            min_bins=int(args.min_bins),
            min_line_bins=int(args.min_line_bins),
            min_side_points_per_bin=int(args.min_side_points_per_bin),
            center_deadband=float(args.center_deadband),
            left_percentile=float(args.left_percentile),
            right_percentile=float(args.right_percentile),
            sensor_yaw_deg=float(args.sensor_yaw_deg),
            lidar_yaw_correction_deg=float(args.lidar_yaw_correction_deg),
            lidar_x_offset_m=float(args.lidar_x_offset_m),
            lidar_y_offset_m=float(args.lidar_y_offset_m),
            vehicle_half_width=0.5 * float(args.vehicle_width),
            safety_margin=float(args.safety_margin),
            center_jump_reject=float(args.center_jump_reject),
            one_side_center_jump_reject=float(args.one_side_center_jump_reject),
        )
        initial_gear = self._normalized_gear()
        self.sender = CommandSender(
            args.interface,
            args.channel,
            args.bitrate,
            period_s=max(0.02, float(args.control_period)),
            initial_state=ControlState(
                body=BodyCommand(gear=initial_gear, vx=0.0, vy=0.0, wz=0.0),
                steering=SteeringCommand(gear=initial_gear, speed=0.0, angle=self.last_steering_angle),
                io=IOCommand(light_mode="free" if args.low_beam else "auto", low_beam=bool(args.low_beam)),
            ),
            startup_unlock_cycles=8,
            command_timeout_s=0.6,
        )
        self.sender.start()
        self.can_reader = CANFeedbackReader(args.interface, args.channel, args.bitrate)
        self.status_pub = self.create_publisher(String, args.status_topic, 10)
        self.create_subscription(LaserScan, args.scan_topic, self._on_scan, 10)
        self.control_timer = self.create_timer(max(0.02, float(args.control_period)), self._on_control)
        self.create_timer(max(0.1, float(args.status_period)), self._publish_status)
        self._stopping = False
        self.get_logger().info(
            f"started scan_topic={args.scan_topic} speed={args.speed:.2f} row_width={args.row_width:.2f}"
        )

    def _on_scan(self, msg: LaserScan) -> None:
        with self.scan_lock:
            self.last_scan = msg
            self.last_scan_time = time.monotonic()

    def _estimate_row(self, scan: LaserScan) -> RowEstimate:
        estimate, _debug = estimate_row(scan, self.row_cfg, self.last_good_row_width)
        now = time.monotonic()
        window_s = float(self.args.history_window_s)
        self.center_history = [(ts, value) for ts, value in self.center_history if now - ts <= window_s]

        if not estimate.found:
            return estimate

        self.last_good_row_width = float(self.args.row_width)
        valid_mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")
        raw_center_y = float(estimate.raw_center_y)
        raw_center_limit = (
            float(self.args.one_side_raw_center_out_of_range)
            if valid_mode in {"left_only", "right_only"}
            else float(self.args.raw_center_out_of_range)
        )
        if valid_mode in {"left_only", "right_only"} and abs(raw_center_y) > float(self.args.raw_center_out_of_range):
            estimate.warning = "large_one_side_center"
        if abs(raw_center_y) > raw_center_limit:
            estimate.found = False
            estimate.mode = "reject"
            estimate.reject_reason = "raw_center_out_of_range"
            return estimate

        self.center_history.append((now, raw_center_y))
        if valid_mode in {"both_sides", "left_only", "right_only"}:
            self.valid_mode_streak += 1
        else:
            self.valid_mode_streak = 0
        if len(self.center_history) < int(self.args.min_center_history) and self.valid_mode_streak < 3:
            estimate.found = False
            estimate.mode = "reject"
            estimate.reject_reason = "candidate_history_too_short"
            return estimate

        history_center_y = _history_median(self.center_history)
        center_outlier_held = False
        center_jump_rejected = False
        held_last_good_center = False
        warning = str(getattr(estimate, "warning", "") or "")
        if abs(history_center_y) > 0.20:
            history_center_y = float(self.last_good_center_y)
            warning = "center_outlier_held"
            center_outlier_held = True
            held_last_good_center = True
        elif abs(history_center_y - float(self.last_good_center_y)) > 0.08 and self.valid_mode_streak >= 1:
            history_center_y = float(self.last_good_center_y)
            warning = "center_jump_rejected"
            center_jump_rejected = True
            held_last_good_center = True
        filtered_center_y = float(self.args.center_y_alpha) * float(self.last_filtered_center_y) + (
            1.0 - float(self.args.center_y_alpha)
        ) * history_center_y
        max_jump = float(self.args.center_y_max_jump)
        if abs(filtered_center_y - float(self.last_filtered_center_y)) > max_jump:
            filtered_center_y = float(self.last_filtered_center_y) + math.copysign(max_jump, filtered_center_y - float(self.last_filtered_center_y))

        if abs(filtered_center_y) > float(self.args.center_y_reject_abs):
            estimate.found = False
            estimate.mode = "reject"
            estimate.reject_reason = "filtered_center_out_of_range"
            return estimate

        estimate.raw_center_y = history_center_y
        estimate.center_y = filtered_center_y
        estimate.warning = warning
        self.last_filtered_center_y = filtered_center_y
        self._update_side_lock(estimate)
        estimate = self._apply_side_lock(estimate)
        self.last_good_center_y = float(estimate.center_y)
        self.last_debug.update(
            {
                "center_outlier_held": center_outlier_held,
                "center_jump_rejected": center_jump_rejected,
                "held_last_good_center": held_last_good_center,
                "last_good_center_y": float(self.last_good_center_y),
            }
        )
        return estimate

    def _update_side_lock(self, estimate: RowEstimate) -> None:
        left_bins = int(getattr(estimate, "left_bins", 0) or 0)
        right_bins = int(getattr(estimate, "right_bins", 0) or 0)
        if left_bins >= int(self.args.min_bins) and right_bins >= int(self.args.min_bins):
            dominant = "both"
        elif left_bins > right_bins:
            dominant = "left"
        elif right_bins > left_bins:
            dominant = "right"
        else:
            dominant = "unknown"
        for key in self.side_lock_score:
            if key == dominant:
                self.side_lock_score[key] = min(self.side_lock_score[key] + 1, 20)
            else:
                self.side_lock_score[key] = max(self.side_lock_score[key] - 1, 0)
        if dominant != "unknown" and self.side_lock_score[dominant] >= 3 and self.side_lock == "unknown":
            self.side_lock = dominant
        elif dominant != "unknown" and dominant != self.side_lock and self.side_lock_score[dominant] >= 10:
            self.side_lock = dominant

    def _apply_side_lock(self, estimate: RowEstimate) -> RowEstimate:
        fixed_row_width = float(self.args.row_width)
        left_line = getattr(estimate, "left_line", None)
        right_line = getattr(estimate, "right_line", None)
        center_line = getattr(estimate, "center_line", None)
        effective_mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")

        if self.side_lock == "left" and left_line is not None:
            center_line = (left_line[0], left_line[1] - 0.5 * fixed_row_width)
            right_line = (left_line[0], left_line[1] - fixed_row_width)
            effective_mode = "left_only"
        elif self.side_lock == "right" and right_line is not None:
            center_line = (right_line[0], right_line[1] + 0.5 * fixed_row_width)
            left_line = (right_line[0], right_line[1] + fixed_row_width)
            effective_mode = "right_only"
        elif self.side_lock == "both" and left_line is not None and right_line is not None:
            center_line = (
                0.5 * (left_line[0] + right_line[0]),
                0.5 * (left_line[1] + right_line[1]),
            )
            effective_mode = "both_sides"

        if center_line is None:
            return estimate

        current_a = float(center_line[0])
        current_b = float(center_line[1])
        max_heading_rad = math.radians(8.0)
        current_a = max(-math.tan(max_heading_rad), min(math.tan(max_heading_rad), current_a))
        if self.stable_center_line is None:
            stable_a = current_a
            stable_b = current_b
        else:
            stable_a = 0.8 * float(self.stable_center_line[0]) + 0.2 * current_a
            stable_b = 0.8 * float(self.stable_center_line[1]) + 0.2 * current_b
        self.stable_center_line = (stable_a, stable_b)

        estimate.center_line = self.stable_center_line
        estimate.left_line = left_line
        estimate.right_line = right_line
        estimate.effective_mode = effective_mode
        estimate.heading_rad = math.atan(stable_a)
        estimate.row_width = fixed_row_width
        estimate.raw_center_y = stable_b
        estimate.center_y = stable_b
        return estimate

    def _set_debug_snapshot(
        self,
        *,
        estimate: RowEstimate,
        found: bool,
        control_phase: str,
        stop_reason: str,
        final_vx: float,
        final_wz: float,
        center_y_target: float | None = None,
        error_y: float = 0.0,
        heading_error: float = 0.0,
        warning: str = "",
        **extra: Any,
    ) -> None:
        mode = str(estimate.mode or "")
        effective_mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")
        payload: dict[str, Any] = {
            "found": found,
            "control_phase": control_phase,
            "reverse": bool(self.args.reverse),
            "calibrated": True,
            "sensor_yaw_deg": float(self.args.sensor_yaw_deg),
            "lidar_yaw_correction_deg": float(self.args.lidar_yaw_correction_deg),
            "lidar_x_offset_m": float(self.args.lidar_x_offset_m),
            "lidar_y_offset_m": float(self.args.lidar_y_offset_m),
            "raw_center_y": float(getattr(estimate, "raw_center_y", 0.0) or 0.0),
            "filtered_center_y": float(getattr(estimate, "center_y", 0.0) or 0.0),
            "center_y_target": float(center_y_target if center_y_target is not None else float(self.args.center_y_target)),
            "error_y": float(error_y),
            "heading_deg": math.degrees(float(heading_error)),
            "mode": mode,
            "effective_mode": effective_mode,
            "left_bins": int(getattr(estimate, "left_bins", 0) or 0),
            "right_bins": int(getattr(estimate, "right_bins", 0) or 0),
            "candidate_bins": int(getattr(estimate, "candidate_bins", 0) or 0),
            "final_vx": float(final_vx),
            "final_wz_rad": float(final_wz),
            "final_wz_deg": math.degrees(float(final_wz)),
            "stop_reason": stop_reason,
            "warning": warning or str(getattr(estimate, "warning", "") or ""),
            "reject_reason": str(getattr(estimate, "reject_reason", "") or ""),
            "row_width": float(getattr(estimate, "row_width", 0.0) or 0.0),
        }
        payload.update(extra)
        self.last_debug = payload

    def _make_command(self, estimate: RowEstimate) -> BodyCommand:
        mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")
        one_side_mode = mode in {"left_only", "right_only"}
        max_wz_deg = min(abs(float(self.args.max_wz_deg)), 5.0)
        max_wz_rad = math.radians(max_wz_deg)
        max_heading_wz_deg = max(0.0, float(self.args.max_heading_wz_deg))
        max_heading_wz_rad = math.radians(max_heading_wz_deg)
        requested_max_wz_deg = max_wz_deg
        target_speed = float(self.args.speed)
        center_y_target = float(self.args.center_y_target)
        line_fit = getattr(estimate, "center_line", None)
        effective_lookahead_x = float(self.args.reverse_lookahead_x if self.args.reverse else self.args.forward_lookahead_x)
        target_y = float(estimate.center_y)
        if line_fit is not None:
            target_y = float(line_fit[0] * effective_lookahead_x + line_fit[1])
        direct_error_y = float(estimate.center_y - center_y_target)
        reverse_line_error_y = float(target_y - center_y_target)
        error_y = float(direct_error_y)
        heading_error = float(math.atan(line_fit[0])) if line_fit is not None else float(estimate.heading_rad)
        heading_deg = math.degrees(heading_error)
        raw_center_y = float(estimate.raw_center_y)
        reverse = bool(self.args.reverse)
        stop_reason = ""
        control_phase = "normal_reverse_tracking" if reverse else "forward_tracking"
        warning = str(getattr(estimate, "warning", "") or "")
        error_source = "direct_error"
        reverse_line_rejected = True
        reverse_line_reject_reason = ""

        if abs(error_y) <= float(self.args.control_deadband_y):
            error_y = 0.0

        k_lat_eff = float(self.args.k_lat)
        k_heading_eff = float(self.args.k_heading)
        heading_term_raw = 0.0
        heading_term_limited = 0.0
        base_wz = 0.0
        wz_raw = 0.0
        slow_ratio = 1.0
        vx = -abs(target_speed) if reverse else max(float(self.args.min_speed), float(target_speed))

        if estimate.reject_reason:
            stop_reason = f"reject:{estimate.reject_reason}"
            control_phase = "emergency_stop"
            vx = 0.0
            wz_raw = 0.0
        elif reverse:
            reverse_line_stable = (
                math.copysign(1.0, reverse_line_error_y or 1.0) == math.copysign(1.0, direct_error_y or 1.0)
                and abs(reverse_line_error_y - direct_error_y) < 0.04
                and abs(heading_deg) < 5.0
            )
            if reverse_line_stable:
                stable_count = int(self.last_debug.get("reverse_line_stable_count", 0)) + 1
            else:
                stable_count = 0
            if stable_count >= 5:
                error_y = 0.8 * direct_error_y + 0.2 * reverse_line_error_y
                error_source = "direct_plus_stable_reverse_line"
                reverse_line_rejected = False
            else:
                error_y = direct_error_y
                reverse_line_rejected = True
                reverse_line_reject_reason = "unstable_reverse_line"
            vx = -abs(target_speed)
            k_lat_eff = float(self.args.k_reverse_lat)
            k_heading_eff = float(self.args.k_reverse_heading)
            max_wz_deg = min(abs(float(self.args.reverse_max_wz_deg)), 5.0)
            if mode in {"left_only", "right_only"}:
                k_heading_eff = 0.0
                max_wz_deg = min(abs(float(self.args.reverse_one_side_max_wz_deg)), 5.0)
                if abs(raw_center_y) > float(self.args.raw_center_out_of_range):
                    warning = "large_one_side_center"
            max_wz_rad = math.radians(max_wz_deg)
            base_wz = k_lat_eff * error_y + k_heading_eff * heading_error
            wz_raw = float(self.args.reverse_wz_sign) * base_wz
        else:
            effective_lookahead_x = float(self.args.forward_lookahead_x)
            if line_fit is not None:
                target_y = float(line_fit[0] * effective_lookahead_x + line_fit[1])
                reverse_line_error_y = float(target_y - center_y_target)
                error_y = direct_error_y
                heading_error = float(math.atan(line_fit[0]))
                heading_deg = math.degrees(heading_error)
            if one_side_mode:
                target_speed = min(target_speed, 0.04)
                max_wz_deg = min(max_wz_deg, 0.8)
                max_wz_rad = math.radians(max_wz_deg)
                k_lat_eff *= 0.5
                k_heading_eff *= 0.3
                max_heading_wz_deg = min(max_heading_wz_deg, max_wz_deg)
                max_heading_wz_rad = math.radians(max_heading_wz_deg)
            heading_term_raw = k_heading_eff * heading_error
            heading_term_limited = max(-max_heading_wz_rad, min(max_heading_wz_rad, heading_term_raw))
            if (
                abs(error_y) > float(self.args.heading_conflict_error_y)
                and (k_lat_eff * error_y) * heading_term_limited < 0.0
            ):
                heading_term_limited *= float(self.args.heading_conflict_scale)
            base_wz = k_lat_eff * error_y + heading_term_limited
            wz_raw = base_wz
            vx = max(float(self.args.min_speed), float(target_speed))

        base_wz_deg = math.degrees(base_wz)
        if abs(error_y) < 0.012 and abs(heading_deg) < 1.0:
            base_wz = 0.0
            base_wz_deg = 0.0
            wz_raw = 0.0
        wz_raw = max(-max_wz_rad, min(max_wz_rad, wz_raw))
        wz = wz_raw
        if reverse and abs(vx) > 1e-6:
            alpha = float(self.args.reverse_wz_smoothing_alpha)
            wz = alpha * float(self.last_cmd_wz) + (1.0 - alpha) * wz_raw
            if abs(wz_raw) < abs(float(self.last_cmd_wz)):
                wz = math.copysign(min(abs(wz), abs(wz_raw)), wz_raw) if abs(wz_raw) > 1e-9 else 0.0
            max_delta = math.radians(float(self.args.max_wz_delta_deg_per_cycle))
            delta = wz - float(self.last_cmd_wz)
            if abs(delta) > max_delta:
                wz = float(self.last_cmd_wz) + math.copysign(max_delta, delta)
            wz = max(-max_wz_rad, min(max_wz_rad, wz))

        self.last_direct_error_y = direct_error_y
        self.last_reverse_line_error_y = reverse_line_error_y
        self.last_error_y = error_y
        self._set_debug_snapshot(
            estimate=estimate,
            found=True,
            control_phase=control_phase,
            stop_reason=stop_reason,
            final_vx=vx,
            final_wz=wz,
            center_y_target=center_y_target,
            error_y=error_y,
            heading_error=heading_error,
            warning=warning,
            side_lock=self.side_lock,
            center_y_direct_error=direct_error_y,
            reverse_line_error_y=reverse_line_error_y,
            error_y_used_for_control=error_y,
            error_source=error_source,
            reverse_line_rejected=reverse_line_rejected,
            reverse_line_reject_reason=reverse_line_reject_reason,
            target_y=target_y,
            effective_lookahead_x=effective_lookahead_x,
            line_slope=0.0 if line_fit is None else float(line_fit[0]),
            k_lat_eff=k_lat_eff,
            k_heading_eff=k_heading_eff,
            base_wz_deg=base_wz_deg,
            wz_raw_deg=math.degrees(wz_raw),
            wz_smoothed_deg=math.degrees(wz),
            slow_ratio=slow_ratio,
            requested_max_wz_deg=requested_max_wz_deg,
            effective_max_wz_deg=max_wz_deg,
            max_wz_deg=max_wz_deg,
            reverse_wz_sign=float(self.args.reverse_wz_sign),
            raw_center_warning=warning,
            reverse_line_stable_count=int(self.last_debug.get("reverse_line_stable_count", 0) + 1 if reverse_line_rejected is False else 0),
        )

        return BodyCommand(gear=self.args.gear, vx=vx, vy=0.0, wz=wz)

    def _send_stop(self) -> None:
        self.last_cmd_vx = 0.0
        self.last_cmd_wz = 0.0
        self._send_drive(self.args.gear, 0.0, 0.0, force_brake=False)

    def _normalized_gear(self) -> str:
        gear = str(self.args.gear).strip().lower()
        if gear == "8":
            return "crab"
        if gear == "6":
            return "4t4d"
        if gear in {"4t4d", "crab", "neutral"}:
            return gear
        return "4t4d"

    def _send_drive(self, gear: str, vx: float, wz: float, force_brake: bool = False) -> None:
        now = time.monotonic()
        gear = self._normalized_gear() if gear in {"6", "8"} else gear
        steering_angle = self.last_steering_angle
        steering_zeroed = True
        steering_assist_active = False
        if gear == "4t4d" and bool(self.args.enable_4t4d_steering_assist):
            speed_abs = max(abs(vx), float(self.args.steering_assist_min_speed_mps))
            steering_angle = math.degrees(
                math.atan(
                    float(self.args.steering_assist_wheelbase_m) * float(wz) / max(speed_abs, 1e-6)
                )
            ) * float(self.args.steering_assist_gain)
            steering_angle = max(
                -abs(float(self.args.steering_assist_max_angle_deg)),
                min(abs(float(self.args.steering_assist_max_angle_deg)), steering_angle),
            )
            steering_zeroed = abs(steering_angle) < 1e-6
            steering_assist_active = True
            steering_cmd = SteeringCommand(gear=gear, speed=0.0, angle=steering_angle)
        else:
            steering_cmd = None if gear == "4t4d" else SteeringCommand(gear=gear, speed=0.0, angle=steering_angle)

        motion_active = gear not in {"park", "neutral"} and (abs(vx) > 1e-6 or abs(wz) > 1e-6)
        io_cmd = IOCommand(
            light_mode="free" if self.args.low_beam else "auto",
            low_beam=bool(self.args.low_beam),
            brake=force_brake and not motion_active,
        )
        self.sender.update(
            BodyCommand(gear=gear, vx=vx, vy=0.0, wz=wz),
            steering_cmd,
            io_cmd,
        )
        if motion_active:
            self.sender.request_unlock()

        self.can_reader.poll(timeout=0.0, limit=20)
        snapshot = self.can_reader.snapshot()
        motion = snapshot.get("motion", {})
        steering = snapshot.get("steering", {})
        io_state = snapshot.get("io", {})
        runtime = self.sender.feedback_snapshot().get("_runtime", {})
        reported_unlock_ok = bool(io_state.get("unlock_ok", False))
        unlock_now = bool(runtime.get("unlock_now", False))
        body_feedback_gear = _normalize_feedback_gear(motion.get("gear"))
        steering_feedback_gear = _normalize_feedback_gear(steering.get("gear"))
        steering_feedback_angle = float(steering.get("wheel_angle_deg", 0.0) or 0.0)
        self.last_steering_feedback_angle = steering_feedback_angle
        fb_vx = float(motion.get("vx_mps", motion.get("vx", 0.0)) or 0.0)
        fb_wz = float(motion.get("wz_dps", motion.get("wz", 0.0)) or 0.0)
        cmd_wz_deg_s = math.degrees(wz)
        wz_following = not (abs(cmd_wz_deg_s) > 0.5 and abs(fb_wz) < 0.05)
        if wz_following:
            self.wz_not_following_count = 0
        else:
            self.wz_not_following_count += 1
            if self.wz_not_following_count == 5:
                self.get_logger().warning("wz_not_following")

        if self.last_debug:
            self.last_debug.update(
                {
                    "cmd_wz_deg_s": cmd_wz_deg_s,
                    "fb_wz": fb_wz,
                    "wz_following": wz_following,
                    "wz_not_following_count": int(self.wz_not_following_count),
                    "send_body_wz": float(runtime.get("sent_body_wz", wz)),
                    "send_steering_angle": steering_angle if steering_cmd is not None else runtime.get("send_steering_angle", None),
                    "send_steering_zeroed": steering_zeroed if steering_cmd is not None else bool(runtime.get("send_steering_zeroed", False)),
                    "steering_assist_active": steering_assist_active,
                    "fb_steering_angle_deg": steering_feedback_angle,
                }
            )

        if now - self.send_state.last_cmd_log_ts >= 0.5:
            self.get_logger().info(
                "drive "
                f"gear={gear} gear_code={_gear_code_for_log(gear)} vx={vx:+.3f} "
                f"wz_rad={wz:+.3f} wz_deg={math.degrees(wz):+.3f} max_wz_deg={min(abs(float(self.args.max_wz_deg)), 5.0):.3f} "
                f"unlock={unlock_now} fb_unlock={reported_unlock_ok} "
                f"fb_body_gear={body_feedback_gear or '-'} fb_steer_gear={steering_feedback_gear or '-'} "
                f"fb_vx={fb_vx:+.3f} fb_wz={fb_wz:+.3f} steer_angle={steering_feedback_angle:+.3f}"
            )
            self.send_state.last_cmd_log_ts = now

    def _on_control(self) -> None:
        now = time.monotonic()
        with self.scan_lock:
            scan = self.last_scan
            scan_age = now - self.last_scan_time if self.last_scan is not None else float("inf")
        if scan is None or scan_age > float(self.args.scan_timeout):
            self.last_estimate = RowEstimate(found=False, mode="scan_timeout")
            self._set_debug_snapshot(
                estimate=self.last_estimate,
                found=False,
                control_phase="emergency_stop",
                stop_reason="scan_timeout",
                final_vx=0.0,
                final_wz=0.0,
            )
            self._send_stop()
            return

        estimate = self._estimate_row(scan)
        self.last_estimate = estimate
        if estimate.found:
            self.last_found_time = now
            cmd = self._make_command(estimate)
            cmd.gear = self._normalized_gear()
            self.last_good_cmd = cmd
            self.last_cmd_vx = float(cmd.vx)
            self.last_cmd_wz = float(cmd.wz)
            self._send_drive(cmd.gear, float(cmd.vx), float(cmd.wz))
        else:
            self._set_debug_snapshot(
                estimate=estimate,
                found=False,
                control_phase="emergency_stop",
                stop_reason=estimate.reject_reason or estimate.mode or "lost",
                final_vx=0.0,
                final_wz=0.0,
                warning=str(getattr(estimate, "warning", "") or ""),
            )
            self._send_stop()

    def _publish_status(self) -> None:
        estimate = self.last_estimate
        payload = {
            "found": estimate.found,
            "mode": estimate.mode,
            "raw_center_y_m": round(float(estimate.raw_center_y), 4),
            "filtered_center_y_m": round(float(estimate.center_y), 4),
            "center_y_m": round(float(estimate.center_y), 4),
            "heading_deg": round(math.degrees(float(estimate.heading_rad)), 3),
            "row_width_m": round(float(estimate.row_width), 4),
            "left_bins": int(estimate.left_bins),
            "right_bins": int(estimate.right_bins),
            "candidate_bins": int(estimate.candidate_bins),
            "reject_reason": estimate.reject_reason,
            "last_good_row_width_m": round(float(self.last_good_row_width), 4),
            "cmd_vx_mps": round(float(self.last_cmd_vx), 4),
            "cmd_wz_rad_s": round(float(self.last_cmd_wz), 4),
            "cmd_wz_deg_s": round(math.degrees(float(self.last_cmd_wz)), 4),
            "max_wz_deg": round(min(abs(float(self.args.max_wz_deg)), 5.0), 4),
        }
        text = json.dumps(payload, ensure_ascii=True)
        self.status_pub.publish(String(data=text))
        print(text, flush=True)
        if self.last_debug:
            print(
                "[debug] "
                + json.dumps(
                    {
                        "found": bool(self.last_debug.get("found", False)),
                        "calibrated": bool(self.last_debug.get("calibrated", False)),
                        "sensor_yaw_deg": round(float(self.last_debug.get("sensor_yaw_deg", 0.0)), 4),
                        "lidar_yaw_correction_deg": round(float(self.last_debug.get("lidar_yaw_correction_deg", 0.0)), 4),
                        "lidar_x_offset_m": round(float(self.last_debug.get("lidar_x_offset_m", 0.0)), 4),
                        "lidar_y_offset_m": round(float(self.last_debug.get("lidar_y_offset_m", 0.0)), 4),
                        "reverse": bool(self.last_debug.get("reverse", False)),
                        "effective_mode": self.last_debug.get("effective_mode", ""),
                        "side_lock": self.last_debug.get("side_lock", "unknown"),
                        "raw_center_y": round(float(self.last_debug.get("raw_center_y", 0.0)), 4),
                        "filtered_center_y": round(float(self.last_debug.get("filtered_center_y", 0.0)), 4),
                        "center_y_target": round(float(self.last_debug.get("center_y_target", 0.0)), 4),
                        "center_y_direct_error": round(float(self.last_debug.get("center_y_direct_error", 0.0)), 4),
                        "reverse_line_error_y": round(float(self.last_debug.get("reverse_line_error_y", 0.0)), 4),
                        "error_y_used_for_control": round(float(self.last_debug.get("error_y_used_for_control", 0.0)), 4),
                        "error_source": self.last_debug.get("error_source", ""),
                        "reverse_line_rejected": bool(self.last_debug.get("reverse_line_rejected", False)),
                        "reverse_line_reject_reason": self.last_debug.get("reverse_line_reject_reason", ""),
                        "center_jump_rejected": bool(self.last_debug.get("center_jump_rejected", False)),
                        "center_outlier_held": bool(self.last_debug.get("center_outlier_held", False)),
                        "held_last_good_center": bool(self.last_debug.get("held_last_good_center", False)),
                        "last_good_center_y": round(float(self.last_debug.get("last_good_center_y", 0.0)), 4),
                        "error_y": round(float(self.last_debug.get("error_y", 0.0)), 4),
                        "heading_deg": round(float(self.last_debug.get("heading_deg", 0.0)), 4),
                        "k_lat_eff": round(float(self.last_debug.get("k_lat_eff", 0.0)), 4),
                        "k_heading_eff": round(float(self.last_debug.get("k_heading_eff", 0.0)), 4),
                        "base_wz_deg": round(float(self.last_debug.get("base_wz_deg", 0.0)), 4),
                        "wz_raw_deg": round(float(self.last_debug.get("wz_raw_deg", 0.0)), 4),
                        "wz_smoothed_deg": round(float(self.last_debug.get("wz_smoothed_deg", 0.0)), 4),
                        "final_vx": round(float(self.last_debug.get("final_vx", 0.0)), 4),
                        "final_wz_deg": round(float(self.last_debug.get("final_wz_deg", 0.0)), 4),
                        "cmd_vx": round(float(self.last_cmd_vx), 4),
                        "cmd_wz_deg_s": round(float(self.last_debug.get("cmd_wz_deg_s", 0.0)), 4),
                        "fb_wz": round(float(self.last_debug.get("fb_wz", 0.0)), 4),
                        "wz_following": bool(self.last_debug.get("wz_following", False)),
                        "wz_not_following_count": int(self.last_debug.get("wz_not_following_count", 0)),
                        "send_body_wz": round(float(self.last_debug.get("send_body_wz", 0.0)), 4),
                        "send_steering_angle": self.last_debug.get("send_steering_angle", None),
                        "send_steering_zeroed": bool(self.last_debug.get("send_steering_zeroed", False)),
                        "steering_assist_active": bool(self.last_debug.get("steering_assist_active", False)),
                        "fb_steering_angle_deg": round(float(self.last_debug.get("fb_steering_angle_deg", 0.0)), 4),
                        "requested_max_wz_deg": round(float(self.last_debug.get("requested_max_wz_deg", 0.0)), 4),
                        "effective_max_wz_deg": round(float(self.last_debug.get("effective_max_wz_deg", 0.0)), 4),
                        "max_wz_deg": round(float(self.last_debug.get("max_wz_deg", 0.0)), 4),
                        "reverse_wz_sign": round(float(self.last_debug.get("reverse_wz_sign", 0.0)), 4),
                        "raw_center_warning": self.last_debug.get("raw_center_warning", ""),
                        "reject_reason": self.last_debug.get("reject_reason", ""),
                        "stop_reason": self.last_debug.get("stop_reason", ""),
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )

    def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        try:
            for _ in range(3):
                self._send_stop()
                time.sleep(0.05)
        finally:
            self.can_reader.close()
            self.sender.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use lidar to find plant-row centerline and follow it")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--status-topic", default="/plant_row/status")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=500000)
    parser.add_argument("--gear", default="4t4d", choices=["neutral", "4t4d", "crab", "6", "8"])
    parser.add_argument("--speed", type=float, default=0.12)
    parser.add_argument("--min-speed", type=float, default=0.04)
    parser.add_argument("--max-wz-deg", type=float, default=1.8)
    parser.add_argument("--max-heading-wz-deg", type=float, default=0.5)
    parser.add_argument("--k-lat", type=float, default=1.5)
    parser.add_argument("--k-heading", type=float, default=0.25)
    parser.add_argument("--center-y-target", type=float, default=0.02)
    parser.add_argument("--heading-conflict-error-y", type=float, default=0.012)
    parser.add_argument("--heading-conflict-scale", type=float, default=0.0)
    parser.add_argument("--row-width", type=float, default=0.60)
    parser.add_argument("--vehicle-width", type=float, default=0.40)
    parser.add_argument("--min-row-width", type=float, default=0.48)
    parser.add_argument("--max-row-width", type=float, default=0.78)
    parser.add_argument("--lookahead-x", type=float, default=0.75)
    parser.add_argument("--forward-lookahead-x", type=float, default=0.6)
    parser.add_argument("--reverse-lookahead-x", type=float, default=-0.6)
    parser.add_argument("--forward-min", type=float, default=0.15)
    parser.add_argument("--forward-max", type=float, default=1.60)
    parser.add_argument("--lateral-limit", type=float, default=0.75)
    parser.add_argument("--range-min", type=float, default=0.05)
    parser.add_argument("--range-max", type=float, default=6.0)
    parser.add_argument("--bin-size", type=float, default=0.20)
    parser.add_argument("--min-points", type=int, default=16)
    parser.add_argument("--min-bins", type=int, default=2)
    parser.add_argument("--min-line-bins", type=int, default=4)
    parser.add_argument("--min-side-points-per-bin", type=int, default=2)
    parser.add_argument("--center-deadband", type=float, default=0.03)
    parser.add_argument("--left-percentile", type=float, default=20.0)
    parser.add_argument("--right-percentile", type=float, default=80.0)
    parser.add_argument("--sensor-yaw-deg", type=float, default=180.0)
    parser.add_argument("--lidar-yaw-correction-deg", type=float, default=0.0)
    parser.add_argument("--lidar-x-offset-m", type=float, default=0.0)
    parser.add_argument("--lidar-y-offset-m", type=float, default=0.0)
    parser.add_argument("--control-deadband-y", type=float, default=0.004)
    parser.add_argument("--slow-error-y", type=float, default=0.04)
    parser.add_argument("--stop-error-y", type=float, default=0.065)
    parser.add_argument("--slow-heading-rad", type=float, default=0.18)
    parser.add_argument("--safety-margin", type=float, default=0.03)
    parser.add_argument("--center-jump-reject", type=float, default=0.25)
    parser.add_argument("--one-side-center-jump-reject", type=float, default=0.30)
    parser.add_argument("--center-y-reject-abs", type=float, default=0.16)
    parser.add_argument("--raw-center-out-of-range", type=float, default=0.20)
    parser.add_argument("--one-side-raw-center-out-of-range", type=float, default=0.28)
    parser.add_argument("--one-side-stop-error-y", type=float, default=0.18)
    parser.add_argument("--one-side-safety-stop-band", type=float, default=0.18)
    parser.add_argument("--control-period", type=float, default=0.05)
    parser.add_argument("--status-period", type=float, default=0.20)
    parser.add_argument("--scan-timeout", type=float, default=1.0)
    parser.add_argument("--history-window-s", type=float, default=0.40)
    parser.add_argument("--min-center-history", type=int, default=2)
    parser.add_argument("--center-y-alpha", type=float, default=0.75)
    parser.add_argument("--center-y-max-jump", type=float, default=0.08)
    parser.add_argument("--lost-hold-s", type=float, default=0.15)
    parser.add_argument("--lost-hold-speed-scale", type=float, default=0.35)
    parser.add_argument("--lost-hold-wz-scale", type=float, default=0.0)
    parser.add_argument("--reverse-min-speed", type=float, default=0.04)
    parser.add_argument("--reverse-one-side-speed", type=float, default=0.10)
    parser.add_argument("--reverse-both-sides-speed", type=float, default=0.12)
    parser.add_argument("--reverse-max-wz-deg", type=float, default=1.2)
    parser.add_argument("--reverse-one-side-max-wz-deg", type=float, default=0.9)
    parser.add_argument("--reverse-both-sides-k-lat", type=float, default=1.2)
    parser.add_argument("--reverse-both-sides-k-heading", type=float, default=0.15)
    parser.add_argument("--reverse-one-side-k-lat", type=float, default=1.0)
    parser.add_argument("--k-reverse-lat", type=float, default=1.0)
    parser.add_argument("--k-reverse-heading", type=float, default=0.2)
    parser.add_argument("--reverse-wz-sign", type=float, default=1.0)
    parser.add_argument("--reverse-error-stop", type=float, default=0.28)
    parser.add_argument("--reverse-wz-smoothing-alpha", type=float, default=0.3)
    parser.add_argument("--max-wz-delta-deg-per-cycle", type=float, default=0.4)
    parser.add_argument("--enable-4t4d-steering-assist", action="store_true")
    parser.add_argument("--steering-assist-wheelbase-m", type=float, default=0.85)
    parser.add_argument("--steering-assist-gain", type=float, default=1.0)
    parser.add_argument("--steering-assist-max-angle-deg", type=float, default=12.0)
    parser.add_argument("--steering-assist-min-speed-mps", type=float, default=0.05)
    parser.add_argument("--low-beam", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = PlantRowFollower(args)

    def _shutdown(*_args: object) -> None:
        node.get_logger().info("shutdown requested")
        node.stop()
        if rclpy.ok():
            rclpy.shutdown()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
