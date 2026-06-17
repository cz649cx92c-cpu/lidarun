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
    steering: SteeringCommand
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

    def update(self, body: BodyCommand, steering: SteeringCommand, io: IOCommand) -> None:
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
                    controller.send_steering(SteeringCommand(gear=gear, speed=0.0, angle=0.0))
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
                if body_cmd.gear != "crab":
                    controller.send_body(body_cmd)
                if state.steering.gear != "4t4d":
                    controller.send_steering(state.steering)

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
        self.last_error_y = 0.0
        self.valid_mode_streak = 0
        self.reverse_non_both_sides_count = 0
        self.reverse_error_growing_count = 0
        self.last_cmd_vx = 0.0
        self.last_cmd_wz = 0.0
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
            vehicle_half_width=0.5 * float(args.vehicle_width),
            safety_margin=float(args.safety_margin),
            center_jump_reject=float(args.center_jump_reject),
        )
        initial_gear = self._normalized_gear()
        self.sender = CommandSender(
            args.interface,
            args.channel,
            args.bitrate,
            period_s=max(0.02, float(args.control_period)),
            initial_state=ControlState(
                body=BodyCommand(gear=initial_gear, vx=0.0, vy=0.0, wz=0.0),
                steering=SteeringCommand(gear=initial_gear, speed=0.0, angle=0.0),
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

        self.last_good_row_width = float(estimate.row_width or self.last_good_row_width)
        raw_center_y = float(estimate.raw_center_y)
        if abs(raw_center_y) > float(self.args.center_y_reject_abs):
            estimate.found = False
            estimate.mode = "reject"
            estimate.reject_reason = "raw_center_out_of_range"
            return estimate

        self.center_history.append((now, raw_center_y))
        valid_mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")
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
        self.last_filtered_center_y = filtered_center_y
        return estimate

    def _make_command(self, estimate: RowEstimate) -> BodyCommand:
        mode = str(getattr(estimate, "effective_mode", estimate.mode) or "")
        raw_mode = str(estimate.mode or "")
        one_side_mode = mode in {"left_only", "right_only"}
        k_lat = float(self.args.k_lat)
        k_heading = float(self.args.k_heading)
        max_wz_deg = min(abs(float(self.args.max_wz_deg)), 5.0)
        max_wz_rad = math.radians(max_wz_deg)
        max_heading_wz_deg = max(0.0, float(self.args.max_heading_wz_deg))
        max_heading_wz_rad = math.radians(max_heading_wz_deg)
        target_speed = float(self.args.speed)
        center_y_target = float(self.args.center_y_target)
        error_y = float(estimate.center_y - center_y_target)
        heading_error = float(estimate.heading_rad)
        reverse = bool(self.args.reverse)
        stop_reason = ""

        if one_side_mode:
            target_speed = min(target_speed, 0.04)
            max_wz_deg = min(max_wz_deg, 0.8)
            max_wz_rad = math.radians(max_wz_deg)
            k_lat *= 0.5
            k_heading *= 0.3
            max_heading_wz_deg = min(max_heading_wz_deg, max_wz_deg)
            max_heading_wz_rad = math.radians(max_heading_wz_deg)

        if abs(error_y) <= float(self.args.control_deadband_y):
            error_y = 0.0

        lateral_term = k_lat * error_y
        heading_term_raw = k_heading * heading_error
        heading_term = max(-max_heading_wz_rad, min(max_heading_wz_rad, heading_term_raw))
        heading_term_limited = heading_term
        heading_conflict = False
        if (
            abs(error_y) > float(self.args.heading_conflict_error_y)
            and lateral_term * heading_term < 0.0
        ):
            heading_conflict = True
            heading_term *= float(self.args.heading_conflict_scale)

        base_wz = lateral_term + heading_term
        base_wz_deg = math.degrees(base_wz)
        wz = -base_wz if reverse else base_wz
        wz = max(-max_wz_rad, min(max_wz_rad, wz))

        slow_ratio = 1.0
        slow_ratio *= max(0.25, 1.0 - min(1.0, abs(error_y) / max(0.01, self.args.slow_error_y)))
        speed_mag = target_speed * slow_ratio
        speed_mag = max(float(self.args.min_speed), min(target_speed, speed_mag))
        vx = -speed_mag if reverse else speed_mag

        if estimate.reject_reason:
            self.reverse_non_both_sides_count = 0
            self.reverse_error_growing_count = 0
            stop_reason = f"reject:{estimate.reject_reason}"
            vx = 0.0
            wz = 0.0

        safe_half_width = max(
            0.0,
            0.5 * max(float(estimate.row_width), float(self.args.row_width)) - 0.5 * float(self.args.vehicle_width),
        )
        safety_stop_band = max(0.0, safe_half_width - float(self.args.safety_margin))
        stop_error_y = float(self.args.stop_error_y if not one_side_mode else self.args.one_side_stop_error_y)
        if abs(error_y) > stop_error_y:
            self.reverse_error_growing_count = 0
            stop_reason = "large_error_slow"
            vx = -float(self.args.min_speed) if reverse else float(self.args.min_speed)
        elif (not one_side_mode) and safety_stop_band > 0.0 and abs(error_y) > safety_stop_band:
            self.reverse_error_growing_count = 0
            stop_reason = "safety_band"
            vx = 0.0
            wz = 0.0

        if self.args.reverse and not estimate.reject_reason and not stop_reason:
            reverse_mode_ok = False
            if mode == "both_sides":
                reverse_mode_ok = (
                    int(estimate.left_bins) >= 2
                    and int(estimate.right_bins) >= 2
                    and int(estimate.candidate_bins) >= 4
                )
            elif mode == "left_only":
                reverse_mode_ok = int(estimate.left_bins) >= 3 and int(estimate.candidate_bins) >= 3
            elif mode == "right_only":
                reverse_mode_ok = int(estimate.right_bins) >= 3 and int(estimate.candidate_bins) >= 3

            if not reverse_mode_ok:
                self.reverse_non_both_sides_count += 1
                self.reverse_error_growing_count = 0
                if self.reverse_non_both_sides_count >= 5:
                    stop_reason = "reverse_single_side_unstable_stop"
                    vx = 0.0
                    wz = 0.0
                else:
                    stop_reason = "reverse_single_side_unstable_slow"
                    speed = min(float(self.args.min_speed), 0.04)
                    vx = -speed if reverse else speed
                    wz = 0.0
            else:
                self.reverse_non_both_sides_count = 0
                previous_abs_error = abs(float(self.last_error_y))
                current_abs_error = abs(error_y)
                if current_abs_error > 0.03 and current_abs_error > previous_abs_error + 1e-6:
                    self.reverse_error_growing_count += 1
                else:
                    self.reverse_error_growing_count = 0
                if self.reverse_error_growing_count >= 5:
                    stop_reason = "reverse_error_growing"
                    vx = 0.0
                    wz = 0.0
        elif not self.args.reverse:
            self.reverse_non_both_sides_count = 0
            self.reverse_error_growing_count = 0

        self.last_error_y = error_y
        self.last_debug = {
            "raw_center_y": float(estimate.raw_center_y),
            "filtered_center_y": float(estimate.center_y),
            "center_y_target": center_y_target,
            "error_y": error_y,
            "heading_deg": math.degrees(heading_error),
            "mode": raw_mode,
            "effective_mode": mode,
            "reject_reason": estimate.reject_reason,
            "row_width": float(estimate.row_width),
            "left_bins": int(estimate.left_bins),
            "right_bins": int(estimate.right_bins),
            "candidate_bins": int(estimate.candidate_bins),
            "k_lat": k_lat,
            "k_heading": k_heading,
            "reverse": reverse,
            "lateral_term_deg": math.degrees(lateral_term),
            "heading_term_deg": math.degrees(heading_term_raw),
            "heading_term_limited_deg": math.degrees(heading_term_limited),
            "heading_conflict": heading_conflict,
            "base_wz_deg": base_wz_deg,
            "slow_ratio": slow_ratio,
            "final_vx": vx,
            "final_wz_rad": wz,
            "final_wz_deg": math.degrees(wz),
            "max_wz_deg": max_wz_deg,
            "max_heading_wz_deg": max_heading_wz_deg,
            "reverse_non_both_sides_count": int(self.reverse_non_both_sides_count),
            "reverse_error_growing_count": int(self.reverse_error_growing_count),
            "stop_reason": stop_reason,
        }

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

        motion_active = gear not in {"park", "neutral"} and (abs(vx) > 1e-6 or abs(wz) > 1e-6)
        io_cmd = IOCommand(
            light_mode="free" if self.args.low_beam else "auto",
            low_beam=bool(self.args.low_beam),
            brake=force_brake and not motion_active,
        )
        self.sender.update(
            BodyCommand(gear=gear, vx=vx, vy=0.0, wz=wz),
            SteeringCommand(gear=gear, speed=0.0, angle=0.0),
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
        fb_vx = float(motion.get("vx_mps", motion.get("vx", 0.0)) or 0.0)
        fb_wz = float(motion.get("wz_dps", motion.get("wz", 0.0)) or 0.0)

        if now - self.send_state.last_cmd_log_ts >= 0.5:
            self.get_logger().info(
                "drive "
                f"gear={gear} gear_code={_gear_code_for_log(gear)} vx={vx:+.3f} "
                f"wz_rad={wz:+.3f} wz_deg={math.degrees(wz):+.3f} max_wz_deg={min(abs(float(self.args.max_wz_deg)), 5.0):.3f} "
                f"unlock={unlock_now} fb_unlock={reported_unlock_ok} "
                f"fb_body_gear={body_feedback_gear or '-'} fb_steer_gear={steering_feedback_gear or '-'} "
                f"fb_vx={fb_vx:+.3f} fb_wz={fb_wz:+.3f}"
            )
            self.send_state.last_cmd_log_ts = now

    def _on_control(self) -> None:
        now = time.monotonic()
        with self.scan_lock:
            scan = self.last_scan
            scan_age = now - self.last_scan_time if self.last_scan is not None else float("inf")
        if scan is None or scan_age > float(self.args.scan_timeout):
            self.last_estimate = RowEstimate(found=False, mode="scan_timeout")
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
        elif now - self.last_found_time <= float(self.args.lost_hold_s):
            hold_cmd = BodyCommand(
                gear=self.last_good_cmd.gear,
                vx=float(self.last_good_cmd.vx) * float(self.args.lost_hold_speed_scale),
                vy=0.0,
                wz=float(self.last_good_cmd.wz) * float(self.args.lost_hold_wz_scale),
            )
            self.last_cmd_vx = float(hold_cmd.vx)
            self.last_cmd_wz = float(hold_cmd.wz)
            self._send_drive(hold_cmd.gear, hold_cmd.vx, hold_cmd.wz)
        else:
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
                        "raw_center_y": round(float(self.last_debug.get("raw_center_y", 0.0)), 4),
                        "filtered_center_y": round(float(self.last_debug.get("filtered_center_y", 0.0)), 4),
                        "center_y_target": round(float(self.last_debug.get("center_y_target", 0.0)), 4),
                        "error_y": round(float(self.last_debug.get("error_y", 0.0)), 4),
                        "heading_deg": round(float(self.last_debug.get("heading_deg", 0.0)), 4),
                        "drive_dir": round(float(self.last_debug.get("drive_dir", 1.0)), 4),
                        "mode": self.last_debug.get("mode", ""),
                        "effective_mode": self.last_debug.get("effective_mode", ""),
                        "reject_reason": self.last_debug.get("reject_reason", ""),
                        "row_width": round(float(self.last_debug.get("row_width", 0.0)), 4),
                        "left_bins": int(self.last_debug.get("left_bins", 0)),
                        "right_bins": int(self.last_debug.get("right_bins", 0)),
                        "candidate_bins": int(self.last_debug.get("candidate_bins", 0)),
                        "k_lat": round(float(self.last_debug.get("k_lat", 0.0)), 4),
                        "k_heading": round(float(self.last_debug.get("k_heading", 0.0)), 4),
                        "reverse": bool(self.last_debug.get("reverse", False)),
                        "base_wz_deg": round(float(self.last_debug.get("base_wz_deg", 0.0)), 4),
                        "final_vx": round(float(self.last_debug.get("final_vx", 0.0)), 4),
                        "final_wz_rad": round(float(self.last_debug.get("final_wz_rad", 0.0)), 4),
                        "final_wz_deg": round(float(self.last_debug.get("final_wz_deg", 0.0)), 4),
                        "max_wz_deg": round(float(self.last_debug.get("max_wz_deg", 0.0)), 4),
                        "slow_ratio": round(float(self.last_debug.get("slow_ratio", 0.0)), 4),
                        "reverse_non_both_sides_count": int(self.last_debug.get("reverse_non_both_sides_count", 0)),
                        "reverse_error_growing_count": int(self.last_debug.get("reverse_error_growing_count", 0)),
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
    parser.add_argument("--control-deadband-y", type=float, default=0.004)
    parser.add_argument("--slow-error-y", type=float, default=0.04)
    parser.add_argument("--stop-error-y", type=float, default=0.065)
    parser.add_argument("--slow-heading-rad", type=float, default=0.18)
    parser.add_argument("--safety-margin", type=float, default=0.03)
    parser.add_argument("--center-jump-reject", type=float, default=0.16)
    parser.add_argument("--center-y-reject-abs", type=float, default=0.16)
    parser.add_argument("--one-side-stop-error-y", type=float, default=0.18)
    parser.add_argument("--one-side-safety-stop-band", type=float, default=0.18)
    parser.add_argument("--control-period", type=float, default=0.05)
    parser.add_argument("--status-period", type=float, default=0.20)
    parser.add_argument("--scan-timeout", type=float, default=0.30)
    parser.add_argument("--history-window-s", type=float, default=0.40)
    parser.add_argument("--min-center-history", type=int, default=2)
    parser.add_argument("--center-y-alpha", type=float, default=0.75)
    parser.add_argument("--center-y-max-jump", type=float, default=0.08)
    parser.add_argument("--lost-hold-s", type=float, default=0.15)
    parser.add_argument("--lost-hold-speed-scale", type=float, default=0.35)
    parser.add_argument("--lost-hold-wz-scale", type=float, default=0.0)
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
