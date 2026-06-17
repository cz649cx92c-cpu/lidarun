#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent
CONTROL_ROOT = ROOT.parent / "control"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
WORKSPACE_SETUP = ROOT.parent / "install" / "setup.bash"


def _merge_ros_env() -> None:
    if not ROS_SETUP.exists():
        return
    parts = [f"source {ROS_SETUP}"]
    if WORKSPACE_SETUP.exists():
        parts.append(f"source {WORKSPACE_SETUP}")
    parts.append("env")
    try:
        result = subprocess.run(
            ["bash", "-lc", " && ".join(parts)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception:
        return
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in {"LD_LIBRARY_PATH", "PYTHONPATH", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "PATH"}:
            os.environ[key] = value


_merge_ros_env()
if str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))

from fw_mini_controller import BodyCommand, FWMiniController  # noqa: E402
from row_geometry import RowDebugData, RowEstimate, RowFollowerConfig, estimate_row  # noqa: E402

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402


FOLLOWER_PATH = ROOT / "plant_lidar_centerline_follower.py"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
WORKSPACE_SETUP = ROOT.parent / "install" / "setup.bash"
DISPLAY_RANGE_FRONT_M = 3.0
DISPLAY_RANGE_BACK_M = 0.2
DISPLAY_RANGE_SIDE_M = 3.0


def ensure_can_interface_up(channel: str, bitrate: int) -> tuple[bool, list[str]]:
    logs: list[str] = []
    operstate_path = Path(f"/sys/class/net/{channel}/operstate")
    try:
        state = operstate_path.read_text(encoding="utf-8").strip().lower()
    except Exception:
        logs.append(f"{channel} was not found on this system.")
        return False, logs
    if state in {"up", "unknown"}:
        logs.append(f"{channel} is already up.")
        return True, logs
    logs.append(f"{channel} is {state}. Bringing it up at {bitrate} bitrate...")
    cmds = [
        ["sudo", "ip", "link", "set", channel, "down"],
        ["sudo", "ip", "link", "set", channel, "up", "type", "can", "bitrate", str(int(bitrate))],
    ]
    for cmd in cmds:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if result.returncode != 0:
            logs.append(f"Failed to run: {' '.join(cmd)}")
            output = (result.stdout or "").strip()
            if output:
                logs.append(output)
            return False, logs
    logs.append(f"{channel} is now up.")
    return True, logs


class VehicleSender:
    def __init__(self, interface: str, channel: str, bitrate: int, gear: str, period_s: float) -> None:
        self.controller = FWMiniController(interface, channel, bitrate)
        self.gear = gear
        self.period_s = period_s
        self._lock = threading.Lock()
        self._target = BodyCommand(gear=gear, vx=0.0, vy=0.0, wz=0.0)
        self._running = False
        self._enabled = True
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            if not self._enabled:
                time.sleep(self.period_s)
                continue
            with self._lock:
                cmd = BodyCommand(
                    gear=self._target.gear,
                    vx=self._target.vx,
                    vy=self._target.vy,
                    wz=self._target.wz,
                )
            self.controller.send_body(cmd)
            time.sleep(self.period_s)

    def set_motion(self, vx: float, wz: float) -> None:
        with self._lock:
            self._target = BodyCommand(gear=self.gear, vx=float(vx), vy=0.0, wz=float(wz))

    def stop_motion(self) -> None:
        self.set_motion(0.0, 0.0)

    def suspend_output(self) -> None:
        self.stop_motion()
        self._enabled = False

    def resume_output(self) -> None:
        self._enabled = True

    def feedback(self) -> dict:
        data = {}
        for item in self.controller.poll():
            data[item.get("name", "")] = item.get("data", {})
        return data

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        for _ in range(3):
            self.controller.send_body(BodyCommand(gear=self.gear, vx=0.0, vy=0.0, wz=0.0))
            time.sleep(0.05)
        self.controller.close()


class ScanProbe(Node):
    def __init__(self, topic: str) -> None:
        super().__init__("plant_lidar_gui_probe")
        self._lock = threading.Lock()
        self.last_scan: LaserScan | None = None
        self.last_time = 0.0
        self.create_subscription(LaserScan, topic, self._on_scan, 10)

    def _on_scan(self, msg: LaserScan) -> None:
        with self._lock:
            self.last_scan = msg
            self.last_time = time.monotonic()

    def snapshot(self) -> tuple[LaserScan | None, float]:
        with self._lock:
            return self.last_scan, self.last_time


class PlantLidarGUI:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = tk.Tk()
        self.root.title("Plant Lidar Centerline GUI")
        self.root.geometry("1100x760")
        self.root.minsize(980, 700)

        self.sender: VehicleSender | None = None
        self.auto_process: subprocess.Popen | None = None
        self.auto_log_lock = threading.Lock()
        self.auto_log_lines: list[str] = []
        self.status_after_id: str | None = None
        self.lidar_process: subprocess.Popen | None = None
        self.lidar_log_lock = threading.Lock()
        self.lidar_log_lines: list[str] = []
        self.latest_row_payload: dict | None = None
        self.latest_debug = RowDebugData(
            raw_points=[],
            web_points=[],
            points=[],
            left_points=[],
            right_points=[],
            center_points=[],
            virtual_left_points=[],
            virtual_right_points=[],
            virtual_center_points=[],
        )
        self.latest_estimate = RowEstimate(found=False)
        self.last_good_row_width = float(args.row_width)
        self.scan_probe: ScanProbe | None = None
        self.scan_executor: SingleThreadedExecutor | None = None
        self.scan_thread: threading.Thread | None = None
        self.scan_topic_active = ""

        self.interface_var = tk.StringVar(value=args.interface)
        self.channel_var = tk.StringVar(value=args.channel)
        self.bitrate_var = tk.StringVar(value=str(args.bitrate))
        self.gear_var = tk.StringVar(value=args.gear)
        self.manual_vx_var = tk.StringVar(value=f"{args.manual_speed:.2f}")
        self.manual_wz_var = tk.StringVar(value=f"{args.manual_wz:.2f}")

        self.scan_topic_var = tk.StringVar(value=args.scan_topic)
        self.status_topic_var = tk.StringVar(value=args.status_topic)
        self.row_width_var = tk.StringVar(value=f"{args.row_width:.2f}")
        self.auto_speed_var = tk.StringVar(value=f"{args.auto_speed:.2f}")
        self.k_lat_var = tk.StringVar(value=f"{args.k_lat:.2f}")
        self.k_heading_var = tk.StringVar(value=f"{args.k_heading:.2f}")
        self.center_y_target_var = tk.StringVar(value=f"{args.center_y_target:.2f}")
        self.forward_max_var = tk.StringVar(value=f"{args.forward_max:.2f}")
        self.max_wz_deg_var = tk.StringVar(value=f"{args.max_wz_deg:.2f}")
        self.max_heading_wz_deg_var = tk.StringVar(value=f"{args.max_heading_wz_deg:.2f}")
        self.heading_conflict_error_y_var = tk.StringVar(value=f"{args.heading_conflict_error_y:.3f}")
        self.heading_conflict_scale_var = tk.StringVar(value=f"{args.heading_conflict_scale:.2f}")
        self.sensor_yaw_deg_var = tk.StringVar(value=f"{args.sensor_yaw_deg:.1f}")
        self.auto_reverse_var = tk.BooleanVar(value=bool(args.auto_reverse))

        self.can_state_var = tk.StringVar(value="Disconnected")
        self.control_state_var = tk.StringVar(value="Manual idle")
        self.lidar_state_var = tk.StringVar(value="Lidar stopped")
        self.auto_state_var = tk.StringVar(value="Auto stopped")
        self.row_state_var = tk.StringVar(value="No row status yet")
        self.feedback_var = tk.StringVar(value="No chassis feedback yet")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._auto_initialize)
        self._schedule_refresh()

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(2, weight=1)

        title = ttk.Frame(container)
        title.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        ttk.Label(title, text="Plant Lidar Centerline Control", font=("TkDefaultFont", 16, "bold")).pack(anchor="w")
        ttk.Label(
            title,
            text="Manual driving, chassis feedback, and one-click lidar row-centerline following.",
        ).pack(anchor="w", pady=(4, 0))

        left = ttk.Frame(container)
        right = ttk.Frame(container)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        right.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        left.columnconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self._build_can_panel(left)
        self._build_lidar_panel(left)
        self._build_manual_panel(left)
        self._build_auto_panel(right)
        self._build_plot_panel(right)
        self._build_status_panel(container)

    def _build_can_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="CAN / Chassis")
        frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for col in range(4):
            frame.columnconfigure(col, weight=1)

        ttk.Label(frame, text="Interface").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame, textvariable=self.interface_var).grid(row=0, column=1, sticky="ew", padx=8, pady=6)
        ttk.Label(frame, text="Channel").grid(row=0, column=2, sticky="w", padx=8, pady=6)
        ttk.Entry(frame, textvariable=self.channel_var).grid(row=0, column=3, sticky="ew", padx=8, pady=6)

        ttk.Label(frame, text="Bitrate").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame, textvariable=self.bitrate_var).grid(row=1, column=1, sticky="ew", padx=8, pady=6)
        ttk.Label(frame, text="Gear").grid(row=1, column=2, sticky="w", padx=8, pady=6)
        ttk.Combobox(frame, textvariable=self.gear_var, values=["4t4d", "6", "crab", "8", "neutral"], state="readonly").grid(
            row=1, column=3, sticky="ew", padx=8, pady=6
        )

        ttk.Button(frame, text="Connect", command=self.connect_can).grid(row=2, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Button(frame, text="Disconnect", command=self.disconnect_can).grid(row=2, column=2, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Label(frame, textvariable=self.can_state_var).grid(row=3, column=0, columnspan=4, sticky="w", padx=8, pady=(0, 8))

    def _build_manual_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Manual Drive")
        frame.grid(row=2, column=0, sticky="ew")
        for col in range(3):
            frame.columnconfigure(col, weight=1)

        ttk.Label(frame, text="Manual speed m/s").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame, textvariable=self.manual_vx_var).grid(row=0, column=1, sticky="ew", padx=8, pady=6)
        ttk.Label(frame, text="Manual wz rad/s").grid(row=0, column=2, sticky="w", padx=8, pady=6)
        ttk.Entry(frame, textvariable=self.manual_wz_var).grid(row=1, column=2, sticky="ew", padx=8, pady=6)
        ttk.Label(frame, textvariable=self.control_state_var).grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=6)

        pad = ttk.Frame(frame)
        pad.grid(row=2, column=0, columnspan=3, sticky="nsew", padx=8, pady=8)
        for col in range(3):
            pad.columnconfigure(col, weight=1)

        btn_forward = ttk.Button(pad, text="Forward")
        btn_left = ttk.Button(pad, text="Left")
        btn_stop = ttk.Button(pad, text="STOP")
        btn_right = ttk.Button(pad, text="Right")
        btn_back = ttk.Button(pad, text="Back")

        btn_forward.grid(row=0, column=1, sticky="ew", padx=6, pady=6)
        btn_left.grid(row=1, column=0, sticky="ew", padx=6, pady=6)
        btn_stop.grid(row=1, column=1, sticky="ew", padx=6, pady=6)
        btn_right.grid(row=1, column=2, sticky="ew", padx=6, pady=6)
        btn_back.grid(row=2, column=1, sticky="ew", padx=6, pady=6)

        self._bind_hold(btn_forward, lambda: self._manual_command(+self._manual_speed(), 0.0), "Forward")
        self._bind_hold(btn_back, lambda: self._manual_command(-self._manual_speed(), 0.0), "Back")
        self._bind_hold(btn_left, lambda: self._manual_command(0.0, +self._manual_wz()), "Left")
        self._bind_hold(btn_right, lambda: self._manual_command(0.0, -self._manual_wz()), "Right")
        btn_stop.configure(command=self._manual_stop)

        mix = ttk.Frame(frame)
        mix.grid(row=3, column=0, columnspan=3, sticky="ew", padx=8, pady=(0, 8))
        mix.columnconfigure(0, weight=1)
        mix.columnconfigure(1, weight=1)
        ttk.Button(mix, text="Forward Left", command=lambda: self._manual_command(self._manual_speed(), self._manual_wz())).grid(
            row=0, column=0, sticky="ew", padx=4, pady=4
        )
        ttk.Button(
            mix,
            text="Forward Right",
            command=lambda: self._manual_command(self._manual_speed(), -self._manual_wz()),
        ).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(
            mix,
            text="Back Left",
            command=lambda: self._manual_command(-self._manual_speed(), self._manual_wz()),
        ).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(
            mix,
            text="Back Right",
            command=lambda: self._manual_command(-self._manual_speed(), -self._manual_wz()),
        ).grid(row=1, column=1, sticky="ew", padx=4, pady=4)

    def _build_lidar_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Lidar Driver")
        frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        ttk.Button(frame, text="Start Lidar", command=self.start_lidar).grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        ttk.Button(frame, text="Stop Lidar", command=self.stop_lidar).grid(row=0, column=1, sticky="ew", padx=8, pady=8)
        ttk.Label(frame, textvariable=self.lidar_state_var).grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 8))

    def _build_auto_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Lidar Auto Follow")
        frame.grid(row=0, column=0, sticky="ew")
        for col in range(2):
            frame.columnconfigure(col, weight=1)

        items = [
            ("Scan topic", self.scan_topic_var),
            ("Status topic", self.status_topic_var),
            ("Row width m", self.row_width_var),
            ("Auto speed m/s", self.auto_speed_var),
            ("k_lat", self.k_lat_var),
            ("k_heading", self.k_heading_var),
            ("Center target m", self.center_y_target_var),
            ("Forward max m", self.forward_max_var),
            ("Max wz deg/s", self.max_wz_deg_var),
            ("Max heading deg/s", self.max_heading_wz_deg_var),
            ("Heading conflict m", self.heading_conflict_error_y_var),
            ("Heading conflict scale", self.heading_conflict_scale_var),
            ("Sensor yaw deg", self.sensor_yaw_deg_var),
        ]
        for idx, (label, var) in enumerate(items):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Label(frame, text=label).grid(row=row, column=col, sticky="w", padx=8, pady=6)
            ttk.Entry(frame, textvariable=var).grid(row=row, column=col + 1, sticky="ew", padx=8, pady=6)

        button_row = len(items) // 2 + len(items) % 2
        ttk.Checkbutton(frame, text="Reverse Auto", variable=self.auto_reverse_var).grid(
            row=button_row, column=0, columnspan=4, sticky="w", padx=8, pady=(6, 2)
        )
        button_row += 1
        ttk.Button(frame, text="Start Auto", command=self.start_auto_follow).grid(
            row=button_row, column=0, columnspan=2, sticky="ew", padx=8, pady=10
        )
        ttk.Button(frame, text="Stop Auto", command=self.stop_auto_follow).grid(
            row=button_row, column=2, columnspan=2, sticky="ew", padx=8, pady=10
        )
        ttk.Label(frame, textvariable=self.auto_state_var).grid(row=button_row + 1, column=0, columnspan=4, sticky="w", padx=8, pady=(0, 8))

    def _build_plot_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Lidar Top View")
        frame.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        parent.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.plot_canvas = tk.Canvas(frame, width=500, height=360, background="#101418", highlightthickness=0)
        self.plot_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

    def _build_status_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Status / Logs")
        frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(12, 0))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)

        ttk.Label(frame, textvariable=self.feedback_var).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 4))
        ttk.Label(frame, textvariable=self.row_state_var).grid(row=1, column=0, sticky="w", padx=8, pady=4)

        self.log_text = tk.Text(frame, height=18, wrap="word")
        self.log_text.grid(row=3, column=0, sticky="nsew", padx=8, pady=8)
        self.log_text.insert("end", "GUI ready.\n")
        self.log_text.configure(state="disabled")

    def _bind_hold(self, button: ttk.Button, on_press, label: str) -> None:
        button.bind("<ButtonPress-1>", lambda _event: on_press())
        button.bind("<ButtonRelease-1>", lambda _event: self._manual_stop())
        button.bind("<Leave>", lambda _event: self._manual_stop())
        button.bind("<ButtonPress-3>", lambda _event: self._manual_stop())
        button.configure(command=lambda: self._log(f"Hold button for continuous move: {label}"))

    def _manual_speed(self) -> float:
        return abs(float(self.manual_vx_var.get().strip()))

    def _manual_wz(self) -> float:
        return abs(float(self.manual_wz_var.get().strip()))

    def _manual_command(self, vx: float, wz: float) -> None:
        if self.sender is None:
            messagebox.showwarning("CAN", "Please connect CAN first.")
            return
        self.stop_auto_follow()
        self.sender.set_motion(vx, wz)
        self.control_state_var.set(f"Manual command vx={vx:+.2f} wz={wz:+.2f}")

    def _manual_stop(self) -> None:
        if self.sender is not None:
            self.sender.stop_motion()
        self.control_state_var.set("Manual idle")

    def connect_can(self, show_error: bool = True) -> None:
        if self.sender is not None:
            self.can_state_var.set("Already connected")
            return
        try:
            channel = self.channel_var.get().strip()
            bitrate = int(self.bitrate_var.get().strip())
            ok, logs = ensure_can_interface_up(channel, bitrate)
            for line in logs:
                self._log(line)
            if not ok:
                raise RuntimeError(f"failed to prepare {channel}")
            self.sender = VehicleSender(
                interface=self.interface_var.get().strip(),
                channel=channel,
                bitrate=bitrate,
                gear=self.gear_var.get().strip(),
                period_s=0.05,
            )
            self.sender.start()
            time.sleep(0.1)
            feedback = self.sender.feedback()
            if feedback:
                self._log(f"Vehicle feedback is streaming on {channel}.")
            else:
                self._log(f"No CAN feedback was received on {channel} yet.")
            self.can_state_var.set("Connected")
            self._log("CAN connected.")
        except Exception as exc:
            self.sender = None
            self.can_state_var.set(f"Connect failed: {exc}")
            if show_error:
                messagebox.showerror("CAN connect failed", str(exc))

    def _auto_initialize(self) -> None:
        try:
            self.connect_can(show_error=False)
        except Exception:
            pass

    def disconnect_can(self) -> None:
        self._manual_stop()
        if self.sender is not None:
            try:
                self.sender.close()
            except Exception:
                pass
        self.sender = None
        self.can_state_var.set("Disconnected")
        self._log("CAN disconnected.")

    def _auto_command(self) -> list[str]:
        return [
            "bash",
            "-lc",
            (
                f"source {ROS_SETUP} && "
                f"/usr/bin/python3 {FOLLOWER_PATH} "
                f"--scan-topic {self.scan_topic_var.get().strip()} "
                f"--status-topic {self.status_topic_var.get().strip()} "
                f"--interface {self.interface_var.get().strip()} "
                f"--channel {self.channel_var.get().strip()} "
                f"--bitrate {int(self.bitrate_var.get().strip())} "
                f"--gear {self.gear_var.get().strip()} "
                f"--row-width {float(self.row_width_var.get().strip())} "
                f"--speed {float(self.auto_speed_var.get().strip())} "
                f"--k-lat {float(self.k_lat_var.get().strip())} "
                f"--k-heading {float(self.k_heading_var.get().strip())} "
                f"--center-y-target {float(self.center_y_target_var.get().strip())} "
                f"--lookahead-x 0.75 "
                f"--forward-max {float(self.forward_max_var.get().strip())} "
                f"--sensor-yaw-deg {float(self.sensor_yaw_deg_var.get().strip())} "
                f"--max-wz-deg {min(abs(float(self.max_wz_deg_var.get().strip())), 5.0)} "
                f"--max-heading-wz-deg {max(0.0, float(self.max_heading_wz_deg_var.get().strip()))} "
                f"--heading-conflict-error-y {max(0.0, float(self.heading_conflict_error_y_var.get().strip()))} "
                f"--heading-conflict-scale {float(self.heading_conflict_scale_var.get().strip())} "
                f"--vehicle-width 0.40 "
                f"--min-points 12 "
                f"--min-bins 2 "
                f"--min-line-bins 4 "
                f"--min-side-points-per-bin 2 "
                f"--min-speed 0.04 "
                f"--slow-error-y 0.04 "
                f"--stop-error-y 0.065 "
                f"--one-side-stop-error-y 0.18 "
                f"--one-side-safety-stop-band 0.18 "
                f"--slow-heading-rad 0.18 "
                f"--safety-margin 0.04 "
                f"--history-window-s 0.4 "
                f"--min-center-history 2 "
                f"--center-y-alpha 0.75 "
                f"--center-y-max-jump 0.08 "
                f"--center-y-reject-abs 0.16 "
                f"--center-jump-reject 0.16 "
                f"--left-percentile 20.0 "
                f"--right-percentile 80.0 "
                f"--lost-hold-s 0.15 "
                f"--lost-hold-speed-scale 0.35 "
                f"--lost-hold-wz-scale 0.0"
                f"{' --reverse' if self.auto_reverse_var.get() else ''}"
            ),
        ]

    def start_auto_follow(self) -> None:
        if self.auto_process is not None and self.auto_process.poll() is None:
            self.auto_state_var.set("Auto already running")
            return
        self.start_lidar()
        self._manual_stop()
        if self.sender is not None:
            self.sender.suspend_output()
            self._log("Manual CAN sender suspended while auto follow is running.")
        try:
            cmd = self._auto_command()
        except Exception as exc:
            if self.sender is not None:
                self.sender.resume_output()
            messagebox.showerror("Bad auto parameters", str(exc))
            return
        try:
            self.auto_process = subprocess.Popen(
                cmd,
                cwd=str(ROOT.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            self.auto_process = None
            if self.sender is not None:
                self.sender.resume_output()
            self.auto_state_var.set(f"Auto start failed: {exc}")
            messagebox.showerror("Auto start failed", str(exc))
            return
        self.auto_state_var.set("Auto running")
        self._log("Auto follow started.")
        threading.Thread(target=self._read_auto_output, daemon=True).start()

    def _read_auto_output(self) -> None:
        process = self.auto_process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            text = line.rstrip()
            if text:
                print(f"[auto] {text}", flush=True)
            with self.auto_log_lock:
                self.auto_log_lines.append(text)
                self.auto_log_lines = self.auto_log_lines[-200:]
        code = process.wait()
        self.auto_state_var.set(f"Auto stopped code={code}")
        self._log(f"Auto follow exited with code {code}.")

    def stop_auto_follow(self) -> None:
        if self.auto_process is None:
            if self.sender is not None:
                self.sender.resume_output()
            return
        if self.auto_process.poll() is None:
            try:
                self.auto_process.terminate()
                self.auto_process.wait(timeout=2.0)
            except Exception:
                    try:
                        self.auto_process.kill()
                    except Exception:
                        pass
        self.auto_process = None
        if self.sender is not None:
            self.sender.resume_output()
            self.sender.stop_motion()
            self._log("Manual CAN sender resumed after auto follow stopped.")
        self.auto_state_var.set("Auto stopped")
        self._log("Auto follow stopped.")

    def _schedule_refresh(self) -> None:
        self._refresh_status()
        self.status_after_id = self.root.after(250, self._schedule_refresh)

    def _refresh_status(self) -> None:
        self._ensure_scan_probe_topic()
        self._refresh_lidar_state()
        if self.sender is not None:
            try:
                feedback = self.sender.feedback()
                ctrl = feedback.get("ctrl_fb", {})
                io = feedback.get("io_fb", {})
                self.feedback_var.set(
                    "Chassis: "
                    f"gear={ctrl.get('gear', '-')} "
                    f"vx={float(ctrl.get('vx', 0.0)):+.2f} "
                    f"wz={float(ctrl.get('wz', 0.0)):+.2f} "
                    f"unlock={io.get('unlock_ok', False)} "
                    f"estop={io.get('estop', False)}"
                )
            except Exception as exc:
                self.feedback_var.set(f"Chassis feedback error: {exc}")

        if self.auto_process is not None and self.auto_process.poll() is not None:
            self.auto_state_var.set(f"Auto stopped code={self.auto_process.returncode}")
            self.auto_process = None
            if self.sender is not None:
                self.sender.resume_output()
                self.sender.stop_motion()
                self._log("Manual CAN sender resumed after auto follower exited.")

        self._flush_auto_logs()
        self._flush_lidar_logs()
        self._refresh_scan_plot()

    def _flush_auto_logs(self) -> None:
        with self.auto_log_lock:
            if not self.auto_log_lines:
                return
            lines = self.auto_log_lines[:]
            self.auto_log_lines.clear()
        for line in lines:
            self._log(line)
            self._update_row_status_from_line(line)

    def _update_row_status_from_line(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        if text.startswith("{") and text.endswith("}"):
            try:
                payload = json.loads(text)
            except Exception:
                return
            self.row_state_var.set(
                "Row: "
                f"found={payload.get('found')} "
                f"mode={payload.get('mode')} "
                f"raw_center_y={payload.get('raw_center_y_m')} "
                f"filtered_center_y={payload.get('filtered_center_y_m')} "
                f"reject_reason={payload.get('reject_reason')}"
            )
            self.latest_row_payload = payload

    def _log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{stamp}] {text}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        if self.status_after_id is not None:
            self.root.after_cancel(self.status_after_id)
            self.status_after_id = None
        self.stop_auto_follow()
        self.stop_lidar()
        self._stop_scan_probe()
        self.disconnect_can()
        self.root.destroy()

    def run(self) -> int:
        self.start_lidar()
        self._start_scan_probe()
        self.root.mainloop()
        return 0

    def start_lidar(self) -> None:
        if self.lidar_process is not None and self.lidar_process.poll() is None:
            self.lidar_state_var.set("Lidar already running")
            return
        port_name = self._detect_lidar_port()
        if not port_name:
            self.lidar_state_var.set("Lidar port not found")
            self._log("Lidar port not found. Expected /dev/lidar, /dev/ttyACM*, or /dev/ttyUSB*.")
            return
        setup_cmd = f"source {ROS_SETUP}"
        if WORKSPACE_SETUP.exists():
            setup_cmd += f" && source {WORKSPACE_SETUP}"
        cmd = [
            "bash",
            "-lc",
            (
                f"{setup_cmd} && "
                "ros2 run lidar_pkg lidar_node "
                f"--ros-args -p port_name:={port_name} -p frame_id:=laser"
            ),
        ]
        try:
            self.lidar_process = subprocess.Popen(
                cmd,
                cwd=str(ROOT.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except Exception as exc:
            self.lidar_process = None
            self.lidar_state_var.set(f"Lidar start failed: {exc}")
            self._log(f"Lidar start failed: {exc}")
            return
        self.lidar_state_var.set(f"Lidar running on {port_name}")
        self._log(f"Lidar driver started on {port_name}.")
        threading.Thread(target=self._read_lidar_output, daemon=True).start()

    def stop_lidar(self) -> None:
        if self.lidar_process is None:
            self.lidar_state_var.set("Lidar stopped")
            return
        process = self.lidar_process
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=2.0)
            except Exception:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass
                try:
                    process.wait(timeout=1.0)
                except Exception:
                    pass
        self.lidar_process = None
        self.lidar_state_var.set("Lidar stopped")
        self._log("Lidar driver stopped.")

    def _read_lidar_output(self) -> None:
        process = self.lidar_process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            text = line.rstrip()
            if text:
                print(f"[lidar] {text}", flush=True)
            with self.lidar_log_lock:
                self.lidar_log_lines.append(text)
                self.lidar_log_lines = self.lidar_log_lines[-200:]

    def _flush_lidar_logs(self) -> None:
        with self.lidar_log_lock:
            if not self.lidar_log_lines:
                return
            lines = self.lidar_log_lines[:]
            self.lidar_log_lines.clear()
        for line in lines:
            self._log(f"[lidar] {line}")

    def _refresh_lidar_state(self) -> None:
        if self.lidar_process is None:
            return
        if self.lidar_process.poll() is not None:
            self.lidar_state_var.set(f"Lidar stopped code={self.lidar_process.returncode}")
            self.lidar_process = None

    def _detect_lidar_port(self) -> str:
        preferred = ["/dev/lidar"]
        fallback_patterns = ["/dev/ttyACM*", "/dev/ttyUSB*"]
        for path in preferred:
            if Path(path).exists():
                return path
        candidates: list[str] = []
        for pattern in fallback_patterns:
            candidates.extend(sorted(glob.glob(pattern)))
        return candidates[0] if candidates else ""

    def _start_scan_probe(self) -> None:
        if self.scan_probe is not None:
            return
        if not rclpy.ok():
            rclpy.init()
        self.scan_topic_active = self.scan_topic_var.get().strip()
        self.scan_probe = ScanProbe(self.scan_topic_active)
        self.scan_executor = SingleThreadedExecutor()
        self.scan_executor.add_node(self.scan_probe)
        self.scan_thread = threading.Thread(target=self.scan_executor.spin, daemon=True)
        self.scan_thread.start()

    def _stop_scan_probe(self) -> None:
        if self.scan_executor is not None:
            self.scan_executor.shutdown()
        if self.scan_probe is not None:
            try:
                self.scan_probe.destroy_node()
            except Exception:
                pass
        self.scan_probe = None
        self.scan_executor = None
        if self.scan_thread is not None:
            self.scan_thread.join(timeout=1.0)
        self.scan_thread = None
        self.scan_topic_active = ""

    def _ensure_scan_probe_topic(self) -> None:
        desired = self.scan_topic_var.get().strip()
        if not desired:
            return
        if self.scan_probe is None:
            self._start_scan_probe()
            return
        if desired == self.scan_topic_active:
            return
        self._log(f"Restarting scan probe on topic {desired}")
        self._stop_scan_probe()
        self._start_scan_probe()

    def _row_cfg(self) -> RowFollowerConfig:
        return RowFollowerConfig(
            row_width=float(self.row_width_var.get().strip()),
            min_row_width=0.48,
            max_row_width=0.78,
            forward_min=0.15,
            forward_max=float(self.forward_max_var.get().strip()),
            lateral_limit=0.75,
            range_min=0.05,
            range_max=6.0,
            bin_size=0.20,
            min_points=8,
            min_bins=2,
            min_line_bins=4,
            min_side_points_per_bin=2,
            center_deadband=0.03,
            left_percentile=30.0,
            right_percentile=70.0,
            sensor_yaw_deg=float(self.sensor_yaw_deg_var.get().strip()),
            vehicle_half_width=0.20,
            safety_margin=0.04,
            center_jump_reject=0.16,
        )

    def _refresh_scan_plot(self) -> None:
        canvas = self.plot_canvas
        canvas.delete("all")
        width = max(1, int(canvas.winfo_width()))
        height = max(1, int(canvas.winfo_height()))
        canvas.create_rectangle(0, 0, width, height, fill="#101418", outline="")
        canvas.create_text(12, 10, anchor="nw", fill="#e5e7eb", text="front", font=("TkDefaultFont", 10, "bold"))
        self._draw_axes(width, height)
        self._draw_legend(width)

        if self.scan_probe is None:
            canvas.create_text(width / 2, height / 2, fill="#9ca3af", text="No scan subscriber")
            return
        scan, scan_time = self.scan_probe.snapshot()
        if scan is None or (time.monotonic() - scan_time) > 0.5:
            canvas.create_text(width / 2, height / 2, fill="#9ca3af", text="Waiting for /scan")
            return

        cfg = self._row_cfg()
        estimate, debug = estimate_row(scan, cfg, self.last_good_row_width)
        self.latest_estimate = estimate
        self.latest_debug = debug
        if estimate.found and estimate.row_width > 0.0:
            self.last_good_row_width = float(estimate.row_width)
        sparse_web_points = debug.web_points[::2] if len(debug.web_points) > 80 else debug.web_points
        self._draw_points(sparse_web_points, width, height, "#475569", 2)
        self._draw_points(debug.points, width, height, "#60a5fa", 2)
        self._draw_points(debug.left_points, width, height, "#22c55e", 4)
        self._draw_points(debug.right_points, width, height, "#f97316", 4)
        self._draw_points(debug.virtual_left_points, width, height, "#94a3b8", 3)
        self._draw_points(debug.virtual_right_points, width, height, "#94a3b8", 3)
        self._draw_points(debug.center_points, width, height, "#f43f5e", 4)
        self._draw_virtual_polyline(debug.virtual_left_points, width, height, "#94a3b8", 2)
        self._draw_virtual_polyline(debug.virtual_right_points, width, height, "#94a3b8", 2)
        self._draw_virtual_polyline(debug.virtual_center_points, width, height, "#cbd5e1", 2)
        self._draw_target_point(estimate, width, height)
        self._draw_vehicle(width, height)
        self.row_state_var.set(
            "Row: "
            f"found={estimate.found} "
            f"mode={estimate.mode} "
            f"raw_center_y={estimate.raw_center_y:+.3f} "
            f"filtered_center_y={estimate.center_y:+.3f} "
            f"reject_reason={estimate.reject_reason or '-'}"
        )
        if debug.raw_points.size > 0 and debug.points.size == 0:
            self.row_state_var.set(
                "Row: raw scan exists but no points in front window; check Sensor yaw deg (try 180)"
            )

    def _draw_axes(self, width: int, height: int) -> None:
        origin_x = width * 0.5
        origin_y = self._robot_center_y(height)
        self.plot_canvas.create_line(origin_x, origin_y, origin_x, 18, fill="#334155")
        self.plot_canvas.create_line(30, origin_y, width - 30, origin_y, fill="#334155")
        meters_to_pixels = self._meters_to_pixels(width, height)
        for dist in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            radius = dist * meters_to_pixels
            self.plot_canvas.create_arc(
                origin_x - radius,
                origin_y - radius,
                origin_x + radius,
                origin_y + radius,
                start=0,
                extent=180,
                style=tk.ARC,
                outline="#1f2937",
                width=1,
            )
            self.plot_canvas.create_text(origin_x - radius + 10, origin_y - radius + 14, anchor="w", fill="#6b7280", text=f"{dist:.1f} m")
        for dist in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            left = self._project(0.0, +dist, width, height)
            right = self._project(0.0, -dist, width, height)
            self.plot_canvas.create_text(left[0] - 8, left[1] - 8, anchor="e", fill="#475569", text=f"{dist:.1f}")
            self.plot_canvas.create_text(right[0] + 8, right[1] - 8, anchor="w", fill="#475569", text=f"{dist:.1f}")

    def _draw_legend(self, width: int) -> None:
        entries = [
            ("raw scan", "#334155"),
            ("front window", "#60a5fa"),
            ("left inner", "#22c55e"),
            ("right inner", "#f97316"),
            ("center candidate", "#f43f5e"),
            ("virtual edge", "#94a3b8"),
        ]
        x = width - 130
        y = 14
        for label, color in entries:
            self.plot_canvas.create_rectangle(x, y, x + 12, y + 12, fill=color, outline="")
            self.plot_canvas.create_text(x + 18, y + 6, anchor="w", fill="#e5e7eb", text=label)
            y += 18

    def _draw_vehicle(self, width: int, height: int) -> None:
        cx, cy = self._project(0.0, 0.0, width, height)
        self.plot_canvas.create_rectangle(cx - 14, cy - 18, cx + 14, cy + 18, outline="#f8fafc", width=2)
        self.plot_canvas.create_line(cx, cy, cx, cy - 25, fill="#22d3ee", width=3)
        self.plot_canvas.create_polygon(cx, cy - 30, cx - 8, cy - 20, cx + 8, cy - 20, fill="#22d3ee", outline="")

    def _draw_points(self, points, width: int, height: int, color: str, radius: int) -> None:
        if points is None:
            return
        for point in points:
            x, y = self._project(float(point[0]), float(point[1]), width, height)
            self.plot_canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline="")

    def _draw_line(self, line: tuple[float, float], width: int, height: int, color: str, line_width: int) -> None:
        x0 = 0.0
        x1 = float(self.forward_max_var.get().strip())
        a, b = line
        p0 = self._project(x0, a * x0 + b, width, height)
        p1 = self._project(x1, a * x1 + b, width, height)
        self.plot_canvas.create_line(p0[0], p0[1], p1[0], p1[1], fill=color, width=line_width)

    def _draw_polyline(self, points, width: int, height: int, color: str, line_width: int) -> None:
        if points is None or len(points) < 2:
            return
        coords: list[float] = []
        for point in points:
            x, y = self._project(float(point[0]), float(point[1]), width, height)
            coords.extend([x, y])
        self.plot_canvas.create_line(*coords, fill=color, width=line_width)

    def _draw_virtual_polyline(self, points, width: int, height: int, color: str, line_width: int) -> None:
        if points is None or len(points) < 2:
            return
        for idx in range(len(points) - 1):
            p0 = self._project(float(points[idx][0]), float(points[idx][1]), width, height)
            p1 = self._project(float(points[idx + 1][0]), float(points[idx + 1][1]), width, height)
            self.plot_canvas.create_line(
                p0[0],
                p0[1],
                p1[0],
                p1[1],
                fill=color,
                width=line_width,
                dash=(6, 4),
            )

    def _draw_target_point(self, estimate: RowEstimate, width: int, height: int) -> None:
        if not estimate.found:
            return
        x, y = self._project(float(self._row_cfg().lookahead_x), float(estimate.center_y), width, height)
        self.plot_canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#f43f5e", outline="")

    def _project(self, x_m: float, y_m: float, width: int, height: int) -> tuple[float, float]:
        meters_to_pixels = self._meters_to_pixels(width, height)
        robot_center_x = width * 0.5
        robot_center_y = self._robot_center_y(height)
        px = robot_center_x - y_m * meters_to_pixels
        py = robot_center_y - x_m * meters_to_pixels
        return px, py

    def _robot_center_y(self, height: int) -> float:
        usable_height = max(1.0, height - 40.0)
        meters_to_pixels = min(
            max(1.0, (self.plot_canvas.winfo_width() - 40.0) / (2.0 * DISPLAY_RANGE_SIDE_M)),
            max(1.0, usable_height / (DISPLAY_RANGE_FRONT_M + DISPLAY_RANGE_BACK_M)),
        )
        return height - 20 - DISPLAY_RANGE_BACK_M * meters_to_pixels

    def _meters_to_pixels(self, width: int, height: int) -> float:
        usable_width = max(1.0, width - 40.0)
        usable_height = max(1.0, height - 40.0)
        return min(
            usable_width / (2.0 * DISPLAY_RANGE_SIDE_M),
            usable_height / (DISPLAY_RANGE_FRONT_M + DISPLAY_RANGE_BACK_M),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GUI for manual driving and lidar centerline auto-follow")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=500000)
    parser.add_argument("--gear", default="6", choices=["neutral", "4t4d", "crab", "6", "8"])
    parser.add_argument("--manual-speed", type=float, default=0.20)
    parser.add_argument("--manual-wz", type=float, default=0.45)
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--status-topic", default="/plant_row/status")
    parser.add_argument("--row-width", type=float, default=0.60)
    parser.add_argument("--auto-speed", type=float, default=0.12)
    parser.add_argument("--k-lat", type=float, default=1.50)
    parser.add_argument("--k-heading", type=float, default=0.25)
    parser.add_argument("--center-y-target", type=float, default=0.02)
    parser.add_argument("--forward-max", type=float, default=1.60)
    parser.add_argument("--max-wz-deg", type=float, default=1.8)
    parser.add_argument("--max-heading-wz-deg", type=float, default=0.5)
    parser.add_argument("--heading-conflict-error-y", type=float, default=0.012)
    parser.add_argument("--heading-conflict-scale", type=float, default=0.0)
    parser.add_argument("--sensor-yaw-deg", type=float, default=180.0)
    parser.add_argument("--auto-reverse", action="store_true")
    return parser.parse_args()


def main() -> int:
    return PlantLidarGUI(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
