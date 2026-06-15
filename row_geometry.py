#!/usr/bin/env python3
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ROBOT_FRAME_FRONT = 0.22
ROBOT_FRAME_BACK = 0.40
ROBOT_FRAME_LEFT = 0.20
ROBOT_FRAME_RIGHT = 0.20


@dataclass
class RowFollowerConfig:
    row_width: float = 1.0
    min_row_width: float = 0.45
    max_row_width: float = 1.8
    lookahead_x: float = 1.0
    forward_min: float = 0.35
    forward_max: float = 2.2
    lateral_limit: float = 1.8
    range_min: float = 0.05
    range_max: float = 6.0
    bin_size: float = 0.20
    min_points: int = 30
    min_bins: int = 4
    center_deadband: float = 0.08
    left_percentile: float = 20.0
    right_percentile: float = 80.0
    sensor_yaw_deg: float = 0.0


@dataclass
class RowEstimate:
    found: bool
    center_y: float = 0.0
    heading_rad: float = 0.0
    row_width: float = 0.0
    left_bins: int = 0
    right_bins: int = 0
    mode: str = "lost"
    left_line: tuple[float, float] | None = None
    right_line: tuple[float, float] | None = None
    center_line: tuple[float, float] | None = None


@dataclass
class RowDebugData:
    raw_points: np.ndarray
    web_points: np.ndarray
    points: np.ndarray
    left_points: np.ndarray
    right_points: np.ndarray


def _cluster_by_gap(points: np.ndarray, gap_m: float = 0.14) -> list[np.ndarray]:
    if len(points) == 0:
        return []
    order = np.argsort(points[:, 1])
    pts = points[order]
    clusters: list[list[np.ndarray]] = [[pts[0]]]
    for point in pts[1:]:
        if abs(float(point[1]) - float(clusters[-1][-1][1])) > gap_m:
            clusters.append([point])
        else:
            clusters[-1].append(point)
    return [np.asarray(cluster, dtype=np.float64) for cluster in clusters if cluster]


def _boundary_value_for_cluster(cluster: np.ndarray, side: str) -> float:
    if side == "left":
        return float(np.min(cluster[:, 1]))
    return float(np.max(cluster[:, 1]))


def _cluster_by_x_gap(points: np.ndarray, gap_m: float = 0.24) -> list[np.ndarray]:
    if len(points) == 0:
        return []
    order = np.argsort(points[:, 0])
    pts = points[order]
    clusters: list[list[np.ndarray]] = [[pts[0]]]
    for point in pts[1:]:
        if abs(float(point[0]) - float(clusters[-1][-1][0])) > gap_m:
            clusters.append([point])
        else:
            clusters[-1].append(point)
    return [np.asarray(cluster, dtype=np.float64) for cluster in clusters if cluster]


def _smooth_boundary_series(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return points
    smoothed = points.copy()
    for idx in range(1, len(points) - 1):
        window = points[idx - 1 : idx + 2, 1]
        smoothed[idx, 1] = float(np.median(window))
    return smoothed


def _pot_clusters(points: np.ndarray, side: str) -> list[np.ndarray]:
    if len(points) == 0:
        return []
    x_clusters = _cluster_by_x_gap(points)
    merged: list[np.ndarray] = []
    for cluster in x_clusters:
        y_clusters = _cluster_by_gap(cluster, gap_m=0.10)
        if not y_clusters:
            continue
        if side == "left":
            best = min(y_clusters, key=lambda item: float(np.min(item[:, 1])))
        else:
            best = max(y_clusters, key=lambda item: float(np.max(item[:, 1])))
        if len(best) >= 2:
            merged.append(best)
    return merged


def _exclude_robot_frame(points: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return points
    x = points[:, 0]
    y = points[:, 1]
    mask = ~(
        (x > -ROBOT_FRAME_BACK)
        & (x < ROBOT_FRAME_FRONT)
        & (y > -ROBOT_FRAME_RIGHT)
        & (y < ROBOT_FRAME_LEFT)
    )
    return points[mask]


def _downsample_points(points: np.ndarray, max_points: int = 180) -> np.ndarray:
    if points.size == 0 or len(points) <= max_points:
        return points
    step = max(1, len(points) // max_points)
    return points[::step]


def raw_scan_to_points(scan, cfg: RowFollowerConfig) -> np.ndarray:
    ranges = np.asarray(scan.ranges, dtype=np.float64)
    if ranges.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    angles = scan.angle_min + np.arange(ranges.size, dtype=np.float64) * scan.angle_increment
    valid = np.isfinite(ranges)
    valid &= ranges >= max(float(scan.range_min), float(cfg.range_min))
    valid &= ranges <= min(float(scan.range_max), float(cfg.range_max))
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)
    ranges = ranges[valid]
    angles = angles[valid] + math.radians(float(cfg.sensor_yaw_deg))
    x = ranges * np.cos(angles)
    y = ranges * np.sin(angles)
    return np.column_stack((x, y))


def scan_to_points(scan, cfg: RowFollowerConfig) -> np.ndarray:
    raw_points = raw_scan_to_points(scan, cfg)
    if raw_points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    x = raw_points[:, 0]
    y = raw_points[:, 1]
    mask = x >= float(cfg.forward_min)
    mask &= x <= float(cfg.forward_max)
    mask &= np.abs(y) <= float(cfg.lateral_limit)
    if not np.any(mask):
        return np.empty((0, 2), dtype=np.float64)
    return raw_points[mask]


def fit_line(points: np.ndarray) -> tuple[float, float]:
    coeffs = np.polyfit(points[:, 0], points[:, 1], deg=1)
    return float(coeffs[0]), float(coeffs[1])


def _interp_curve(points: np.ndarray, xs: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(points[:, 0])
    x_src = points[order, 0]
    y_src = points[order, 1]
    if len(x_src) == 1:
        return np.full(xs.shape, y_src[0], dtype=np.float64)
    return np.interp(xs, x_src, y_src)


def _local_tangent_line(points: np.ndarray, x_ref: float) -> tuple[float, float] | None:
    if len(points) < 2:
        return None
    order = np.argsort(points[:, 0])
    pts = points[order]
    window = pts[np.abs(pts[:, 0] - float(x_ref)) <= 0.35]
    if len(window) < 2:
        window = pts
    if len(window) < 2:
        return None
    if float(window[:, 0].max() - window[:, 0].min()) < 0.10:
        if len(pts) >= 2 and float(pts[:, 0].max() - pts[:, 0].min()) >= 0.10:
            window = pts
        else:
            return None
    a, b = fit_line(window)
    return (a, b)


def boundary_points(
    points: np.ndarray,
    cfg: RowFollowerConfig,
    side: str,
    expected_y: float | None = None,
) -> np.ndarray:
    expected_tol = max(0.10, 0.35 * float(cfg.row_width))
    if side == "left":
        side_points = points[points[:, 1] > float(cfg.center_deadband)]
    else:
        side_points = points[points[:, 1] < -float(cfg.center_deadband)]
    if len(side_points) == 0:
        return np.empty((0, 2), dtype=np.float64)

    clusters = _pot_clusters(side_points, side)
    boundary_samples: list[list[float]] = []
    for cluster in clusters:
        boundary_y = _boundary_value_for_cluster(cluster, side)
        if expected_y is not None and abs(boundary_y - float(expected_y)) > expected_tol:
            continue
        boundary_x = float(np.median(cluster[:, 0]))
        boundary_samples.append([boundary_x, boundary_y])

    if not boundary_samples:
        return np.empty((0, 2), dtype=np.float64)

    result = np.asarray(boundary_samples, dtype=np.float64)
    result = result[np.argsort(result[:, 0])]
    unique_samples: list[list[float]] = []
    for point in result:
        if unique_samples and abs(float(point[0]) - float(unique_samples[-1][0])) < 0.08:
            unique_samples[-1][0] = 0.5 * (unique_samples[-1][0] + float(point[0]))
            unique_samples[-1][1] = 0.5 * (unique_samples[-1][1] + float(point[1]))
        else:
            unique_samples.append([float(point[0]), float(point[1])])
    return _smooth_boundary_series(np.asarray(unique_samples, dtype=np.float64))


def estimate_row(scan, cfg: RowFollowerConfig, last_good_row_width: float) -> tuple[RowEstimate, RowDebugData]:
    raw_points = raw_scan_to_points(scan, cfg)
    web_points = _downsample_points(_exclude_robot_frame(raw_points), max_points=180)
    points = scan_to_points(scan, cfg)
    empty = RowDebugData(
        raw_points=raw_points,
        web_points=web_points,
        points=points,
        left_points=np.empty((0, 2), dtype=np.float64),
        right_points=np.empty((0, 2), dtype=np.float64),
    )
    if len(points) < int(cfg.min_points):
        return RowEstimate(found=False, mode="too_few_points"), empty

    row_width_ref = float(last_good_row_width or cfg.row_width)
    # Keep the pot-edge samples discrete. Interpolating across empty bins makes
    # sparse flower-pot returns look like continuous walls and distorts the GUI.
    left_points = boundary_points(points, cfg, "left", expected_y=0.5 * row_width_ref)
    right_points = boundary_points(points, cfg, "right", expected_y=-0.5 * row_width_ref)
    debug = RowDebugData(
        raw_points=raw_points,
        web_points=web_points,
        points=points,
        left_points=left_points,
        right_points=right_points,
    )
    enough_left = len(left_points) >= int(cfg.min_bins)
    enough_right = len(right_points) >= int(cfg.min_bins)
    if not enough_left and not enough_right:
        return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="no_edges"), debug

    lookahead_x = float(cfg.lookahead_x)

    left_line = _local_tangent_line(left_points, lookahead_x) if enough_left else None
    right_line = _local_tangent_line(right_points, lookahead_x) if enough_right else None
    center_line = None

    if enough_left and enough_right:
        x_min = max(float(cfg.forward_min), float(left_points[:, 0].min()), float(right_points[:, 0].min()))
        x_max = min(float(cfg.forward_max), float(left_points[:, 0].max()), float(right_points[:, 0].max()))
        if x_max <= x_min + 1e-6:
            return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="bad_overlap"), debug
        xs = np.arange(x_min, x_max + 0.5 * float(cfg.bin_size), float(cfg.bin_size), dtype=np.float64)
        if len(xs) < 2:
            xs = np.array([x_min, x_max], dtype=np.float64)
        left_curve = _interp_curve(left_points, xs)
        right_curve = _interp_curve(right_points, xs)
        center_curve = 0.5 * (left_curve + right_curve)
        width_curve = left_curve - right_curve
        width_near = float(np.interp(lookahead_x, xs, width_curve))
        left_y = float(np.interp(lookahead_x, xs, left_curve))
        right_y = float(np.interp(lookahead_x, xs, right_curve))
        row_width = width_near
        if row_width < float(cfg.min_row_width) or row_width > float(cfg.max_row_width):
            return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="bad_width"), debug
        center_points = np.column_stack((xs, center_curve))
        center_line = _local_tangent_line(center_points, lookahead_x)
        if center_line is None:
            return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="bad_center"), debug
        center_a, center_b = center_line
        return (
            RowEstimate(
                found=True,
                center_y=float(np.interp(lookahead_x, xs, center_curve)),
                heading_rad=math.atan(center_a),
                row_width=row_width,
                left_bins=len(left_points),
                right_bins=len(right_points),
                mode="both_edges",
                left_line=left_line,
                right_line=right_line,
                center_line=center_line,
            ),
            debug,
        )

    if enough_left:
        center_points = left_points.copy()
        center_points[:, 1] = center_points[:, 1] - 0.5 * row_width_ref
        center_line = _local_tangent_line(center_points, lookahead_x)
        if center_line is None:
            return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="left_short"), debug
        center_a, center_b = center_line
        center_y = float(np.interp(lookahead_x, center_points[:, 0], center_points[:, 1]))
        return (
            RowEstimate(
                found=True,
                center_y=center_y,
                heading_rad=math.atan(center_a),
                row_width=row_width_ref,
                left_bins=len(left_points),
                right_bins=len(right_points),
                mode="left_only",
                left_line=left_line,
                center_line=center_line,
            ),
            debug,
        )

    center_points = right_points.copy()
    center_points[:, 1] = center_points[:, 1] + 0.5 * row_width_ref
    center_line = _local_tangent_line(center_points, lookahead_x)
    if center_line is None:
        return RowEstimate(found=False, left_bins=len(left_points), right_bins=len(right_points), mode="right_short"), debug
    center_a, center_b = center_line
    center_y = float(np.interp(lookahead_x, center_points[:, 0], center_points[:, 1]))
    return (
        RowEstimate(
            found=True,
            center_y=center_y,
            heading_rad=math.atan(center_a),
            row_width=row_width_ref,
            left_bins=len(left_points),
            right_bins=len(right_points),
            mode="right_only",
            right_line=right_line,
            center_line=center_line,
        ),
        debug,
    )
