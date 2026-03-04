#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
import time
from typing import Dict, Tuple

import cv2
import numpy as np


WINDOW_NAME = "Undistort Tuner (Python)"


@dataclasses.dataclass
class Params:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    alpha: float


@dataclasses.dataclass
class SliderSpec:
    name: str
    min_value: float
    max_value: float
    ticks: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive OpenCV undistort parameter tuner (Python GUI)."
    )
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument(
        "--camera", default="", help="Initial camera YAML (camera_matrix + distortion_coefficients)"
    )
    parser.add_argument("--frame", type=int, default=0, help="Initial frame index")
    parser.add_argument(
        "--export-frames",
        type=int,
        default=300,
        help="Frames exported when pressing 'e' (default: 300)",
    )
    parser.add_argument(
        "--export-prefix",
        default="py_tuned",
        help="Output filename prefix for 'e' export and 's' snapshot",
    )
    return parser.parse_args()


def load_yaml_params(yaml_path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    fs = cv2.FileStorage(str(yaml_path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Cannot open YAML: {yaml_path}")

    k_node = fs.getNode("camera_matrix")
    if k_node.empty():
        k_node = fs.getNode("K")

    d_node = fs.getNode("distortion_coefficients")
    if d_node.empty():
        d_node = fs.getNode("dist_coeffs")
    if d_node.empty():
        d_node = fs.getNode("D")

    k = k_node.mat()
    d = d_node.mat()
    fs.release()

    if k is None or d is None:
        raise RuntimeError("YAML missing camera_matrix and distortion_coefficients")

    k = np.asarray(k, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    if k.shape != (3, 3):
        raise RuntimeError("camera_matrix must be 3x3")
    if d.size < 5:
        d = np.pad(d, (0, 5 - d.size))

    return k, d[:5]


def build_default_params(width: int, height: int) -> Params:
    f = 0.9 * max(width, height)
    return Params(
        fx=float(f),
        fy=float(f),
        cx=(width - 1.0) * 0.5,
        cy=(height - 1.0) * 0.5,
        k1=-0.25,
        k2=0.08,
        p1=0.0,
        p2=0.0,
        k3=0.0,
        alpha=0.0,
    )


def params_from_matrices(k: np.ndarray, d: np.ndarray) -> Params:
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    if d.size < 5:
        d = np.pad(d, (0, 5 - d.size))
    return Params(
        fx=float(k[0, 0]),
        fy=float(k[1, 1]),
        cx=float(k[0, 2]),
        cy=float(k[1, 2]),
        k1=float(d[0]),
        k2=float(d[1]),
        p1=float(d[2]),
        p2=float(d[3]),
        k3=float(d[4]),
        alpha=0.0,
    )


def camera_matrix_from_params(p: Params) -> np.ndarray:
    return np.array([[p.fx, 0.0, p.cx], [0.0, p.fy, p.cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def dist_coeffs_from_params(p: Params) -> np.ndarray:
    return np.array([p.k1, p.k2, p.p1, p.p2, p.k3], dtype=np.float64)


def to_slider(value: float, spec: SliderSpec) -> int:
    value = min(max(value, spec.min_value), spec.max_value)
    ratio = (value - spec.min_value) / (spec.max_value - spec.min_value)
    return int(round(ratio * spec.ticks))


def from_slider(slider_value: int, spec: SliderSpec) -> float:
    slider_value = min(max(slider_value, 0), spec.ticks)
    ratio = float(slider_value) / float(spec.ticks)
    return spec.min_value + ratio * (spec.max_value - spec.min_value)


def draw_grid(image: np.ndarray, step: int = 120) -> None:
    h, w = image.shape[:2]
    color = (80, 80, 80)
    for x in range(step, w, step):
        cv2.line(image, (x, 0), (x, h - 1), color, 1, cv2.LINE_AA)
    for y in range(step, h, step):
        cv2.line(image, (0, y), (w - 1, y), color, 1, cv2.LINE_AA)


def add_label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (8, 8), (300, 42), (0, 0, 0), -1)
    cv2.putText(image, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def format_params(p: Params) -> str:
    return (
        f"fx={p.fx:.6f} fy={p.fy:.6f} cx={p.cx:.6f} cy={p.cy:.6f} "
        f"k1={p.k1:.6f} k2={p.k2:.6f} p1={p.p1:.6f} p2={p.p2:.6f} k3={p.k3:.6f} alpha={p.alpha:.6f}"
    )


def fit_for_display(image: np.ndarray, max_w: int = 1800, max_h: int = 980) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    if scale >= 1.0:
        return image
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)


def save_yaml(params: Params, output_yaml: pathlib.Path) -> None:
    fs = cv2.FileStorage(str(output_yaml), cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", camera_matrix_from_params(params))
    fs.write("distortion_coefficients", dist_coeffs_from_params(params).reshape(1, 5))
    fs.write("alpha", float(params.alpha))
    fs.release()


def export_clip(
    input_video: pathlib.Path,
    params: Params,
    frame_size: Tuple[int, int],
    fps: float,
    start_frame: int,
    max_frames: int,
    out_undist_path: pathlib.Path,
    out_compare_path: pathlib.Path,
) -> int:
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    width, height = frame_size
    camera_matrix = camera_matrix_from_params(params)
    dist_coeffs = dist_coeffs_from_params(params)
    new_k, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (width, height), params.alpha, (width, height)
    )
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_k, (width, height), cv2.CV_16SC2
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_undist = cv2.VideoWriter(str(out_undist_path), fourcc, fps, (width, height))
    writer_compare = cv2.VideoWriter(str(out_compare_path), fourcc, fps, (width * 2, height))
    if not writer_undist.isOpened() or not writer_compare.isOpened():
        cap.release()
        writer_undist.release()
        writer_compare.release()
        raise RuntimeError("Failed to open output video writer")

    processed = 0
    while True:
        if max_frames > 0 and processed >= max_frames:
            break
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

        left = frame.copy()
        right = undistorted.copy()
        cv2.putText(left, "Original", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(right, "Undistorted", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        compare = cv2.hconcat([left, right])

        writer_undist.write(undistorted)
        writer_compare.write(compare)
        processed += 1

    cap.release()
    writer_undist.release()
    writer_compare.release()
    return processed


def main() -> int:
    args = parse_args()
    input_video = pathlib.Path(args.input)
    if not input_video.exists():
        print(f"Input video not found: {input_video}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        print(f"Cannot open video: {input_video}", file=sys.stderr)
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    print(f"OpenCV version: {cv2.__version__}")
    print(f"Video: {input_video}")
    print(f"Resolution: {width}x{height}, FPS: {fps:.4f}, total frames: {total_frames}")

    default_params = build_default_params(width, height)
    initial_params = dataclasses.replace(default_params)
    if args.camera:
        yaml_path = pathlib.Path(args.camera)
        if not yaml_path.exists():
            print(f"YAML not found: {yaml_path}", file=sys.stderr)
            return 1
        k, d = load_yaml_params(yaml_path)
        initial_params = params_from_matrices(k, d)
        print(f"Loaded initial params from YAML: {yaml_path}")

    frame_idx_init = min(max(args.frame, 0), total_frames - 1)

    specs: Dict[str, SliderSpec] = {
        "fx": SliderSpec("fx", width * 0.30, width * 3.00, 3000),
        "fy": SliderSpec("fy", height * 0.30, height * 3.00, 3000),
        "cx": SliderSpec("cx", -width * 0.50, width * 1.50, 3000),
        "cy": SliderSpec("cy", -height * 0.50, height * 1.50, 3000),
        "k1": SliderSpec("k1", -1.0, 1.0, 4000),
        "k2": SliderSpec("k2", -1.0, 1.0, 4000),
        "p1": SliderSpec("p1", -0.2, 0.2, 4000),
        "p2": SliderSpec("p2", -0.2, 0.2, 4000),
        "k3": SliderSpec("k3", -1.0, 1.0, 4000),
        "alpha": SliderSpec("alpha", 0.0, 1.0, 1000),
    }

    def noop(_: int) -> None:
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1600, 900)
    cv2.createTrackbar("frame", WINDOW_NAME, frame_idx_init, total_frames - 1, noop)
    for key in ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "alpha"]:
        init_value = getattr(initial_params, key)
        cv2.createTrackbar(key, WINDOW_NAME, to_slider(init_value, specs[key]), specs[key].ticks, noop)

    last_frame_idx = -1
    last_signature = ""
    last_frame = None
    last_undistorted = None
    save_count = 1

    print("Controls:")
    print("  '['/']': prev/next frame   s: save YAML+images   e: export clip   r: reset   q/ESC: quit")

    while True:
        frame_idx = cv2.getTrackbarPos("frame", WINDOW_NAME)

        params = Params(
            fx=from_slider(cv2.getTrackbarPos("fx", WINDOW_NAME), specs["fx"]),
            fy=from_slider(cv2.getTrackbarPos("fy", WINDOW_NAME), specs["fy"]),
            cx=from_slider(cv2.getTrackbarPos("cx", WINDOW_NAME), specs["cx"]),
            cy=from_slider(cv2.getTrackbarPos("cy", WINDOW_NAME), specs["cy"]),
            k1=from_slider(cv2.getTrackbarPos("k1", WINDOW_NAME), specs["k1"]),
            k2=from_slider(cv2.getTrackbarPos("k2", WINDOW_NAME), specs["k2"]),
            p1=from_slider(cv2.getTrackbarPos("p1", WINDOW_NAME), specs["p1"]),
            p2=from_slider(cv2.getTrackbarPos("p2", WINDOW_NAME), specs["p2"]),
            k3=from_slider(cv2.getTrackbarPos("k3", WINDOW_NAME), specs["k3"]),
            alpha=from_slider(cv2.getTrackbarPos("alpha", WINDOW_NAME), specs["alpha"]),
        )
        signature = format_params(params)

        if frame_idx != last_frame_idx or signature != last_signature:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"Failed to read frame {frame_idx}", file=sys.stderr)
                break

            k = camera_matrix_from_params(params)
            d = dist_coeffs_from_params(params)
            new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, (width, height), params.alpha, (width, height))
            undistorted = cv2.undistort(frame, k, d, None, new_k)

            original = frame.copy()
            corrected = undistorted.copy()
            draw_grid(original)
            draw_grid(corrected)
            add_label(original, "Original")
            add_label(corrected, "Undistorted")

            orig_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corr_gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
            orig_edge = cv2.Canny(orig_gray, 120, 240)
            corr_edge = cv2.Canny(corr_gray, 120, 240)
            orig_edge = cv2.cvtColor(orig_edge, cv2.COLOR_GRAY2BGR)
            corr_edge = cv2.cvtColor(corr_edge, cv2.COLOR_GRAY2BGR)
            add_label(orig_edge, "Original Edge")
            add_label(corr_edge, "Undistorted Edge")

            top = cv2.hconcat([original, corrected])
            bottom = cv2.hconcat([orig_edge, corr_edge])
            board = cv2.vconcat([top, bottom])
            overlay1 = f"Frame: {frame_idx}/{total_frames - 1}"
            cv2.putText(board, overlay1, (20, board.shape[0] - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(
                board,
                signature,
                (20, board.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            board_view = fit_for_display(board)
            cv2.imshow(WINDOW_NAME, board_view)

            last_frame = frame
            last_undistorted = undistorted
            last_frame_idx = frame_idx
            last_signature = signature

        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in (ord("["), ord(",")):
            cv2.setTrackbarPos("frame", WINDOW_NAME, max(0, frame_idx - 1))
        elif key in (ord("]"), ord(".")):
            cv2.setTrackbarPos("frame", WINDOW_NAME, min(total_frames - 1, frame_idx + 1))
        elif key in (ord("r"), ord("R")):
            for field_name, spec in specs.items():
                cv2.setTrackbarPos(field_name, WINDOW_NAME, to_slider(getattr(initial_params, field_name), spec))
        elif key in (ord("s"), ord("S")):
            if last_frame is not None and last_undistorted is not None:
                ts = int(time.time())
                stem = f"{args.export_prefix}_{ts}_{save_count}"
                original_path = pathlib.Path(f"{stem}_original.png")
                undist_path = pathlib.Path(f"{stem}_undistorted.png")
                yaml_path = pathlib.Path(f"{stem}_camera.yaml")
                cv2.imwrite(str(original_path), last_frame)
                cv2.imwrite(str(undist_path), last_undistorted)
                save_yaml(params, yaml_path)
                print("Saved snapshot:")
                print(f"  {original_path}")
                print(f"  {undist_path}")
                print(f"  {yaml_path}")
                print(f"  {format_params(params)}")
                save_count += 1
        elif key in (ord("e"), ord("E")):
            ts = int(time.time())
            out_undist = pathlib.Path(f"{args.export_prefix}_{ts}_undistorted_clip.mp4")
            out_compare = pathlib.Path(f"{args.export_prefix}_{ts}_compare_clip.mp4")
            print(f"Exporting clip from frame {frame_idx}, max_frames={args.export_frames} ...")
            try:
                processed = export_clip(
                    input_video=input_video,
                    params=params,
                    frame_size=(width, height),
                    fps=fps,
                    start_frame=frame_idx,
                    max_frames=max(0, args.export_frames),
                    out_undist_path=out_undist,
                    out_compare_path=out_compare,
                )
                yaml_path = pathlib.Path(f"{args.export_prefix}_{ts}_camera.yaml")
                save_yaml(params, yaml_path)
                print(f"Export done. processed={processed}")
                print(f"  {out_undist}")
                print(f"  {out_compare}")
                print(f"  {yaml_path}")
            except Exception as exc:  # noqa: BLE001
                print(f"Export failed: {exc}", file=sys.stderr)

    cap.release()
    cv2.destroyAllWindows()

    print("Final params:")
    print(f"  {format_params(params)}")
    print("Use with existing video tool:")
    print(
        "  ./build/opencv_undistort_video "
        f"--input \"{input_video}\" "
        f"--fx {params.fx:.6f} --fy {params.fy:.6f} --cx {params.cx:.6f} --cy {params.cy:.6f} "
        f"--k1 {params.k1:.6f} --k2 {params.k2:.6f} --p1 {params.p1:.6f} --p2 {params.p2:.6f} --k3 {params.k3:.6f} "
        f"--alpha {params.alpha:.6f} --output tuned_output.mp4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
