from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import psutil
from ultralytics import YOLO


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_NAMES = ["lifelineon", "lifelineoff"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> List[int]:
    left = max(0, min(int(math.floor(x1)), width - 1))
    top = max(0, min(int(math.floor(y1)), height - 1))
    right = max(left + 1, min(int(math.ceil(x2)), width))
    bottom = max(top + 1, min(int(math.ceil(y2)), height))
    return [left, top, right, bottom]


def xyxy_to_yolo(bbox: List[int], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = bbox
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    x_center = x1 + box_width / 2.0
    y_center = y1 + box_height / 2.0
    return [
        x_center / width,
        y_center / height,
        box_width / width,
        box_height / height,
    ]


@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    model_path: Path
    sample_fps: float = 1.0
    confidence_threshold: float = 0.45
    iou_threshold: float = 0.60
    imgsz: int = 960
    device: str = "cpu"
    ram_sample_interval_sec: float = 0.02
    bbox_padding_px: int = 12
    positive_label: str = "lifelineon"
    save_all_detected_classes: bool = False
    max_videos: Optional[int] = None
    max_frames_per_video: Optional[int] = None
    allowed_video_extensions: Optional[List[str]] = None
    class_names: Optional[List[str]] = None

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        return cls(
            input_dir=Path(payload["input_dir"]),
            output_dir=Path(payload["output_dir"]),
            model_path=Path(payload["model_path"]),
            sample_fps=safe_float(payload.get("sample_fps", 1.0), 1.0),
            confidence_threshold=safe_float(payload.get("confidence_threshold", 0.45), 0.45),
            iou_threshold=safe_float(payload.get("iou_threshold", 0.60), 0.60),
            imgsz=int(payload.get("imgsz", 960)),
            device=str(payload.get("device", "cpu")),
            ram_sample_interval_sec=safe_float(payload.get("ram_sample_interval_sec", 0.02), 0.02),
            bbox_padding_px=int(payload.get("bbox_padding_px", 12)),
            positive_label=str(payload.get("positive_label", "lifelineon")),
            save_all_detected_classes=bool(payload.get("save_all_detected_classes", False)),
            max_videos=payload.get("max_videos"),
            max_frames_per_video=payload.get("max_frames_per_video"),
            allowed_video_extensions=payload.get("allowed_video_extensions"),
            class_names=payload.get("class_names"),
        )


class ConsoleLogger:
    def info(self, message: str) -> None:
        print(message)

    def warning(self, message: str) -> None:
        print(f"[WARN] {message}")

    def error(self, message: str) -> None:
        print(f"[ERROR] {message}")


class RamMonitor:
    def __init__(self, process: psutil.Process, interval_sec: float) -> None:
        self.process = process
        self.interval_sec = max(0.005, interval_sec)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_rss_bytes = 0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            rss_bytes = self.process.memory_info().rss
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        self.peak_rss_bytes = self.process.memory_info().rss
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        return self.peak_rss_bytes / (1024 * 1024)


class VideoMiningPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.logger = ConsoleLogger()
        self.process = psutil.Process(os.getpid())
        self.model = self._load_model()
        self.class_names = self._load_names()
        self.run_stats: Dict[str, Any] = {
            "videos_processed": 0,
            "frames_sampled": 0,
            "frames_with_errors": 0,
            "frames_with_positive_detections": 0,
            "saved_frames": 0,
            "peak_ram_mb": 0.0,
        }

    def _load_model(self) -> YOLO:
        try:
            return YOLO(str(self.config.model_path), task="detect")
        except Exception as exc:
            fallback_path = self.config.model_path.with_suffix(".onnx")
            if self.config.model_path.suffix.lower() == ".pt" and fallback_path.exists():
                self.logger.warning(
                    f"Failed to load {self.config.model_path.name} ({exc}). Falling back to {fallback_path.name}."
                )
                return YOLO(str(fallback_path), task="detect")
            raise

    def _load_names(self) -> List[str]:
        if self.config.class_names:
            return [str(name) for name in self.config.class_names]
        names = getattr(self.model.model, "names", None)
        if isinstance(names, dict):
            return [str(names[idx]) for idx in sorted(names)]
        if isinstance(names, list) and names:
            return [str(name) for name in names]
        return DEFAULT_NAMES

    def discover_videos(self) -> List[Path]:
        extensions = self.config.allowed_video_extensions or sorted(VIDEO_EXTENSIONS)
        extension_set = {ext.lower() for ext in extensions}
        videos = [
            path
            for path in sorted(self.config.input_dir.iterdir())
            if path.is_file() and path.suffix.lower() in extension_set
        ]
        if self.config.max_videos is not None:
            videos = videos[: int(self.config.max_videos)]
        return videos

    def build_output_dirs(self) -> None:
        if self.config.save_all_detected_classes:
            for label in self.class_names:
                ensure_dir(self.config.output_dir / label / "images")
                ensure_dir(self.config.output_dir / label / "labels")
        else:
            ensure_dir(self.config.output_dir / self.config.positive_label / "images")
            ensure_dir(self.config.output_dir / self.config.positive_label / "labels")

    def get_output_dirs(self, label: str) -> tuple[Path, Path]:
        return (
            self.config.output_dir / label / "images",
            self.config.output_dir / label / "labels",
        )

    def draw_detections(self, frame: Any, detections: List[Dict[str, Any]]) -> Any:
        rendered = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text_origin = (x1, max(20, y1 - 8))
            cv2.putText(rendered, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        return rendered

    def write_label_file(self, target_path: Path, detections: List[Dict[str, Any]], frame_width: int, frame_height: int) -> None:
        ensure_dir(target_path.parent)
        lines: List[str] = []
        for det in detections:
            x_center, y_center, width, height = xyxy_to_yolo(det["bbox"], frame_width, frame_height)
            class_id = det["class_id"]
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        target_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def process_video(self, video_path: Path) -> None:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            self.logger.error(f"Failed to open video: {video_path}")
            return

        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or math.isnan(fps):
            fps = 25.0
        stride = max(1, int(round(fps / self.config.sample_fps)))
        self.logger.info(f"[VIDEO] {video_path.name} native_fps={fps:.2f} sample_fps={self.config.sample_fps} stride={stride}")

        frame_idx = 0
        sampled_frames = 0

        try:
            while True:
                has_frame, frame = capture.read()
                if not has_frame:
                    break

                if frame_idx % stride != 0:
                    frame_idx += 1
                    continue

                sampled_frames += 1
                if self.config.max_frames_per_video is not None and sampled_frames > int(self.config.max_frames_per_video):
                    break

                self.process_frame(video_path, frame, frame_idx, fps)
                frame_idx += 1
        finally:
            capture.release()

        self.run_stats["videos_processed"] += 1

    def process_frame(self, video_path: Path, frame: Any, frame_idx: int, fps: float) -> None:
        frame_started = time.perf_counter()
        inference_started = 0.0
        timestamp_sec = frame_idx / fps
        start_ram_mb = self.process.memory_info().rss / (1024 * 1024)
        monitor = RamMonitor(self.process, self.config.ram_sample_interval_sec)
        monitor.start()

        detections_by_label: Dict[str, List[Dict[str, Any]]] = {}
        detections_total = 0
        inference_duration_ms = 0.0
        status = "ok"

        try:
            inference_started = time.perf_counter()
            results = self.model.predict(
                source=frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.imgsz,
                device=self.config.device,
                verbose=False,
            )
            inference_duration_ms = (time.perf_counter() - inference_started) * 1000

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()
                detections_total = len(xyxy_list)

                for xyxy, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
                    cls_int = int(cls_idx)
                    label = self.class_names[cls_int] if 0 <= cls_int < len(self.class_names) else f"class_{cls_int}"
                    if float(conf) < self.config.confidence_threshold:
                        continue
                    if not self.config.save_all_detected_classes and label != self.config.positive_label:
                        continue

                    bbox = clamp_box(
                        xyxy[0] - self.config.bbox_padding_px,
                        xyxy[1] - self.config.bbox_padding_px,
                        xyxy[2] + self.config.bbox_padding_px,
                        xyxy[3] + self.config.bbox_padding_px,
                        frame.shape[1],
                        frame.shape[0],
                    )
                    detections_by_label.setdefault(label, []).append(
                        {
                            "bbox": bbox,
                            "confidence": float(conf),
                            "label": label,
                            "class_id": cls_int,
                        }
                    )

            saved_now = 0
            for label, detections in detections_by_label.items():
                video_stem = video_path.stem
                frame_base = f"{video_stem}_f{frame_idx:06d}_t{timestamp_sec:08.2f}"
                images_dir, labels_dir = self.get_output_dirs(label)
                ensure_dir(images_dir)
                ensure_dir(labels_dir)
                image_path = images_dir / f"{frame_base}.jpg"
                label_path = labels_dir / f"{frame_base}.txt"
                rendered_frame = self.draw_detections(frame, detections)
                cv2.imwrite(str(image_path), rendered_frame)
                self.write_label_file(label_path, detections, frame.shape[1], frame.shape[0])
                saved_now += len(detections)

            if self.config.positive_label in detections_by_label:
                self.run_stats["frames_with_positive_detections"] += 1
            if detections_by_label:
                self.run_stats["saved_frames"] += len(detections_by_label)
        except Exception as exc:
            status = f"error: {exc}"
            self.run_stats["frames_with_errors"] += 1
        finally:
            peak_ram_mb = monitor.stop()
            end_ram_mb = self.process.memory_info().rss / (1024 * 1024)
            frame_duration_ms = (time.perf_counter() - frame_started) * 1000
            self.run_stats["frames_sampled"] += 1
            self.run_stats["peak_ram_mb"] = max(self.run_stats["peak_ram_mb"], peak_ram_mb)
            self.logger.info(
                "[FRAME] "
                f"video={video_path.name} "
                f"frame={frame_idx} "
                f"t={timestamp_sec:.2f}s "
                f"infer_ms={inference_duration_ms:.1f} "
                f"total_ms={frame_duration_ms:.1f} "
                f"ram_start_mb={start_ram_mb:.1f} "
                f"ram_peak_mb={peak_ram_mb:.1f} "
                f"ram_end_mb={end_ram_mb:.1f} "
                f"detections={detections_total} "
                f"saved_labels={','.join(f'{label}:{len(items)}' for label, items in sorted(detections_by_label.items())) or 'none'} "
                f"status={status}"
            )

    def run(self) -> None:
        self.build_output_dirs()
        videos = self.discover_videos()
        if not videos:
            raise FileNotFoundError(f"No videos found in {self.config.input_dir}")

        self.logger.info(f"[RUN] videos_found={len(videos)} input_dir={self.config.input_dir}")
        for index, video_path in enumerate(videos, start=1):
            self.logger.info(f"[RUN] starting_video={index}/{len(videos)} name={video_path.name}")
            self.process_video(video_path)

        self.logger.info(
            "[SUMMARY] "
            f"videos_processed={self.run_stats['videos_processed']} "
            f"frames_sampled={self.run_stats['frames_sampled']} "
            f"frames_with_errors={self.run_stats['frames_with_errors']} "
            f"frames_with_positive_detections={self.run_stats['frames_with_positive_detections']} "
            f"saved_frames={self.run_stats['saved_frames']} "
            f"peak_ram_mb={self.run_stats['peak_ram_mb']:.1f}"
        )


def load_config(config_path: Path) -> PipelineConfig:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return PipelineConfig.from_dict(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local lifeline video mining pipeline with terminal monitoring.")
    parser.add_argument("--config", default="local_pipeline_config.json", help="Path to the JSON config file.")
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap on number of videos to process.")
    parser.add_argument("--max-frames-per-video", type=int, default=None, help="Optional cap on sampled frames per video.")
    parser.add_argument("--sample-fps", type=float, default=None, help="Override the sampling FPS in config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)

    if args.max_videos is not None:
        config.max_videos = args.max_videos
    if args.max_frames_per_video is not None:
        config.max_frames_per_video = args.max_frames_per_video
    if args.sample_fps is not None:
        config.sample_fps = args.sample_fps

    pipeline = VideoMiningPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
