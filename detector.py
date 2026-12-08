"""Modular YOLO object detection wrapper optimized for CPU-only inference."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent / ".ultralytics"),
)

from ultralytics import YOLO, YOLOWorld

logger = logging.getLogger(__name__)

# Limit PyTorch CPU intra-op threads to prevent thread oversubscription on laptops.
_CPU_THREADS = max(1, min(4, os.cpu_count() or 2))
torch.set_num_threads(_CPU_THREADS)


class YOLODetector:
    """Thread-safe, memory-conscious wrapper around Ultralytics YOLO models."""

    DEFAULT_MODEL_NAME = "yolo_objects.pt"
    EVERYDAY_CLASSES = [
        "person", "bus", "car", "motorcycle", "bicycle", "truck",
        "pen", "bottle", "glasses", "laptop", "monitor",
        "keyboard", "mouse", "bag", "backpack", "cell phone", "book",
        "cup", "watch", "headphones", "chair", "table", "umbrella", "clock", "camera",
    ]

    def __init__(
        self,
        models_dir: str | Path = "models",
        outputs_dir: str | Path = "outputs",
    ) -> None:
        self.models_dir = Path(models_dir).resolve()
        self.outputs_dir = Path(outputs_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._model: YOLO | None = None
        self._current_model_name: str | None = None

        self.ensure_default_model()

    @property
    def current_model_name(self) -> str | None:
        return self._current_model_name

    def _build_default_model(self, target: Path) -> Path:
        """Build the standalone everyday-objects YOLO model into models/yolo_objects.pt."""
        base_weights = "yolov8s-worldv2.pt"
        cwd_candidate = Path.cwd() / base_weights
        world_model = YOLOWorld(base_weights)
        world_model.set_classes(self.EVERYDAY_CLASSES)
        world_model.save(str(target))
        del world_model
        if cwd_candidate.exists():
            cwd_candidate.unlink(missing_ok=True)
        gc.collect()
        if not target.exists():
            raise FileNotFoundError(f"Could not create default model at {target}")
        return target

    def ensure_default_model(self) -> Path:
        """Ensure the default yolo_objects.pt weights exist inside models/."""
        target = self.models_dir / self.DEFAULT_MODEL_NAME
        if target.exists() and target.stat().st_size > 0:
            return target

        with self._lock:
            if target.exists() and target.stat().st_size > 0:
                return target
            return self._build_default_model(target)

    def list_models(self) -> list[str]:
        """Scan models/ for .pt weight files, placing yolo11n.pt first."""
        if not self.models_dir.exists():
            self.models_dir.mkdir(parents=True, exist_ok=True)

        pt_files = sorted(
            p.name for p in self.models_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pt"
        )
        if not pt_files:
            self.ensure_default_model()
            pt_files = [self.DEFAULT_MODEL_NAME]
        elif self.DEFAULT_MODEL_NAME in pt_files:
            pt_files.remove(self.DEFAULT_MODEL_NAME)
            pt_files.insert(0, self.DEFAULT_MODEL_NAME)
        return pt_files

    def _load_model_unlocked(self, model_name: str | None = None) -> str:
        """Load the requested .pt model without acquiring self._lock (caller must hold it)."""
        target_name = model_name or self.DEFAULT_MODEL_NAME
        if self._current_model_name == target_name and self._model is not None:
            return target_name

        model_path = self.models_dir / target_name
        if not model_path.exists():
            if target_name == self.DEFAULT_MODEL_NAME:
                self._build_default_model(model_path)
            else:
                raise FileNotFoundError(
                    f"Model '{target_name}' was not found in {self.models_dir}"
                )

        # Release previous model before loading a new one to keep RAM low.
        if self._model is not None:
            del self._model
            self._model = None
            self._current_model_name = None
            gc.collect()

        self._model = YOLO(str(model_path))
        self._current_model_name = target_name
        logger.info("Loaded YOLO model: %s", model_path)
        return target_name

    def load_model(self, model_name: str | None = None) -> str:
        """Load the requested .pt model from models/, releasing any prior model first."""
        with self._lock:
            return self._load_model_unlocked(model_name)

    @staticmethod
    def _extract_detections(result: Any) -> list[dict[str, Any]]:
        """Extract normalized detection records from a single Ultralytics Result."""
        detections: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        names = result.names or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for box, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
            class_id = int(cls_idx)
            class_name = str(names.get(class_id, f"class_{class_id}"))
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(float(conf), 4),
                    "box": [round(float(v), 1) for v in box],
                }
            )
        return detections

    @staticmethod
    def _draw_cached_boxes(
        frame_bgr: np.ndarray, detections: list[dict[str, Any]]
    ) -> np.ndarray:
        """Draw previously detected bounding boxes onto a skipped video frame."""
        if not detections:
            return frame_bgr

        annotated = frame_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 215, 255), 2)
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            y_top = max(0, y1 - th - baseline - 6)
            cv2.rectangle(
                annotated, (x1, y_top), (x1 + tw + 6, y_top + th + baseline + 6), (0, 215, 255), -1
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 3, y_top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def predict_frame_bgr(
        self,
        frame_bgr: np.ndarray,
        model_name: str | None = None,
        conf: float = 0.40,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run YOLO prediction on a BGR image and return (annotated_bgr, detections)."""
        with self._lock:
            self._load_model_unlocked(model_name)

            with torch.inference_mode():
                results = self._model.predict(
                    source=frame_bgr,
                    conf=float(conf),
                    iou=float(iou),
                    imgsz=int(imgsz),
                    device="cpu",
                    verbose=False,
                )

        result = results[0]
        annotated_bgr = result.plot()
        detections = self._extract_detections(result)
        return annotated_bgr, detections

    def predict_image(
        self,
        image_rgb: np.ndarray,
        model_name: str | None = None,
        conf: float = 0.40,
        iou: float = 0.45,
        imgsz: int = 640,
        save_output: bool = True,
    ) -> tuple[np.ndarray, list[dict[str, Any]], Path | None]:
        """Run prediction on an RGB image (Gradio format) and optionally save to outputs/."""
        frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        annotated_bgr, detections = self.predict_frame_bgr(
            frame_bgr,
            model_name=model_name,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        saved_path: Path | None = None
        if save_output:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            saved_path = self.outputs_dir / f"image_{stamp}.png"
            cv2.imwrite(str(saved_path), annotated_bgr)

        return annotated_rgb, detections, saved_path

    @staticmethod
    def _transcode_to_h264(raw_path: Path, final_path: Path) -> Path:
        """Transcode mp4v video to browser-compatible H.264 if ffmpeg is available."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return raw_path

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=300,
            )
            if proc.returncode == 0 and final_path.exists() and final_path.stat().st_size > 0:
                raw_path.unlink(missing_ok=True)
                return final_path
        except Exception:
            logger.debug("ffmpeg transcode failed; keeping raw mp4v output.", exc_info=True)
        return raw_path

    def process_video(
        self,
        video_path: str | Path,
        model_name: str | None = None,
        conf: float = 0.40,
        iou: float = 0.45,
        frame_skip: int = 3,
        imgsz: int = 480,
    ) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
        """Process a video file efficiently with frame-skipping and strict capture cleanup."""
        src_path = Path(video_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Input video not found: {src_path}")

        frame_skip = max(1, int(frame_skip))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        raw_out_path = self.outputs_dir / f"video_raw_{stamp}.mp4"
        final_out_path = self.outputs_dir / f"video_{stamp}.mp4"

        cap: cv2.VideoCapture | None = None
        writer: cv2.VideoWriter | None = None
        all_detections: list[dict[str, Any]] = []
        last_detections: list[dict[str, Any]] = []
        total_frames = 0
        inferred_frames = 0

        try:
            cap = cv2.VideoCapture(str(src_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file: {src_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 120:
                fps = 24.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                raise RuntimeError("Invalid video dimensions.")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not initialize output video writer.")

            while True:
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break

                if total_frames % frame_skip == 0:
                    annotated_bgr, detections = self.predict_frame_bgr(
                        frame_bgr,
                        model_name=model_name,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                    )
                    last_detections = detections
                    all_detections.extend(detections)
                    inferred_frames += 1
                else:
                    annotated_bgr = self._draw_cached_boxes(frame_bgr, last_detections)

                writer.write(annotated_bgr)
                total_frames += 1
                del frame_bgr
                del annotated_bgr
        finally:
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()
            gc.collect()

        out_path = self._transcode_to_h264(raw_out_path, final_out_path)
        if out_path == raw_out_path and raw_out_path.exists():
            raw_out_path.rename(final_out_path)
            out_path = final_out_path

        stats = {
            "total_frames": total_frames,
            "inferred_frames": inferred_frames,
            "frame_skip": frame_skip,
            "fps": round(float(fps), 2),
        }
        return out_path, all_detections, stats
