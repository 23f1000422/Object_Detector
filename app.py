"""Gradio web application for lightweight CPU-optimized YOLO object detection."""

from __future__ import annotations

import csv
import html
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from detector import YOLODetector

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
CSV_LOG_PATH = OUTPUTS_DIR / "detections_log.csv"
CSV_HEADERS = ["timestamp", "class_name", "confidence", "source", "model"]

_csv_lock = threading.Lock()
detector = YOLODetector(models_dir=MODELS_DIR, outputs_dir=OUTPUTS_DIR)
# Preload default model at startup so first inference is instantaneous.
detector.load_model(detector.DEFAULT_MODEL_NAME)


def ensure_csv_log() -> Path:
    """Create the CSV detection log with headers if it does not already exist."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with _csv_lock:
        if not CSV_LOG_PATH.exists() or CSV_LOG_PATH.stat().st_size == 0:
            with CSV_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADERS)
    return CSV_LOG_PATH


def append_detections_to_csv(
    detections: list[dict[str, Any]],
    source: str,
    model_name: str,
) -> Path:
    """Append detection records incrementally to outputs/detections_log.csv."""
    ensure_csv_log()
    if not detections:
        return CSV_LOG_PATH

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    rows = [
        [now_iso, det["class_name"], det["confidence"], source, model_name]
        for det in detections
    ]
    with _csv_lock:
        with CSV_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)
    return CSV_LOG_PATH


def clear_csv_log() -> tuple[str, str]:
    """Reset outputs/detections_log.csv to just its header row."""
    with _csv_lock:
        with CSV_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)
    return str(CSV_LOG_PATH), "Logged: 0"


def get_csv_row_count() -> int:
    """Count logged detection rows on disk without loading the full CSV into memory."""
    ensure_csv_log()
    with _csv_lock:
        with CSV_LOG_PATH.open("r", encoding="utf-8") as f:
            # Subtract 1 for the header line.
            return max(0, sum(1 for _ in f) - 1)


def parse_alert_classes(alert_text: str) -> set[str]:
    """Parse comma-separated target alert class names into lowercase strings."""
    if not alert_text:
        return set()
    return {item.strip().lower() for item in alert_text.split(",") if item.strip()}


def build_alert_banner(
    detections: list[dict[str, Any]],
    alert_text: str,
    source_label: str = "",
) -> str:
    """Build an HTML status/warning banner based on detected target alert classes."""
    targets = parse_alert_classes(alert_text)
    if not targets:
        return (
            '<div class="alert-banner alert-neutral">'
            "<strong>Alert Monitor:</strong> Idle"
            "</div>"
        )

    matched: dict[str, list[float]] = defaultdict(list)
    for det in detections:
        cls_lower = str(det["class_name"]).strip().lower()
        if cls_lower in targets:
            matched[det["class_name"]].append(float(det["confidence"]))

    if matched:
        summary_parts = [
            f"{html.escape(cls)} ({len(confs)}x, max {max(confs):.2f})"
            for cls, confs in sorted(matched.items())
        ]
        summary_str = " | ".join(summary_parts)
        src_prefix = f"[{html.escape(source_label)}] " if source_label else ""
        return (
            '<div class="alert-banner alert-triggered">'
            f'<span class="alert-icon">&#9888;</span> '
            f"<strong>ALERT {src_prefix}:</strong> {summary_str}"
            "</div>"
        )

    watched = ", ".join(html.escape(t) for t in sorted(targets))
    return (
        '<div class="alert-banner alert-clear">'
        f"<strong>Watching:</strong> {watched}"
        "</div>"
    )


def refresh_models(current_choice: str | None) -> tuple[Any, str]:
    """Rescan models/ folder and update the model dropdown choices."""
    models = detector.list_models()
    selected = current_choice if current_choice in models else models[0]
    detector.load_model(selected)
    return (
        gr.update(choices=models, value=selected),
        f"Model: `{selected}`",
    )


def on_model_change(model_name: str) -> str:
    """Switch the active YOLO model when the user changes the dropdown."""
    loaded = detector.load_model(model_name)
    return f"Model: `{loaded}`"


def detect_image(
    image_rgb: np.ndarray | None,
    model_name: str,
    conf: float,
    iou: float,
    alert_text: str,
) -> tuple[np.ndarray | None, pd.DataFrame, Any, str, Any, str]:
    """Run YOLO object detection on an uploaded image."""
    empty_df = pd.DataFrame(columns=["Class", "Confidence", "Box (x1, y1, x2, y2)"])
    if image_rgb is None:
        return (
            None,
            empty_df,
            gr.update(value=None, interactive=False),
            build_alert_banner([], alert_text, "Image"),
            str(ensure_csv_log()),
            f"Logged: {get_csv_row_count()}",
        )

    annotated_rgb, detections, saved_path = detector.predict_image(
        image_rgb,
        model_name=model_name,
        conf=conf,
        iou=iou,
        imgsz=640,
        save_output=True,
    )

    append_detections_to_csv(detections, source="image", model_name=model_name)

    rows = [
        {
            "Class": det["class_name"],
            "Confidence": round(det["confidence"], 3),
            "Box (x1, y1, x2, y2)": ", ".join(str(int(round(v))) for v in det["box"]),
        }
        for det in detections
    ]
    df = pd.DataFrame(rows, columns=["Class", "Confidence", "Box (x1, y1, x2, y2)"])
    banner_html = build_alert_banner(detections, alert_text, "Image")
    dl_update = (
        gr.update(value=str(saved_path), interactive=True)
        if saved_path
        else gr.update(value=None, interactive=False)
    )
    return (
        annotated_rgb,
        df,
        dl_update,
        banner_html,
        str(CSV_LOG_PATH),
        f"Logged: {get_csv_row_count()}",
    )


def detect_video(
    video_path: str | None,
    model_name: str,
    conf: float,
    iou: float,
    frame_skip: int,
    alert_text: str,
) -> tuple[str | None, Any, pd.DataFrame, str, str, Any, str]:
    """Run YOLO object detection on an uploaded MP4 video with frame skipping."""
    empty_df = pd.DataFrame(columns=["Class", "Detections", "Max Confidence", "Avg Confidence"])
    if not video_path:
        return (
            None,
            gr.update(value=None, interactive=False),
            empty_df,
            "Ready",
            build_alert_banner([], alert_text, "Video"),
            str(ensure_csv_log()),
            f"Logged: {get_csv_row_count()}",
        )

    t0 = time.perf_counter()
    out_path, detections, stats = detector.process_video(
        video_path=video_path,
        model_name=model_name,
        conf=conf,
        iou=iou,
        frame_skip=frame_skip,
        imgsz=480,
    )
    elapsed = time.perf_counter() - t0

    append_detections_to_csv(detections, source="video", model_name=model_name)

    grouped: dict[str, list[float]] = defaultdict(list)
    for det in detections:
        grouped[det["class_name"]].append(float(det["confidence"]))

    summary_rows = [
        {
            "Class": cls_name,
            "Detections": len(confs),
            "Max Confidence": round(max(confs), 3),
            "Avg Confidence": round(sum(confs) / len(confs), 3),
        }
        for cls_name, confs in sorted(grouped.items(), key=lambda kv: -len(kv[1]))
    ]
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Class", "Detections", "Max Confidence", "Avg Confidence"],
    )

    stats_md = (
        f"Frames: **{stats['total_frames']}** (inferred: **{stats['inferred_frames']}**, skip: **{stats['frame_skip']}**) | **{elapsed:.1f}s**"
    )
    banner_html = build_alert_banner(detections, alert_text, "Video")

    return (
        str(out_path),
        gr.update(value=str(out_path), interactive=True),
        summary_df,
        stats_md,
        banner_html,
        str(CSV_LOG_PATH),
        f"Logged: {get_csv_row_count()}",
    )


def re_detect_image_on_slider(
    image_rgb: np.ndarray | None,
    model_name: str,
    conf: float,
    iou: float,
    alert_text: str,
) -> tuple[Any, ...]:
    """Re-run image detection when sliders move only if an image is already loaded."""
    if image_rgb is None:
        return tuple(gr.skip() for _ in range(6))
    return detect_image(image_rgb, model_name, conf, iou, alert_text)


def detect_webcam(
    frame_rgb: np.ndarray | None,
    model_name: str,
    conf: float,
    iou: float,
    alert_text: str,
    fps_state: dict[str, float] | None,
) -> tuple[np.ndarray | None, str, str, Any, Any, dict[str, float]]:
    """Run real-time YOLO detection on webcam frames with an FPS overlay."""
    state = (
        dict(fps_state)
        if fps_state
        else {"last_ts": 0.0, "ema_fps": 0.0, "last_csv_ts": 0.0}
    )
    if frame_rgb is None:
        return (
            None,
            "**FPS:** `--`",
            build_alert_banner([], alert_text, "Webcam"),
            gr.skip(),
            gr.skip(),
            state,
        )

    t_start = time.perf_counter()
    # Use 640px input size for sharper detection on held objects.
    annotated_rgb, detections, _ = detector.predict_image(
        frame_rgb,
        model_name=model_name,
        conf=conf,
        iou=iou,
        imgsz=640,
        save_output=False,
    )
    infer_ms = (time.perf_counter() - t_start) * 1000.0

    now = time.perf_counter()
    dt = now - state.get("last_ts", 0.0) if state.get("last_ts", 0.0) > 0 else 0.0
    inst_fps = (1.0 / dt) if dt > 0 else (1000.0 / max(infer_ms, 1.0))
    prev_ema = state.get("ema_fps", 0.0)
    ema_fps = inst_fps if prev_ema <= 0 else (0.75 * prev_ema + 0.25 * inst_fps)
    state["last_ts"] = now
    state["ema_fps"] = ema_fps

    # Draw crisp FPS & inference latency pill on the annotated frame.
    fps_label = f"FPS: {ema_fps:.1f} | {infer_ms:.0f} ms"
    cv2.rectangle(annotated_rgb, (10, 10), (265, 44), (15, 23, 42), -1)
    cv2.putText(
        annotated_rgb,
        fps_label,
        (18, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (74, 222, 128),
        2,
        cv2.LINE_AA,
    )

    csv_update: Any = gr.skip()
    count_update: Any = gr.skip()
    if detections:
        append_detections_to_csv(detections, source="webcam", model_name=model_name)
        if (now - state.get("last_csv_ts", 0.0)) >= 2.0:
            state["last_csv_ts"] = now
            csv_update = str(CSV_LOG_PATH)
            count_update = f"Logged: {get_csv_row_count()}"

    banner_html = build_alert_banner(detections, alert_text, "Webcam")
    if detections:
        det_summary = ", ".join(
            f"{d['class_name']} ({d['confidence']:.2f})" for d in detections[:6]
        )
    else:
        det_summary = "None"
    fps_md = f"**FPS:** `{ema_fps:.1f}` | **Time:** `{infer_ms:.0f} ms` | **Objects:** {det_summary}"

    return annotated_rgb, fps_md, banner_html, csv_update, count_update, state


def stop_webcam(alert_text: str):
    """Stop streaming and remount the webcam widget so the hardware camera turns off."""
    fresh_state = {"last_ts": 0.0, "ema_fps": 0.0, "last_csv_ts": 0.0}
    banner_html = build_alert_banner([], alert_text, "Webcam")
    yield (
        gr.update(visible=False),
        None,
        "**FPS:** `--`",
        banner_html,
        fresh_state,
    )
    time.sleep(0.05)
    yield (
        gr.update(visible=True),
        None,
        "**FPS:** `--`",
        banner_html,
        fresh_state,
    )


CUSTOM_CSS = """
.gradio-container {
    max-width: 1220px !important;
    margin: 0 auto !important;
    padding: 18px 24px !important;
}
.aligned-row {
    align-items: flex-end !important;
    gap: 12px !important;
}
.alert-banner {
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 0.96rem;
    margin: 6px 0 10px 0;
    border: 1px solid transparent;
}
.alert-neutral, .alert-neutral * {
    background: #1e293b;
    color: #e2e8f0 !important;
    border-color: #475569;
}
.alert-neutral code {
    background: #334155;
    padding: 1px 5px;
    border-radius: 4px;
}
.alert-clear, .alert-clear * {
    background: #064e3b;
    color: #ecfdf5 !important;
    border-color: #10b981;
}
.alert-triggered, .alert-triggered * {
    background: #7f1d1d;
    color: #fef2f2 !important;
    border-color: #ef4444;
}
.alert-triggered {
    border: 2px solid #ef4444;
    box-shadow: 0 0 12px rgba(239, 68, 68, 0.45);
    animation: alertPulse 1.3s ease-in-out infinite;
}
.alert-icon {
    font-size: 1.2rem;
    margin-right: 4px;
}
@keyframes alertPulse {
    0%, 100% { box-shadow: 0 0 8px rgba(239, 68, 68, 0.3); }
    50% { box-shadow: 0 0 18px rgba(239, 68, 68, 0.7); }
}
"""

WEBCAM_CONTROL_JS = """
() => {
    const setButtonTextPreserveSvg = (btn, newText) => {
        const walker = document.createTreeWalker(btn, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
            if (node.textContent && node.textContent.trim().length > 0) {
                node.textContent = " " + newText;
                return;
            }
        }
    };

    const relabelCaptureButtons = (container) => {
        const btns = container.querySelectorAll("button.capture-button");
        for (const btn of btns) {
            const txt = (btn.textContent || "").trim().toLowerCase();
            if (txt.includes("record")) {
                setButtonTextPreserveSvg(btn, "Start Detection");
                btn.dataset.yoloRole = "start";
            } else if (txt.includes("stop")) {
                setButtonTextPreserveSvg(btn, "Stop Camera");
                btn.dataset.yoloRole = "stop";
            } else if (txt.includes("waiting")) {
                setButtonTextPreserveSvg(btn, "Starting...");
                btn.dataset.yoloRole = "waiting";
            }
        }
    };

    const releaseCameraHardware = () => {
        const container = document.getElementById("webcam-stream-input");
        const video = container?.querySelector('video[data-testid="webcam-video"]');
        if (video && video.srcObject) {
            const tracks = video.srcObject.getTracks ? video.srcObject.getTracks() : [];
            tracks.forEach((t) => t.stop());
            video.srcObject = null;
            delete video.dataset.yoloAutoStarted;
        }
    };

    if (!window.__yoloWebcamListenersAttached) {
        window.__yoloWebcamListenersAttached = true;
        document.addEventListener(
            "click",
            (ev) => {
                const target = ev.target instanceof Element ? ev.target : null;
                if (!target) return;

                const stopBtn = target.closest("#stop-webcam-btn");
                if (stopBtn) {
                    const container = document.getElementById("webcam-stream-input");
                    const capBtn = container?.querySelector("button.capture-button");
                    if (
                        capBtn &&
                        (capBtn.dataset.yoloRole === "stop" || capBtn.dataset.yoloRole === "waiting")
                    ) {
                        capBtn.dataset.yoloInternalStop = "1";
                        capBtn.click();
                    }
                    releaseCameraHardware();
                    return;
                }

                const capBtn = target.closest("#webcam-stream-input button.capture-button");
                if (capBtn) {
                    if (capBtn.dataset.yoloInternalStop === "1") {
                        delete capBtn.dataset.yoloInternalStop;
                        return;
                    }
                    if (
                        capBtn.dataset.yoloRole === "stop" ||
                        capBtn.dataset.yoloRole === "waiting"
                    ) {
                        setTimeout(() => {
                            releaseCameraHardware();
                            document.getElementById("stop-webcam-btn")?.click();
                        }, 30);
                    }
                }
            },
            true
        );
    }

    const syncWebcam = () => {
        const container = document.getElementById("webcam-stream-input");
        if (!container) return;
        relabelCaptureButtons(container);

        const video = container.querySelector('video[data-testid="webcam-video"]');
        if (!video) return;
        if (!video.srcObject) {
            delete video.dataset.yoloAutoStarted;
            return;
        }
        if (video.dataset.yoloAutoStarted === "1" || video.readyState < 2) {
            return;
        }

        const startBtn = Array.from(container.querySelectorAll("button.capture-button")).find(
            (b) => b.dataset.yoloRole === "start"
        );
        if (startBtn) {
            video.dataset.yoloAutoStarted = "1";
            startBtn.click();
        }
    };

    const observer = new MutationObserver(() => syncWebcam());
    observer.observe(document.body, { childList: true, subtree: true });
    setInterval(syncWebcam, 300);
}
"""


def create_app() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    ensure_csv_log()
    available_models = detector.list_models()
    default_model = available_models[0]

    with gr.Blocks(title="Object Detector", analytics_enabled=False) as demo:
        gr.Markdown("# Object Detector")

        # Global Model & Threshold Controls
        with gr.Row(elem_classes=["aligned-row"]):
            with gr.Column(scale=3):
                model_dropdown = gr.Dropdown(
                    choices=available_models,
                    value=default_model,
                    label="Model",
                    interactive=True,
                )
            with gr.Column(scale=1, min_width=120):
                refresh_btn = gr.Button("Refresh", variant="secondary")
            with gr.Column(scale=2):
                conf_slider = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=0.40,
                    step=0.05,
                    label="Confidence",
                )
            with gr.Column(scale=2):
                iou_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.95,
                    value=0.45,
                    step=0.05,
                    label="IoU",
                )

        # Global Alert & CSV Logging Controls
        with gr.Row(elem_classes=["aligned-row"]):
            with gr.Column(scale=4):
                alert_classes_input = gr.Textbox(
                    label="Alert Classes",
                    placeholder="bottle, laptop, bag",
                    value="",
                )
            with gr.Column(scale=2, min_width=170):
                csv_download_btn = gr.DownloadButton(
                    label="Download CSV",
                    value=str(CSV_LOG_PATH),
                    variant="secondary",
                )
            with gr.Column(scale=1, min_width=120):
                clear_log_btn = gr.Button("Clear Log", variant="stop")

        with gr.Row():
            model_status = gr.Markdown(f"Model: `{default_model}`")
            csv_status = gr.Markdown(f"Logged: {get_csv_row_count()}")

        alert_banner = gr.HTML(
            value=build_alert_banner([], ""),
            label="Alert Status",
        )

        # Three Input Tabs
        with gr.Tabs():
            with gr.Tab("Image"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        img_input = gr.Image(
                            type="numpy",
                            sources=["upload", "clipboard"],
                            label="Input",
                            height=380,
                        )
                        img_detect_btn = gr.Button("Detect", variant="primary")
                    with gr.Column(scale=1):
                        img_output = gr.Image(
                            type="numpy",
                            label="Output",
                            buttons=["download", "fullscreen"],
                            height=380,
                        )
                        img_download_btn = gr.DownloadButton(
                            label="Download Image",
                            value=None,
                            interactive=False,
                        )
                img_table = gr.Dataframe(
                    headers=["Class", "Confidence", "Box (x1, y1, x2, y2)"],
                    datatype=["str", "number", "str"],
                    label="Detections",
                    interactive=False,
                )

            with gr.Tab("Video"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        vid_input = gr.Video(
                            sources=["upload"],
                            label="Input (.mp4)",
                            height=380,
                        )
                        vid_skip_slider = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=3,
                            step=1,
                            label="Frame Skip",
                        )
                        vid_detect_btn = gr.Button("Process Video", variant="primary")
                    with gr.Column(scale=1):
                        vid_output = gr.Video(
                            label="Output",
                            height=380,
                        )
                        vid_download_btn = gr.DownloadButton(
                            label="Download Video",
                            value=None,
                            interactive=False,
                        )
                        vid_stats_md = gr.Markdown("Ready")
                vid_table = gr.Dataframe(
                    headers=["Class", "Detections", "Max Confidence", "Avg Confidence"],
                    datatype=["str", "number", "number", "number"],
                    label="Summary",
                    interactive=False,
                )

            with gr.Tab("Live Webcam"):
                with gr.Row(equal_height=True):
                    webcam_input = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Camera",
                        elem_id="webcam-stream-input",
                        height=380,
                    )
                    webcam_output = gr.Image(
                        type="numpy",
                        label="Live Output",
                        interactive=False,
                        buttons=["fullscreen"],
                        height=380,
                    )
                with gr.Row():
                    with gr.Column(scale=3):
                        webcam_fps_md = gr.Markdown("**FPS:** `--`")
                    with gr.Column(scale=1, min_width=180):
                        stop_webcam_btn = gr.Button(
                            "Stop Camera",
                            variant="stop",
                            elem_id="stop-webcam-btn",
                        )
                fps_state = gr.State({"last_ts": 0.0, "ema_fps": 0.0, "last_csv_ts": 0.0})

        # Event Wiring
        refresh_btn.click(
            fn=refresh_models,
            inputs=[model_dropdown],
            outputs=[model_dropdown, model_status],
        )
        model_dropdown.change(
            fn=on_model_change,
            inputs=[model_dropdown],
            outputs=[model_status],
        )
        clear_log_btn.click(
            fn=clear_csv_log,
            inputs=None,
            outputs=[csv_download_btn, csv_status],
        )

        # Image tab events (auto-run on upload + manual button + slider adjustment)
        img_detect_inputs = [
            img_input,
            model_dropdown,
            conf_slider,
            iou_slider,
            alert_classes_input,
        ]
        img_detect_outputs = [
            img_output,
            img_table,
            img_download_btn,
            alert_banner,
            csv_download_btn,
            csv_status,
        ]
        img_detect_btn.click(fn=detect_image, inputs=img_detect_inputs, outputs=img_detect_outputs)
        img_input.upload(fn=detect_image, inputs=img_detect_inputs, outputs=img_detect_outputs)
        conf_slider.release(fn=re_detect_image_on_slider, inputs=img_detect_inputs, outputs=img_detect_outputs)
        iou_slider.release(fn=re_detect_image_on_slider, inputs=img_detect_inputs, outputs=img_detect_outputs)

        # Video tab events
        vid_detect_btn.click(
            fn=detect_video,
            inputs=[
                vid_input,
                model_dropdown,
                conf_slider,
                iou_slider,
                vid_skip_slider,
                alert_classes_input,
            ],
            outputs=[
                vid_output,
                vid_download_btn,
                vid_table,
                vid_stats_md,
                alert_banner,
                csv_download_btn,
                csv_status,
            ],
        )

        # Webcam streaming event
        webcam_stream_dep = webcam_input.stream(
            fn=detect_webcam,
            inputs=[
                webcam_input,
                model_dropdown,
                conf_slider,
                iou_slider,
                alert_classes_input,
                fps_state,
            ],
            outputs=[
                webcam_output,
                webcam_fps_md,
                alert_banner,
                csv_download_btn,
                csv_status,
                fps_state,
            ],
            stream_every=0.2,
            show_progress="hidden",
            time_limit=3600,
        )
        stop_webcam_btn.click(
            fn=stop_webcam,
            inputs=[alert_classes_input],
            outputs=[
                webcam_input,
                webcam_output,
                webcam_fps_md,
                alert_banner,
                fps_state,
            ],
            cancels=[webcam_stream_dep],
        )

    return demo


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        js=WEBCAM_CONTROL_JS,
        allowed_paths=[str(OUTPUTS_DIR)],
        inbrowser=False,
    )
