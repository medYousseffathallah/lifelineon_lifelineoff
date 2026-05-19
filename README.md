# Lifeline On / Lifeline Off

This repository contains the local video-mining pipeline and supporting artifacts used to mine `lifelineon` and `lifelineoff` detections from truck-covering videos.

## What Is Included

- `video_mining_pipeline.py`: main pipeline script for frame sampling, YOLO inference, terminal monitoring, and export.
- `local_pipeline_config.json`: default local configuration for running on the full video source folder.
- `selected63_config.json`: configuration used for the filtered 63-video subset run.
- `README_pipeline.md`: focused usage notes for the pipeline.
- `lifeline_final_report/`: model artifacts, metrics, plots, and deployment summary.

## What Is Excluded

Generated runtime data is intentionally ignored to keep the repository lightweight:

- `pipeline_output/`
- `pipeline_output_selected63/`
- `selected_63_originals/`

## Pipeline Behavior

The pipeline:

- reads local videos from a configured folder
- samples frames at a configurable FPS
- runs YOLO detection using the trained lifeline model
- saves full-frame images with drawn detections
- writes matching YOLO annotation files
- prints per-frame timing and RAM usage directly in the terminal

The model loader tries the `.pt` checkpoint first and falls back to the `.onnx` export when needed for local compatibility.

## Local Usage

```bash
python video_mining_pipeline.py --config local_pipeline_config.json
```

Small validation run:

```bash
python video_mining_pipeline.py --config local_pipeline_config.json --max-videos 2 --max-frames-per-video 8 --sample-fps 1
```

## Notes

- The default workflow is oriented toward `lifelineon` positive mining.
- Debug mode can be enabled in config with `save_all_detected_classes`.
- The project targets local Windows execution with `ultralytics`, `opencv-python`, and `psutil`.
