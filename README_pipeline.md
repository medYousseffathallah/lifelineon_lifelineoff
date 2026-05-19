# Lifeline Video Mining Pipeline

This pipeline runs the trained YOLO lifeline detector over local videos, saves only `lifelineon` full-frame samples, and prints timing plus RAM metrics directly in the terminal during execution.

## Output Structure

- `pipeline_output/lifelineon/images/`
- `pipeline_output/lifelineon/labels/`

## Monitoring

Each sampled frame prints one terminal line with:

- source video name
- frame index
- video timestamp in seconds
- inference duration in milliseconds
- total frame duration in milliseconds
- RAM at frame start, frame end, and peak RAM during processing
- total detections and how many `lifelineon` frames were saved
- frame status

The script does not write monitoring CSV or log files anymore.

## Saved Annotation Format

- Each saved image is a full frame with the detected `lifelineon` box drawn on it.
- Each matching label file is a YOLO `.txt` annotation file with the same basename.
- Only `lifelineon` detections are saved.

## Local Run

Use the default local config:

```bash
python video_mining_pipeline.py --config local_pipeline_config.json
```

Run a smaller validation batch first:

```bash
python video_mining_pipeline.py --config local_pipeline_config.json --max-videos 2 --max-frames-per-video 8 --sample-fps 1
```

## Notes

- The default config is positive-mining oriented: it saves only `lifelineon`.
- The script is configured for local Windows paths under `datacollected`.
- `ultralytics`, `opencv-python`, and `psutil` must be available in the local Python environment.
