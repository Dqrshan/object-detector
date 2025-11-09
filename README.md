## Object Detector (YOLO + OpenVINO)

Lightweight example application that uses Ultralytics YOLO with OpenVINO-backed models to run real-time object detection from a webcam. The repository includes both native PyTorch/Ultralytics weights and exported OpenVINO models for higher inference throughput on Intel hardware.

### Repository structure

- `main.py` — example webcam detection loop using the Ultralytics `YOLO` API and an OpenVINO model folder.
- `requirements.txt` — Python dependencies used by the project.
- `yolov8m.pt`, `yolov9c.pt` — included model weight files (PyTorch/Ultralytics format).
- `yolov8m_openvino_model/` and `yolov9c_openvino_model/` — exported OpenVINO model directories (XML/weights + metadata).

### Features

- Real-time webcam object detection with live annotated frames.
- Uses Ultralytics `YOLO` class which can load an OpenVINO-exported model folder for faster inference on Intel platforms.
- Simple FPS overlay and configurable confidence threshold.

## Quick Setup

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Running the demo

Run the webcam demo in `main.py`:

```bash
python main.py
```

By default the script loads the OpenVINO-exported model folder `yolov9c_openvino_model/` (see the top of `main.py`). To switch to a different model, edit the `YOLO(...)` constructor argument. Example options:

- `YOLO("yolov9c_openvino_model/")` — use included YOLOv9 OpenVINO model (balance of speed/accuracy)
- `YOLO("yolov8m_openvino_model/")` — higher FPS, slightly different precision (if provided)
- `YOLO("yolov8m.pt")` or `YOLO("yolov9c.pt")` — use the Ultralytics / PyTorch checkpoint directly (may use GPU if available)

Controls:

- Press Esc to exit the window.

## Configuration options (in `main.py`)

- `imgsz` — inference image size passed to the model predict method (example uses 640).
- `conf` — confidence threshold (example uses `0.35`).
- Camera parameters are set via OpenCV `VideoCapture` properties in the script.

## Notes about OpenVINO and performance

- The OpenVINO model folders in this repo contain an XML file and associated weights for faster CPU inference on Intel hardware.
- For optimal performance on Intel CPUs, ensure you have the OpenVINO runtime installed (see Intel OpenVINO docs) or use `intel-extension-for-pytorch` and the appropriate builds of `torch` for your platform.
- If you rely on a GPU or CUDA, load the `.pt` checkpoint and ensure CUDA-enabled `torch` is installed.

## Troubleshooting

- Black screen / no frames: ensure your camera is accessible and not used by another application. Try `ls /dev/video*` and/or test with `ffmpeg` or `guvcview`.
- Model load errors: confirm the path passed to `YOLO(...)` points to either a supported Ultralytics checkpoint (`.pt`) or an exported OpenVINO model directory (containing `*.xml`).
- Slow FPS: try the OpenVINO model folder for CPU acceleration, reduce `imgsz`, or use a smaller model variant.

## Extending

- To use a video file instead of the camera, replace `cv2.VideoCapture(0)` with `cv2.VideoCapture("/path/to/video.mp4")` and adjust window/display behavior.
- Add command-line flags (argparse) to toggle model path, confidence, image size, and source.
- Export other Ultralytics models to OpenVINO format if you need different accuracy/speed trade-offs.
