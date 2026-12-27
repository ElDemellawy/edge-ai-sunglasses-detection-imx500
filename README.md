# Sunglasses Detection on the Sony IMX500

An end-to-end **edge AI** pipeline that detects whether a person is wearing sunglasses. A YOLO model is trained on a custom dataset, quantized to **INT8**, and runs **directly on the Sony IMX500 Intelligent Vision Sensor** attached to a Raspberry Pi. Inference happens on the sensor itself, which keeps latency low, saves power, and means raw images never leave the camera.

```
 polygon labels ─► bounding boxes ─► train/val split ─► YOLO11n training ─► INT8 IMX export ─► network.rpk ─► real-time inference on IMX500
```

## Classes

| ID | Label |
|---|---|
| 0 | `sunglasses` |
| 1 | `without_sunglasses` |

## Repository structure

```
data_preparation/
  poly_to_bbox.py            Convert polygon annotations to YOLO bounding boxes
  prepare_training_data.py   Split the dataset into train/val and generate the YOLO YAML
  yolo_config.yaml           YOLO dataset configuration
training/
  train.py                   Train YOLO11n (100 epochs, 512 px, batch 2)
export/
  yolo_export.py             Train / validate / export (ONNX or IMX, optional INT8)
deployment/
  network.rpk                Packaged model, ready to run on the IMX500
  labels.txt                 Class labels for the model
env/
  pyproject.toml, uv.lock    Python environment (uv)
docs/
  presentation.pptx          Project presentation
```

Datasets, training runs, and `.pt` weights are not included.

## Quick start: run the model

You need a Raspberry Pi with the Sony IMX500 AI Camera and `picamera2` installed (`sudo apt install imx500-all`).

```bash
python imx500_object_detection_demo.py \
  --model deployment/network.rpk \
  --labels deployment/labels.txt \
  --threshold 0.1 \
  --bbox-normalization \
  --bbox-order xy
```

`imx500_object_detection_demo.py` comes from the [picamera2 examples](https://github.com/raspberrypi/picamera2/tree/main/examples/imx500). You may need to tune the detection threshold for your lighting conditions.

## Reproduce the model

### 1. Environment

The project uses [uv](https://docs.astral.sh/uv/). It needs Python ≥ 3.10, PyTorch < 2.9, and Ultralytics ≥ 8.3.246.

```bash
cd env && uv sync && cd ..
```

### 2. Data preparation

Put your images and labels in `./my_training_data/` (with `images/`, `labels/`, and `classes.txt`), or change the paths at the bottom of `prepare_training_data.py`.

```bash
# polygon labels in ./labels → bounding boxes in ./labels_bbox
python data_preparation/poly_to_bbox.py

# 90 / 10 train/val split into ./data and generate yolo_config.yaml
python data_preparation/prepare_training_data.py
```

Result:

```
data/
  train/images  train/labels
  val/images    val/labels
```

### 3. Training

```bash
python training/train.py
```

Outputs go to `runs/detect/`, and the best checkpoint is `runs/detect/<run>/weights/best.pt`. Batch size and image size are kept small so training fits on a consumer GPU with limited memory.

### 4. Export to IMX500 (INT8)

```bash
python export/yolo_export.py \
  --init_model runs/detect/<run>/weights/best.pt \
  --export_format imx \
  --export_only \
  --int8_weights \
  --export_config data_preparation/yolo_config.yaml
```

This produces `packerOut.zip` and `labels.txt`. Package the result into `network.rpk` on the Raspberry Pi with the IMX500 tools:

```bash
imx500-package -i packerOut.zip -o out/
```

## Results and limitations

- The model runs in real time on the IMX500 sensor using the Picamera2 demo.
- **Class imbalance:** there are fewer `without_sunglasses` samples, so confidence is lower for that class. This became more visible after INT8 quantization, which is why the demo uses a low threshold.
- **Small calibration set:** INT8 calibration used only the validation images. A larger and more varied set would improve the accuracy of the quantized model.
- **Ideas for improvement:** more training data (especially for `without_sunglasses`), data augmentation, other model architectures, and temporal filtering for video.

## Tech stack

Python · Ultralytics YOLO11 · PyTorch · Sony IMX500 / Model Compression Toolkit · Raspberry Pi · Picamera2 · uv

## License

Provided for academic and educational purposes.
