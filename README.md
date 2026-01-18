# Car Counter and Direction Tracker

A real-time vehicle detection and tracking system that connects to RTSP cameras (Tapo cameras) and uses YOLO for car detection. The system tracks vehicle movement, determines direction (Inbound/Outbound), maintains persistent counters, and optionally sends metrics to VictoriaMetrics.

## Features

- 🎥 **RTSP Camera Support** - Connect to any RTSP-compatible camera
- 🚗 **Vehicle Detection** - YOLO-based detection (cars, motorcycles, buses, trucks)
- 📍 **Direction Tracking** - Determines if vehicles are moving inbound or outbound
- 💾 **Persistent Counters** - Saves vehicle counts to JSON file
- 📸 **Image Capture** - Optional saves cropped images of detected vehicles
- 📊 **Metrics Export** - Optional VictoriaMetrics integration
- ⚡ **Motion Detection** - Pre-filter frames to reduce CPU usage
- 🎯 **Configurable Detection Zones** - Define specific regions for detection
- 🐳 **Docker Support** - Containerized deployment ready

## Requirements

- Python 3.11+
- RTSP camera (e.g., Tapo C200/C210)
- Intel N100 or better (optimized for low-power CPUs)

## Installation

1. **Install Poetry** if not already installed:
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

2. **Clone and install dependencies:**
```bash
git clone <repository-url>
cd app.car-tracker
poetry install
```

## Configuration

Rename `.env.example` file in the project root to `.env`:

**Configure your camera** - Set RTSP_URL in `.env` file

**Calibrate detection zones** - Run with `DISPLAY_WINDOW=True` to see regions:
   - Green box = counting region (adjust CENTER_X/Y_MIN/MAX)
   - Red box = YOLO processing region (adjust CROP_X/Y_MIN/MAX)

### Configuration Parameters

#### Camera Settings
- `RTSP_URL` - Full RTSP URL including credentials
- `RETRY_DELAY` - Seconds to wait before reconnecting (default: 5)

#### Model Settings
- `MODEL_PATH` - YOLOv8/YOLOv5 model file (yolov5nu.pt recommended for Intel N100)
- `CONFIDENCE_THRESHOLD` - Detection confidence threshold (0.0-1.0, default: 0.5)

#### Performance Settings
- `FRAME_SKIP` - Process every Nth frame (default: 2, higher = faster)
- `DISPLAY_WINDOW` - Show live visualization (True/False, disable in production)
- `MOTION_DETECTION_ENABLED` - Skip YOLO when no motion detected (True/False)
- `MOTION_THRESHOLD` - Sensitivity for motion detection (default: 25)
- `MOTION_MIN_AREA` - Minimum pixels changed to trigger motion (default: 500)

#### Detection Zones
- `CROP_X_MIN/MAX, CROP_Y_MIN/MAX` - Region to run YOLO detection (reduces CPU)
- `CENTER_X_MIN/MAX, CENTER_Y_MIN/MAX` - Region where vehicles are counted

#### Data & Metrics
- `COUNTER_FILE` - Path to persistent counter JSON file
- `SAVE_IMAGES` - Save cropped vehicle images (True/False)
- `IMAGE_DIR` - Directory for saved images
- `VICTORIA_METRICS_URL` - VictoriaMetrics push endpoint (optional)

## Usage

### Running the Application

**With Poetry:**

```bash
poetry run car-tracker
```

### Viewing Results

**Real-time Logs:**
```bash
tail -f data/application.log
```

**Counter Data:**
```bash
cat data/counter.json
```

Example output:
```json
{
  "total": 142,
  "inbound_traffic": 73,
  "outbound_traffic": 69
}
```

**Captured Images:**
```
data/images/
├── 2026-01-18/
│   ├── car_1_14-30-25_Inbound_Traffic.jpg
│   ├── car_2_14-32-10_Outbound_Traffic.jpg
│   └── ...
```

## Performance Optimization

For Intel N100 and similar low-power CPUs:

1. **Use YOLOv5nu model** (fastest, recommended)
2. **Enable motion detection** - Skip YOLO when no motion
3. **Increase frame skipping** - Set `FRAME_SKIP=2` or higher
4. **Disable display window** - Set `DISPLAY_WINDOW=False` in production
5. **Reduce crop region** - Process only necessary area with CROP settings
6. **Disable image saving** - Set `SAVE_IMAGES=False` during high traffic

### Expected Performance
- **With optimizations**: 10-15 FPS on Intel N100
- **Motion detection savings**: ~70% reduction in YOLO calls
- **Frame skip (2)**: 2x faster processing

## Troubleshooting

### High CPU Usage
- Increase `FRAME_SKIP` (try 3-5)
- Enable `MOTION_DETECTION_ENABLED=True`
- Reduce crop region (CROP_X/Y settings)
- Use stream2 (lower resolution) from Tapo camera

### No Detections
- Lower `CONFIDENCE_THRESHOLD` (try 0.3)
- Check detection zones with `DISPLAY_WINDOW=True`
- Verify CENTER region overlaps with vehicle paths
- Ensure adequate lighting

## Docker

### Build Image
```bash
docker build -t car-tracker:latest .
```

### Run Container
```bash
docker run -d \
  --name car-tracker \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/yolov5nu.pt:/app/yolov5nu.pt \
  car-tracker:latest
```

## Integration with VictoriaMetrics

Enable metrics export by setting `VICTORIA_METRICS_URL`:

```env
VICTORIA_METRICS_URL=http://victoria-metrics:8428/api/v1/import/prometheus
```

**Exported Metrics:**
- `total_cars` - Cumulative vehicle count
- `total_cars_per_direction{direction="inbound_traffic"}` - Directional counts