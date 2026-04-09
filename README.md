# 👁️ VisionX | AI-Powered Object Intelligence

VisionX is a high-performance, professional-grade object detection and tracking system powered by **YOLOv8** (You Only Look Once). Designed for precision and speed, VisionX provides a sleek, interactive interface for real-time surveillance, forensic video analysis, and static image intelligence.

![VisionX Hero](https://images.unsplash.com/photo-1555255707-c07966485bc4?q=80&w=1600&auto=format&fit=crop)

## 🚀 Key Features

*   **⚡ Real-Time Live Monitor**: Seamless integration with webcam feeds for instant object detection and tracking.
*   **🎞️ Video Sequence Analysis**: Deep scan capabilities for video files with sequential reporting.
*   **🖼️ Image Scan Intelligence**: High-precision analysis for static images with detailed classification lists.
*   **📊 Dynamic Reporting**: Real-time object frequency charts and classification summaries using Plotly.
*   **🧠 Intelligence Cores**: Dual-model support (YOLOv8 Medium & Nano) to balance performance and accuracy.
*   **🎨 Premium UI**: Optimized dark-mode interface built with Streamlit for a state-of-the-art experience.

## 🛠️ Technology Stack

*   **Core Engine**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
*   **Framework**: Streamlit (Python-based Web Interface)
*   **Computer Vision**: OpenCV
*   **Data Processing**: NumPy, Pandas
*   **Visualization**: Plotly Express
*   **Deep Learning**: PyTorch

## 📦 Installation

To set up the VisionX environment, follow these steps:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/selvipraveen252-png/OBJECTION-DETCTION-USING-YOLO.git
   cd OBJECTION-DETCTION-USING-YOLO
   ```

2. **Create a virtual environment (Recommended)**:
   ```bash
   python -m venv yolo_env
   source yolo_env/bin/activate  # On Windows: yolo_env\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚦 Quick Start

Run the application using the following command:

```bash
streamlit run vision_x_gui.py
```

*Alternatively, Windows users can use the provided batch script:*
`LAUNCH_VISION_X.bat`

## ⚙️ Configuration

Within the **AI Control Center**, you can fine-tune:
*   **Intelligence Core Selection**: Choose between `yolov8m` (Balanced) or `yolov8n` (Fast).
*   **Confidence Limit**: Filter detections based on accuracy (Probability threshold).
*   **IOU Sensitivity**: Adjust overlap sensitivity for refined boundary box logic.

## 🤝 Contributing

Contributions are welcome! If you have suggestions for new features or improvements, feel free to open an issue or submit a pull request.

---
**VisionX** — *Next-Gen Visual Intelligence.*
