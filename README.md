# Real-Time ADAS Perception & Forward Collision Warning (FCW)

![ADAS Perception Demo](preview.png)

A GPU-accelerated C++17 ADAS perception pipeline running YOLOv8n object detection, Hybrid HLS/Canny + Hough lane tracking, and Monocular Distance & Time-To-Collision (TTC) estimation on NVIDIA RTX 3050 CUDA.

## Key Metrics & Engineering Highlights
- **Real-Time CUDA Inference:** `32.4 - 47.7 FPS` on RTX 3050 (`OpenCV DNN` CUDA backend, `std::chrono` profiled)
- **99.9% Dual-Lane Stability:** `1259 / 1260` frames locked using HLS (White/Yellow) + Canny Edge + length-weighted `HoughLinesP` with temporal smoothing
- **Zero False-Positive Ego-Lane FCW:** Dynamic lane-boundary geometry checks each vehicle against fitted lane equations to separate in-path hazards from adjacent-lane vehicles (`[ADJ]`)
- **Automotive HMI Hysteresis:** `1.8s` (`45-frame`) alert latching prevents transient cut-in flicker

## Demo Video
> **[Watch Full Demo Video](https://drive.google.com/file/d/1Wjy41Oo5qDSar6aaVyL7edXcXxd_H2QL/view?usp=sharing)**

## Tech Stack
`C++17` | `OpenCV 4.10 (CUDA 12.6 / cuDNN 9)` | `YOLOv8n (ONNX)` | `CMake` | `Visual Studio`
