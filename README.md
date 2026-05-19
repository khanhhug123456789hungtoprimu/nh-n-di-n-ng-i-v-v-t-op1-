An open-source AI and Computer Vision program to detect, track, and count humans in images, videos, and live camera streams.

Developer
Developed by Rimuru.

Key Features
Real-time human detection with minimal latency.
Automatic people counting in specified zones.
Continuous target tracking across consecutive frames.
Cross-platform support for Windows, Linux, and macOS.

Tech Stack
Python 3.10+, OpenCV, YOLO, MediaPipe, NumPy.
Usage
Webcam: python main.py --source 0
Video: python main.py --source path/to/video.mp4
Image: python main.py --source path/to/image.jpg

System Logs
[INFO] Camera initialized successfully. Scanning input stream.
[DETECTED] Warning: xx man in screen. The indentify is xx% (percent)
[ACTION] Saving live video feed chunk to outputs/capture_01.avi. (or another file if you change the source for download)

Project Structure
nhan_dien_nguoi.py: Main execution entry point, you can change the name of this file (don't make the name so crazy or you have bugs :>)
src/: Core source code containing detector pipelines and rendering utilities.
models/: Directory for pre-trained AI weights like ONNX or PT files.
data/: Storage folder for sample test images and videos.
requirements.txt: List of required Python libraries.

Take Care
You should download all files and extension if the program need that.

License
Distributed under the MIT License. See the LICENSE file for details.
