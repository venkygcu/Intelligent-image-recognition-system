# Vision Studio browser demo

This page runs COCO-SSD object detection in the browser for local images, video clips, and a webcam stream. Media is processed on-device and is not sent to the Python server. The first analysis downloads TensorFlow.js and the pinned COCO-SSD model libraries/weights from jsDelivr; an internet connection is required. The page does not load Jetson runtime modules.

## Run on Windows

Open PowerShell and start the static web server:

```powershell
Set-Location "C:\Intelligent Image recognition system\jetson-inference-master\python\www\html"
python app.py --no-stream --host 127.0.0.1 --port 8050
```

Then open [http://localhost:8050](http://localhost:8050). `--no-stream` serves this page without starting the WebRTC stream or importing `stream.py` / Jetson inference modules.

## Use

- Choose or drop a JPG, PNG, WEBP, MP4, WEBM, or MOV file to inspect it. Video extensions describe containers, not codecs; browser support varies. H.264/AVC MP4 with `yuv420p` is a broadly compatible export. OpenCV `mp4v` is commonly unsupported by browsers.
- Use **Start webcam** to request camera permission. Camera APIs work on `localhost` or a secure HTTPS origin; a plain remote HTTP host cannot use the camera.
- Wait for the model status to become **MODEL READY**. Bounding boxes, labels, and confidence scores appear over the media. Video and webcam frames are sampled about three times per second.
- Select **Change media** to replace the current source, or **Stop camera** to end the webcam stream and return to the start screen.

If model assets cannot be downloaded, check the browser's internet/CDN access and use **Try again**. If camera access fails, check browser permissions, camera availability, and the secure-origin requirement.

If a video is rejected with a codec error, transcode it to browser-friendly H.264 MP4 (with FFmpeg installed):

```powershell
ffmpeg -i input.mp4 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart output-h264.mp4
```
