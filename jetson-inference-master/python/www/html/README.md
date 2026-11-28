# Vision Studio browser demo

This page describes local images, video clips, and webcam frames in the browser, and shows COCO-SSD object detections. Images and video frames are processed on-device and are not uploaded to the Python server. The page downloads TensorFlow.js and COCO-SSD from jsDelivr, plus Transformers.js and the image caption model from jsDelivr and Hugging Face. An internet connection is required the first time; model weights are cached by the browser. The page does not load Jetson runtime modules.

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
- Wait for the models to download. The page displays an AI generated caption and object detections with bounding boxes and confidence scores. Use **Speak description** for browser text-to-speech. For video or webcam, **Turn on live narration** speaks changed captions as frames are sampled.
- Video and webcam object detection runs about three times per second. Scene captions are generated about every 3.5 seconds because captioning is slower. Each caption describes one sampled frame; this is not continuous action recognition, audio understanding, or a guarantee that the caption is correct. Review the image or video yourself when accuracy matters.
- Select **Change media** to replace the current source, or **Stop camera** to end the webcam stream and return to the start screen.

If model assets cannot be downloaded, check the browser's internet access to jsDelivr and Hugging Face, then use **Retry description** or select the media again. The first caption-model download can be large; the browser caches it for later visits. Speech uses the browser's built-in voices and may depend on browser and operating-system settings. If camera access fails, check browser permissions, camera availability, and the secure-origin requirement.

If a video is rejected with a codec error, transcode it to browser-friendly H.264 MP4 (with FFmpeg installed):

```powershell
ffmpeg -i input.mp4 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart output-h264.mp4
```
