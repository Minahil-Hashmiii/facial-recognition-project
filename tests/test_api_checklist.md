# Manual API test checklist

1. Start backend and open http://127.0.0.1:8000/api/health.
2. Confirm `model_loaded` is true.
3. Open http://127.0.0.1:8000/docs and test `POST /api/recognize/image`.
4. Enrol a consenting person using `POST /api/enroll`.
5. Confirm the person appears in `GET /api/gallery`.
6. Test an image of the enrolled person and an image not in the gallery.
7. Upload a short MP4 to `POST /api/recognize/video`, test frame_skip values 2, 3 and 4.
8. Open the frontend using a local web server and test webcam permission, start and stop.
9. Record latency/FPS and note failures honestly.
