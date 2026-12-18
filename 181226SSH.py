
import cv2
import time
import os
import threading

from flask import Flask, Response, jsonify, render_template_string
from inference_sdk import InferenceHTTPClient

# ==========================================================
# SETTINGS
# ==========================================================

CONFIDENCE = 0.80

CAMERA_INDEX = 0

OUTPUT_PATH = "tank_detection_result.png"
CAPTURE_PATH = "captured_tank_image.png"

API_KEY = os.environ.get("ROBOFLOW_API_KEY")

TANK_MODEL_ID = "ayodeji-oyelakin/rail-tanker-detection-1-rfdetr-medium-t1"

# ==========================================================
# FLASK INITIALISATION
# ==========================================================

app = Flask(__name__)

# ==========================================================
# ROBOFLOW CONNECTION
# ==========================================================

if not API_KEY:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. "
        "Run: export ROBOFLOW_API_KEY='your_key'"
    )

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
)

# ==========================================================
# CAMERA INITIALISATION
# ==========================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not connect to camera.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera connected successfully.")

# ==========================================================
# SHARED VARIABLES
# ==========================================================

latest_frame = None
processed_frame = None

frame_lock = threading.Lock()
processing_lock = threading.Lock()

system_status = {
    "message": "Camera ready. Waiting for capture.",
    "detections": 0,
    "processing_time": 0,
    "last_capture": None,
    "error": None
}

# ==========================================================
# CAMERA CAPTURE THREAD
# ==========================================================

def camera_loop():

    global latest_frame

    while True:

        ret, frame = camera.read()

        if not ret:
            time.sleep(0.05)
            continue

        with frame_lock:
            latest_frame = frame.copy()


# ==========================================================
# LIVE CAMERA STREAM
# ==========================================================

def generate_video():

    while True:

        with frame_lock:

            if latest_frame is None:
                frame = None
            else:
                frame = latest_frame.copy()

        if frame is None:
            time.sleep(0.05)
            continue

        # Encode frame for browser streaming
        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


# ==========================================================
# VIDEO FEED ROUTE
# ==========================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_video(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================================
# CAPTURE AND PROCESS IMAGE
# ==========================================================

@app.route("/capture", methods=["POST"])
def capture():

    global processed_frame

    # Prevent simultaneous inference requests
    if not processing_lock.acquire(blocking=False):

        return jsonify({
            "status": "busy",
            "message": "Image processing is already running."
        }), 409

    try:

        with frame_lock:

            if latest_frame is None:

                return jsonify({
                    "status": "error",
                    "message": "No camera frame available."
                }), 503

            image = latest_frame.copy()

        print("\n==============================")
        print("CAPTURING IMAGE")
        print("==============================")

        # Save captured image
        if not cv2.imwrite(CAPTURE_PATH, image):

            raise RuntimeError("Could not save captured image.")

        print(f"Image saved: {CAPTURE_PATH}")

        output = image.copy()

        # ==================================================
        # TANK DETECTION
        # ==================================================

        print("\nRunning Roboflow tank detection...")

        start = time.perf_counter()

        results = client.infer(
            image,
            model_id=TANK_MODEL_ID
        )

        detections = 0

        for tank in results.get("predictions", []):

            confidence = tank.get("confidence", 0)

            if confidence < CONFIDENCE:
                continue

            cx = tank["x"]
            cy = tank["y"]

            width = tank["width"]
            height = tank["height"]

            # Convert centre coordinates to corners
            x1 = max(0, int(cx - width / 2))
            y1 = max(0, int(cy - height / 2))

            x2 = min(
                image.shape[1],
                int(cx + width / 2)
            )

            y2 = min(
                image.shape[0],
                int(cy + height / 2)
            )

            if x2 <= x1 or y2 <= y1:
                continue

            detections += 1

            # Draw bounding box
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw confidence label
            cv2.putText(
                output,
                f"Tank {confidence:.2f}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            print(
                f"Tank confidence: {confidence:.3f}"
            )

            print(
                f"Bounding box: ({x1}, {y1}, {x2}, {y2})"
            )

        # ==================================================
        # PROCESSING RESULTS
        # ==================================================

        elapsed = time.perf_counter() - start

        # Save processed image
        if not cv2.imwrite(OUTPUT_PATH, output):

            raise RuntimeError("Could not save processed image.")

        # Update shared processed image
        with frame_lock:
            processed_frame = output.copy()

        # Update system status
        system_status.update({
            "message": "Detection completed successfully.",
            "detections": detections,
            "processing_time": round(elapsed, 3),
            "last_capture": time.strftime("%H:%M:%S"),
            "error": None
        })

        print("\n==============================")
        print("TANK DETECTION RESULTS")
        print("==============================")

        print(f"Tanks detected: {detections}")
        print(f"Processing time: {elapsed:.3f} seconds")

        print("==============================")

        return jsonify({
            "status": "success",
            "message": "Detection completed.",
            "detections": detections,
            "processing_time": round(elapsed, 3),
            "image": "/processed_image"
        })

    except Exception as error:

        print(f"Inference error: {error}")

        system_status.update({
            "message": "Image processing failed.",
            "error": str(error)
        })

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500

    finally:

        processing_lock.release()


# ==========================================================
# PROCESSED IMAGE ROUTE
# ==========================================================

@app.route("/processed_image")
def processed_image():

    with frame_lock:

        if processed_frame is None:
            return "No processed image available.", 404

        image = processed_frame.copy()

    success, buffer = cv2.imencode(".jpg", image)

    if not success:
        return "Image encoding failed.", 500

    return Response(
        buffer.tobytes(),
        mimetype="image/jpeg"
    )


# ==========================================================
# SYSTEM STATUS ROUTE
# ==========================================================

@app.route("/status")
def status():

    return jsonify(system_status)


# ==========================================================
# LAPTOP WEB INTERFACE
# ==========================================================

@app.route("/")
def home():

    return render_template_string("""

<!DOCTYPE html>

<html>

<head>

    <title>Cartesian Robot Vision System</title>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>

        body {
            background: #111827;
            color: white;
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 25px;
        }

        h1 {
            text-align: center;
            color: #38bdf8;
        }

        .subtitle {
            text-align: center;
            color: #9ca3af;
        }

        .container {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 20px;
            margin-top: 30px;
        }

        .panel {
            background: #1f2937;
            padding: 18px;
            border-radius: 12px;
        }

        .panel h2 {
            text-align: center;
        }

        img {
            width: 100%;
            border-radius: 8px;
            background: #000;
            min-height: 180px;
            object-fit: contain;
        }

        .controls {
            text-align: center;
            margin-top: 30px;
        }

        button {
            background: #0284c7;
            color: white;
            border: none;
            padding: 16px 35px;
            font-size: 17px;
            border-radius: 8px;
            cursor: pointer;
        }

        button:disabled {
            background: #64748b;
            cursor: not-allowed;
        }

        button:hover:not(:disabled) {
            background: #0369a1;
        }

        .status {
            text-align: center;
            margin-top: 20px;
            padding: 15px;
            background: #1f2937;
            border-radius: 8px;
        }

        .metrics {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 30px;
            margin-top: 20px;
        }

        .metric {
            background: #1f2937;
            padding: 20px;
            border-radius: 10px;
            min-width: 130px;
            text-align: center;
        }

        .metric h3 {
            color: #38bdf8;
            font-size: 28px;
            margin: 5px;
        }

        @media(max-width: 750px) {

            .container {
                grid-template-columns: 1fr;
            }

        }

    </style>

</head>

<body>

    <h1>Cartesian Robot Vision System</h1>

    <p class="subtitle">
        Raspberry Pi Camera | Roboflow Tank Detection
    </p>

    <div class="container">

        <div class="panel">

            <h2>Live Camera Feed</h2>

            <img src="/video_feed" alt="Live camera feed">

        </div>

        <div class="panel">

            <h2>Processed Image</h2>

            <img id="processed"
                 alt="Processed detection result">

        </div>

    </div>

    <div class="controls">

        <button id="captureButton" onclick="captureImage()">
            CAPTURE AND DETECT
        </button>

    </div>

    <div class="metrics">

        <div class="metric">

            <p>Tank Detections</p>

            <h3 id="detections">0</h3>

        </div>

        <div class="metric">

            <p>Processing Time</p>

            <h3 id="processingTime">0 s</h3>

        </div>

    </div>

    <div class="status">

        <p id="status">Camera ready. Waiting for capture.</p>

        <p id="lastCapture">Last capture: None</p>

    </div>

    <script>

        async function captureImage() {

            const button = document.getElementById("captureButton");

            const status = document.getElementById("status");

            button.disabled = true;

            status.innerText = "Capturing image and running detection...";

            try {

                const response = await fetch("/capture", {
                    method: "POST"
                });

                const data = await response.json();

                if (!response.ok) {

                    throw new Error(data.message || "Detection failed.");

                }

                document.getElementById("processed").src =
                    "/processed_image?t=" + Date.now();

                document.getElementById("detections").innerText =
                    data.detections;

                document.getElementById("processingTime").innerText =
                    data.processing_time + " s";

                document.getElementById("lastCapture").innerText =
                    "Last capture: " + new Date().toLocaleTimeString();

                status.innerText =
                    "Detection completed successfully.";

            }

            catch (error) {

                status.innerText = "Error: " + error.message;

            }

            finally {

                button.disabled = false;

            }

        }

        document.addEventListener("keydown", function(event) {

            if (event.code === "Space" &&
                event.target.tagName !== "INPUT" &&
                event.target.tagName !== "TEXTAREA") {

                event.preventDefault();

                captureImage();

            }

        });

    </script>

</body>

</html>

    """)


# ==========================================================
# START CAMERA THREAD AND FLASK SERVER
# ==========================================================

if __name__ == "__main__":

    camera_thread = threading.Thread(
        target=camera_loop,
        daemon=True
    )

    camera_thread.start()

    print("\n======================================")
    print("CARTESIAN ROBOT VISION SYSTEM")
    print("======================================")

    print("Camera connected successfully.")

    print("Starting Flask server...")

    print("Open your laptop browser and visit:")
    print("http://RASPBERRY_PI_IP:5000")

    print("Press CTRL+C in SSH to stop.")

    try:

        app.run(
            host="0.0.0.0",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    except KeyboardInterrupt:

        print("Stopping application...")

    finally:

        camera.release()

        print("Camera disconnected.")
