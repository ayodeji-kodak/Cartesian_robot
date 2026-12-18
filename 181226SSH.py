
import cv2
import time
import threading
from flask import Flask, Response, jsonify, render_template_string

from inference_sdk import InferenceHTTPClient

# ==========================================================
# SETTINGS
# ==========================================================

CONFIDENCE = 0.80

CAMERA_INDEX = 0  # 0 = default connected camera

OUTPUT_PATH = "tank_detection_result.png"
CAPTURE_PATH = "captured_tank_image.png"

API_KEY = "YOUR_ROBOFLOW_API_KEY"

TANK_MODEL_ID = "ayodeji-oyelakin/rail-tanker-detection-1-rfdetr-medium-t1"

# ==========================================================
# CONNECT TO ROBOFLOW
# ==========================================================

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
)

# ==========================================================
# FLASK APPLICATION
# ==========================================================

app = Flask(__name__)

# Shared camera and processing variables

camera = None

latest_frame = None
processed_frame = None

frame_lock = threading.Lock()
processing_lock = threading.Lock()

processing_status = "Waiting for capture..."
detection_count = 0
processing_time = 0.0

# ==========================================================
# CONNECT TO CAMERA
# ==========================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not connect to camera.")

# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera connected successfully.")
print("Starting Flask camera server...")

# ==========================================================
# CAMERA CAPTURE THREAD
# ==========================================================

def camera_capture():

    global latest_frame

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Failed to capture camera frame.")
            time.sleep(0.1)
            continue

        with frame_lock:
            latest_frame = frame.copy()


# ==========================================================
# LIVE CAMERA STREAM
# ==========================================================

def generate_frames():

    while True:

        with frame_lock:

            if latest_frame is None:
                continue

            frame = latest_frame.copy()

        # Display live camera feed information

        display = frame.copy()

        cv2.putText(
            display,
            "SPACE: Capture | Q: Quit",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        ret, buffer = cv2.imencode(".jpg", display)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ==========================================================
# CAMERA VIDEO ROUTE
# ==========================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================================
# CAPTURE IMAGE AND RUN INFERENCE
# ==========================================================

@app.route("/capture", methods=["POST"])
def capture_image():

    global processed_frame
    global processing_status
    global detection_count
    global processing_time

    # Prevent multiple simultaneous inference requests

    if not processing_lock.acquire(blocking=False):

        return jsonify({
            "status": "processing",
            "message": "Image processing is already running."
        }), 409

    try:

        # Get latest camera frame

        with frame_lock:

            if latest_frame is None:

                processing_lock.release()

                return jsonify({
                    "error": "No camera frame available."
                }), 503

            image = latest_frame.copy()

        print("\nCapturing image...")

        # Save captured image

        cv2.imwrite(CAPTURE_PATH, image)

        print("Image captured successfully.")

        output = image.copy()

        # ==============================================
        # TANK DETECTION
        # ==============================================

        print("\nRunning tank detection...")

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

            # Bounding box coordinates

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

            # Display confidence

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
                f"Bounding box: {(x1, y1, x2, y2)}"
            )

        # ==============================================
        # RESULTS
        # ==============================================

        elapsed = time.perf_counter() - start

        print("\n==============================")
        print(f"Tanks detected: {detections}")
        print(f"Processing time: {elapsed:.3f} seconds")
        print("==============================")

        # Save result

        cv2.imwrite(OUTPUT_PATH, output)

        print(f"Result saved to: {OUTPUT_PATH}")

        # Store processed image for laptop display

        with frame_lock:
            processed_frame = output.copy()

        detection_count = detections
        processing_time = elapsed

        processing_status = "Processing completed successfully."

        print("\nPress SPACE in the browser to capture again.")

        return jsonify({
            "status": "success",
            "detections": detections,
            "processing_time": round(elapsed, 3),
            "message": processing_status
        })

    except Exception as e:

        processing_status = f"Processing error: {str(e)}"

        print(processing_status)

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

    finally:

        processing_lock.release()


# ==========================================================
# PROCESSED IMAGE ROUTE
# ==========================================================

@app.route("/processed_feed")
def processed_feed():

    with frame_lock:

        if processed_frame is None:

            return jsonify({
                "message": "No processed image available."
            }), 404

        image = processed_frame.copy()

    success, buffer = cv2.imencode(".jpg", image)

    if not success:

        return jsonify({
            "message": "Could not encode processed image."
        }), 500

    return Response(
        buffer.tobytes(),
        mimetype="image/jpeg"
    )


# ==========================================================
# SYSTEM STATUS
# ==========================================================

@app.route("/status")
def status():

    return jsonify({
        "status": processing_status,
        "detections": detection_count,
        "processing_time": round(processing_time, 3)
    })


# ==========================================================
# LAPTOP WEB INTERFACE
# ==========================================================

@app.route("/")
def home():

    return render_template_string("""

<!DOCTYPE html>

<html>

<head>

    <title>Tank Wagon Detection System</title>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>

        body {
            background: #151515;
            color: white;
            font-family: Arial, sans-serif;
            text-align: center;
            margin: 0;
            padding: 25px;
        }

        h1 {
            color: #00cc88;
        }

        .container {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 20px;
            margin-top: 25px;
        }

        .panel {
            background: #252525;
            padding: 15px;
            border-radius: 10px;
            width: 45%;
            min-width: 300px;
            box-sizing: border-box;
        }

        img {
            width: 100%;
            border-radius: 8px;
        }

        button {
            padding: 15px 35px;
            background: #00a86b;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 18px;
            cursor: pointer;
            margin: 20px 8px;
        }

        button:hover {
            background: #008f5b;
        }

        #status {
            color: #00ff99;
            font-size: 17px;
        }

        .instructions {
            color: #bbbbbb;
        }

    </style>

</head>

<body>

    <h1>Cartesian Robot Vision System</h1>

    <p class="instructions">
        Raspberry Pi Camera | Roboflow Tank Detection
    </p>

    <div class="container">

        <div class="panel">

            <h2>Live Camera</h2>

            <img src="/video_feed">

        </div>

        <div class="panel">

            <h2>Tank Detection Result</h2>

            <img id="processed"
                 src=""
                 alt="Processed image will appear here">

        </div>

    </div>

    <button id="captureButton" onclick="captureImage()">
        CAPTURE IMAGE
    </button>

    <p id="status">System ready.</p>

    <p id="results"></p>

    <p class="instructions">
        Press SPACEBAR to capture an image.
    </p>

    <p class="instructions">
        Press Q to quit the interface.
    </p>

    <script>

        let processing = false;

        async function captureImage() {

            if (processing) return;

            processing = true;

            const button = document.getElementById("captureButton");

            button.disabled = true;

            document.getElementById("status").innerText =
                "Capturing image and running detection...";

            try {

                const response = await fetch("/capture", {
                    method: "POST"
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.message || data.error || "Capture failed");
                }

                if (data.status === "processing") {
                    throw new Error(data.message);
                }

                document.getElementById("processed").src =
                    "/processed_feed?t=" + Date.now();

                document.getElementById("status").innerText =
                    "Processing completed successfully.";

                document.getElementById("results").innerText =
                    "Tanks detected: " + data.detections +
                    " | Processing time: " +
                    data.processing_time + " seconds";

            }

            catch (error) {

                document.getElementById("status").innerText =
                    "Error: " + error.message;

            }

            finally {

                processing = false;

                button.disabled = false;

            }

        }

        document.addEventListener("keydown", function(event) {

            if (event.code === "Space") {

                event.preventDefault();

                captureImage();

            }

            if (event.key.toLowerCase() === "q") {

                window.location.href = "about:blank";

            }

        });

    </script>

</body>

</html>

    """)


# ==========================================================
# START CAMERA AND FLASK SERVER
# ==========================================================

try:

    # Start camera capture in background

    camera_thread = threading.Thread(
        target=camera_capture,
        daemon=True
    )

    camera_thread.start()

    print("Camera capture thread started.")

    print("\n==============================")
    print("CARTESIAN ROBOT VISION SYSTEM")
    print("==============================")

    print("Starting Flask server...")

    print("Open your laptop browser and navigate to:")

    print("http://RASPBERRY_PI_IP:5000")

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False,
        use_reloader=False
    )

finally:

    # Release camera and close resources

    camera.release()

    print("Camera disconnected.")
