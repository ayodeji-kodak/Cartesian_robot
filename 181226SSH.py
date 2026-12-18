
import cv2
import time
import os
import json
import pprint
import threading
import signal
import math

from flask import Flask, Response, jsonify, render_template_string
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# ==========================================================
# SETTINGS
# ==========================================================

CONFIDENCE = 0.80

IMAGE_PATH = "/home/ayo/Desktop/Cartesian_robot/code/test.png"
OUTPUT_PATH = "tank_detection_result.png"
KEYPOINT_OUTPUT_PATH = "keypoint_raw_results.json"
CAPTURE_PATH = "captured_tank_image.png"

CAMERA_INDEX = 0

API_KEY = "FB1eKZ72aa5kjxFMFtms"

TANK_MODEL_ID = "ayodeji-oyelakin/rail-tanker-detection-1-rfdetr-medium-t1"
HATCH_MODEL_ID = "ayodeji-oyelakin/hatch-detection-5-rfdetr-medium-t1"
HOLE_MODEL_ID = "ayodeji-oyelakin/hole_detection-1awug-5-rfdetr-keypoint-preview-t1"

# ==========================================================
# CONNECT TO ROBOFLOW
# ==========================================================

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)

# ==========================================================
# FLASK APPLICATION AND SHARED VARIABLES
# ==========================================================

app = Flask(__name__)

camera = None

latest_frame = None
processed_frame = None

frame_lock = threading.Lock()
processing_lock = threading.Lock()

# ==========================================================
# DETECTION FUNCTIONS
# ==========================================================

def detect(image, model_id):
    """Run a Roboflow model on an image."""
    if image is None or image.size == 0:
        return {"predictions": []}

    return client.infer(image, model_id=model_id)


def get_box(prediction, image_shape):
    """Convert Roboflow box centre and size to corner coordinates."""
    height, width = image_shape[:2]

    cx = prediction["x"]
    cy = prediction["y"]
    box_width = prediction["width"]
    box_height = prediction["height"]

    x1 = max(0, int(cx - box_width / 2))
    y1 = max(0, int(cy - box_height / 2))
    x2 = min(width, int(cx + box_width / 2))
    y2 = min(height, int(cy + box_height / 2))

    return x1, y1, x2, y2


# ==========================================================
# CAMERA CAPTURE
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
# LIVE CAMERA STREAM FOR LAPTOP
# ==========================================================

def generate_frames():

    while True:

        with frame_lock:

            if latest_frame is None:
                time.sleep(0.05)
                continue

            display = latest_frame.copy()

        # Display live camera feed information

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

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


# ==========================================================
# STAGE 1, 2 AND 3: COMPLETE IMAGE PROCESSING PIPELINE
# ==========================================================

def process_image(image):

    global processed_frame

    if image is None:
        raise ValueError("No image supplied for processing.")

    output = image.copy()

    start = time.perf_counter()

    # Store raw keypoint responses for later inspection.
    keypoint_raw_results = []
    keypoint_coordinates = []

    # ==========================================================
    # STAGE 1: DETECT TANK
    # ==========================================================

    print("\n==============================")
    print("TANK DETECTION")
    print("==============================")

    tank_results = detect(image, TANK_MODEL_ID)

    tank_count = 0
    hatch_count = 0

    for tank in tank_results.get("predictions", []):

        tank_conf = tank.get("confidence", 0)

        if tank_conf < CONFIDENCE:
            continue

        tx1, ty1, tx2, ty2 = get_box(tank, image.shape)

        if tx2 <= tx1 or ty2 <= ty1:
            continue

        tank_count += 1

        # Crop the detected tank from the original image.
        tank_crop = image[ty1:ty2, tx1:tx2]

        # Draw tank bounding box in GREEN.
        cv2.rectangle(
            output,
            (tx1, ty1),
            (tx2, ty2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            f"Tank {tank_conf:.2f}",
            (tx1, max(25, ty1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        print(f"\nTank confidence: {tank_conf:.3f}")
        print(f"Tank box: ({tx1}, {ty1}, {tx2}, {ty2})")

        # ======================================================
        # STAGE 2: DETECT HATCH INSIDE TANK
        # ======================================================

        print("Running hatch detection...")

        hatch_results = detect(tank_crop, HATCH_MODEL_ID)

        for hatch in hatch_results.get("predictions", []):

            hatch_conf = hatch.get("confidence", 0)

            if hatch_conf < CONFIDENCE:
                continue

            # These coordinates are relative to the tank crop.
            hx1, hy1, hx2, hy2 = get_box(
                hatch, tank_crop.shape
            )

            if hx2 <= hx1 or hy2 <= hy1:
                continue

            # Convert hatch coordinates to original-image coordinates.
            global_hx1 = tx1 + hx1
            global_hy1 = ty1 + hy1
            global_hx2 = tx1 + hx2
            global_hy2 = ty1 + hy2

            hatch_count += 1

            # Draw hatch bounding box in BLUE.
            cv2.rectangle(
                output,
                (global_hx1, global_hy1),
                (global_hx2, global_hy2),
                (255, 0, 0),
                2
            )

            cv2.putText(
                output,
                f"Hatch {hatch_conf:.2f}",
                (global_hx1, max(25, global_hy1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            print(f"Hatch confidence: {hatch_conf:.3f}")
            print(
                f"Hatch box: "
                f"({global_hx1}, {global_hy1}, "
                f"{global_hx2}, {global_hy2})"
            )

            # ==================================================
            # STAGE 3: KEYPOINT DETECTION
            # ==================================================

            print("\n" + "=" * 60)
            print("STAGE 3: KEYPOINT DETECTION")
            print("=" * 60)

            # Keep the existing keypoint input: entire tank crop.
            hatch_crop = tank_crop[hy1:hy2, hx1:hx2]

            print(f"Keypoint input dimensions: {tank_crop.shape}")
            print(f"Keypoint model: {HOLE_MODEL_ID}")
            print("Sending tank crop to Roboflow...")

            try:

                hole_results = detect(tank_crop, HOLE_MODEL_ID)

                # Print the complete raw API response.
                print("\n========== COMPLETE RAW API RESPONSE ==========")

                pprint.pprint(
                    hole_results,
                    sort_dicts=False,
                    width=120
                )

                print("================================================\n")

                # Preserve the complete response and associated coordinates.
                raw_record = {
                    "tank_number": tank_count,
                    "hatch_number": hatch_count,
                    "tank_box_xyxy": [tx1, ty1, tx2, ty2],
                    "hatch_box_xyxy": [
                        global_hx1,
                        global_hy1,
                        global_hx2,
                        global_hy2
                    ],
                    "keypoint_model_id": HOLE_MODEL_ID,
                    "keypoint_input_shape": list(tank_crop.shape),
                    "raw_response": hole_results
                }

                keypoint_raw_results.append(raw_record)

                # Print each top-level response field.
                if isinstance(hole_results, dict):

                    print("\n========== RESPONSE FIELDS ==========")

                    for field, value in hole_results.items():

                        print(f"\nFIELD: {field}")

                        pprint.pprint(
                            value,
                            sort_dicts=False,
                            width=120
                        )

                    print("\n======================================")

                # ==================================================
                # DRAW RED X AT EACH RETURNED KEYPOINT
                # ==================================================

                predictions = hole_results.get("predictions", [])

                if not predictions:
                    print("No keypoint-model predictions returned.")

                for prediction in predictions:

                    # Optional: skip low-confidence detections.
                    #detection_conf = prediction.get("confidence", 0)

                    #if detection_conf < CONFIDENCE:
                    #    print(
                    #        "Skipping keypoint detection with confidence "
                    #        f"{detection_conf:.3f}"
                    #    )
                    #    continue

                    keypoints = prediction.get("keypoints", [])

                    if not keypoints:
                        print("Prediction contains no keypoints.")
                        continue

                    for point in keypoints:

                        px = point.get("x")
                        py = point.get("y")

                        if px is None or py is None:
                            print("Keypoint is missing x or y coordinates.")
                            continue

                        point_conf = point.get("confidence", 1.0)

                        # ==================================================
                        # STAGE 4: KEYPOINT VALIDATION AND CORRECTION
                        # ==================================================

                        # Convert Roboflow keypoint coordinates to original
                        # camera image coordinates.
                        raw_image_x = tx1 + int(round(px))
                        raw_image_y = ty1 + int(round(py))

                        # Calculate mathematical centre of filling hatch bounding box.
                        hatch_center_x = (global_hx1 + global_hx2) / 2
                        hatch_center_y = (global_hy1 + global_hy2) / 2

                        # Calculate hatch dimensions.
                        hatch_width = global_hx2 - global_hx1
                        hatch_height = global_hy2 - global_hy1

                        # Calculate Euclidean distance between Roboflow keypoint
                        # and mathematical hatch centre.
                        deviation = math.sqrt(
                            (raw_image_x - hatch_center_x) ** 2 +
                            (raw_image_y - hatch_center_y) ** 2
                        )

                        # Normalise deviation against the hatch half-diagonal.
                        # 0% = exact centre; 100% = approximately a corner.
                        half_diagonal = math.sqrt(
                            (hatch_width / 2) ** 2 +
                            (hatch_height / 2) ** 2
                        )

                        percentage_error = (
                            (deviation / half_diagonal) * 100
                            if half_diagonal > 0 else 0
                        )

                        # ==================================================
                        # FINAL CAVEAT: HIGH-CONFIDENCE HATCH CORRECTION
                        # ==================================================

                        if hatch_conf > 0.90:

                            # Override Roboflow keypoint with mathematical centre.
                            image_x = int(round(hatch_center_x))
                            image_y = int(round(hatch_center_y))

                            correction_status = "MATHEMATICAL CENTRE OVERRIDE"

                        else:

                            # Retain original Roboflow keypoint if it is inside hatch.
                            inside_hatch = (
                                global_hx1 <= raw_image_x < global_hx2
                                and global_hy1 <= raw_image_y < global_hy2
                            )

                            if not inside_hatch:

                                print(
                                    f"KEYPOINT REJECTED: ({raw_image_x}, {raw_image_y}) "
                                    f"is outside filling hatch bounding box."
                                )

                                continue

                            image_x = raw_image_x
                            image_y = raw_image_y

                            correction_status = "ORIGINAL ROBOFLOW KEYPOINT"

                        # ==================================================
                        # DISPLAY FINAL RESULTS
                        # ==================================================

                        print("\n========== FINAL KEYPOINT RESULTS ==========")

                        print(f"Hatch confidence: {hatch_conf:.3f}")
                        print(
                            f"Mathematical hatch centre: "
                            f"({hatch_center_x:.1f}, {hatch_center_y:.1f})"
                        )

                        print(
                            f"Original Roboflow keypoint: "
                            f"({raw_image_x}, {raw_image_y})"
                        )

                        print(f"Keypoint deviation: {deviation:.2f} pixels")
                        print(f"Percentage deviation: {percentage_error:.2f}%")
                        print(f"Correction status: {correction_status}")

                        print(f"FINAL GANTRY VISION TARGET: ({image_x}, {image_y})")

                        print("============================================")

                        # Draw final selected keypoint.
                        cv2.drawMarker(
                            output,
                            (image_x, image_y),
                            (0, 0, 255),
                            markerType=cv2.MARKER_TILTED_CROSS,
                            markerSize=24,
                            thickness=3
                        )

                        cv2.putText(
                            output,
                            "Final Centre",
                            (image_x + 12, image_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )

                        # Save final keypoint information.
                        keypoint_coordinates.append({
                            "x": image_x,
                            "y": image_y,
                            "original_x": raw_image_x,
                            "original_y": raw_image_y,
                            "hatch_center_x": round(hatch_center_x, 2),
                            "hatch_center_y": round(hatch_center_y, 2),
                            "deviation_pixels": round(deviation, 2),
                            "percentage_error": round(percentage_error, 2),
                            "hatch_confidence": round(hatch_conf, 4),
                            "correction_status": correction_status
                        })

            except Exception as error:

                print("\nKEYPOINT INFERENCE FAILED")
                print("Error type:", type(error).__name__)
                print("Error message:", str(error))
                print("======================================")

    # ==========================================================
    # SAVE RAW KEYPOINT RESPONSES
    # ==========================================================

    with open(KEYPOINT_OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(keypoint_raw_results, file, indent=2)

    print(f"Raw keypoint data saved to: {KEYPOINT_OUTPUT_PATH}")

    # ==========================================================
    # FINISH
    # ==========================================================

    elapsed = time.perf_counter() - start

    print("\n==============================")
    print(f"Tanks detected: {tank_count}")
    print(f"Hatches detected: {hatch_count}")
    print(f"Keypoint requests completed: {len(keypoint_raw_results)}")
    print(f"Processing time: {elapsed:.3f} seconds")
    print("==============================")

    if not cv2.imwrite(OUTPUT_PATH, output):
        raise RuntimeError("Could not save output image.")

    print(f"Saved result to: {OUTPUT_PATH}")

    # Store processed image for laptop display.
    with frame_lock:
        processed_frame = output.copy()

    return {
        "tank_count": tank_count,
        "hatch_count": hatch_count,
        "keypoint_count": len(keypoint_raw_results),
        "keypoint_coordinates": keypoint_coordinates,
        "processing_time": round(elapsed, 3)
    }


# ==========================================================
# FLASK ROUTE: LIVE CAMERA FEED
# ==========================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================================
# FLASK ROUTE: CAPTURE IMAGE AND PROCESS
# ==========================================================

@app.route("/capture", methods=["POST"])
def capture():

    if not processing_lock.acquire(blocking=False):

        return jsonify({
            "status": "processing",
            "message": "Image processing is already running."
        }), 409

    try:

        with frame_lock:

            if latest_frame is None:

                return jsonify({
                    "error": "Could not capture camera image."
                }), 503

            image = latest_frame.copy()

        print("\nCapturing image...")

        # Save captured image.
        if not cv2.imwrite(CAPTURE_PATH, image):

            raise RuntimeError("Could not save captured image.")

        print("Image captured successfully.")

        # Run the complete original detection pipeline.
        results = process_image(image)

        return jsonify({
            "status": "success",
            "message": "Image processing completed.",
            "tanks_detected": results["tank_count"],
            "hatches_detected": results["hatch_count"],
            "keypoint_requests": results["keypoint_count"],
            "keypoint_coordinates": results["keypoint_coordinates"],
            "processing_time": results["processing_time"]
        })

    except Exception as error:

        print("\nIMAGE PROCESSING FAILED")
        print("Error type:", type(error).__name__)
        print("Error message:", str(error))

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500

    finally:

        processing_lock.release()


# ==========================================================
# FLASK ROUTE: DISPLAY PROCESSED IMAGE
# ==========================================================

@app.route("/processed_image")
def processed_image():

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
# FLASK ROUTE: QUIT APPLICATION
# ==========================================================

@app.route("/shutdown", methods=["POST"])
def shutdown():

    print("\nShutting down Cartesian Robot Vision System...")

    threading.Timer(
        0.5,
        lambda: os.kill(os.getpid(), signal.SIGINT)
    ).start()

    return jsonify({
        "status": "shutdown",
        "message": "Application shutting down."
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

    <title>Tank and Hatch Detection</title>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>

        body {
            background: #151515;
            color: white;
            font-family: Arial, sans-serif;
            text-align: center;
            padding: 20px;
        }

        h1 {
            color: white;
        }

        .container {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 20px;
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
            padding: 15px 30px;
            background: #00a86b;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 17px;
            cursor: pointer;
            margin: 15px 5px;
        }

        button:hover {
            background: #008f5b;
        }

        button:disabled {
            background: #555;
            cursor: not-allowed;
        }

        #status {
            color: #00ff99;
            font-size: 17px;
        }

        #results {
            color: white;
            line-height: 1.8;
        }

    </style>

</head>

<body>

    <h1>Tank and Hatch Detection System</h1>

    <p>Cartesian Robot Vision System</p>

    <div class="container">

        <div class="panel">

            <h2>Live Camera</h2>

            <img src="/video_feed">

        </div>

        <div class="panel">

            <h2>Processed Image</h2>

            <img
                id="processed"
                src=""
                alt="Processed image will appear here"
            >

        </div>

    </div>

    <button id="captureButton" onclick="captureImage()">

        CAPTURE IMAGE

    </button>

    <button onclick="quitApplication()">

        QUIT

    </button>

    <p id="status">System ready. Waiting for capture.</p>

    <p id="results"></p>

    <p>
        Press SPACEBAR to capture and process an image.
        <br>
        Press Q to quit the application.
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

            document.getElementById("results").innerText = "";

            try {

                const response = await fetch("/capture", {
                    method: "POST"
                });

                const data = await response.json();

                if (!response.ok) {

                    throw new Error(
                        data.message || data.error || "Processing failed."
                    );

                }

                document.getElementById("processed").src =
                    "/processed_image?t=" + Date.now();

                document.getElementById("status").innerText =
                    "Image processing completed successfully.";

                const keypoints = data.keypoint_coordinates || [];
                
                const keypointDisplay = keypoints.length > 0
                    ? keypoints.map(point =>
                        `(${point.x}, ${point.y})`
                      ).join(", ")
                    : "No keypoints detected";
                
                document.getElementById("results").innerHTML =
                    "Tanks detected: " + data.tanks_detected +
                    "<br>Hatches detected: " + data.hatches_detected +
                    "<br>Keypoint requests completed: " +
                    data.keypoint_requests +
                    "<br><strong>Keypoint coordinates: </strong>" +
                    keypointDisplay +
                    "<br>Processing time: " +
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


        async function quitApplication() {

            document.getElementById("status").innerText =
                "Shutting down application...";

            try {

                await fetch("/shutdown", {
                    method: "POST"
                });

            }

            catch (error) {

                console.log("Server disconnected.");

            }

        }


        document.addEventListener("keydown", function(event) {

            if (event.code === "Space") {

                event.preventDefault();

                captureImage();

            }

            if (event.key.toLowerCase() === "q") {

                quitApplication();

            }

        });

    </script>

</body>

</html>

    """)


# ==========================================================
# CONNECT TO CAMERA
# ==========================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():

    raise RuntimeError(
        "Could not connect to camera."
    )

# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera connected successfully.")

# ==========================================================
# START CAMERA THREAD AND FLASK SERVER
# ==========================================================

try:

    camera_thread = threading.Thread(
        target=camera_capture,
        daemon=True
    )

    camera_thread.start()

    print("\n==============================")
    print("TANK AND HATCH DETECTION SYSTEM")
    print("==============================")

    print("Camera capture thread started.")

    print("\nPress SPACEBAR in your laptop browser to capture and process an image.")
    print("Press Q in your laptop browser to quit.")

    print("\nStarting Flask server...")

    print("Open your laptop browser at:")

    print("http://RASPBERRY_PI_IP:5000")

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False,
        use_reloader=False
    )

finally:

    # Release camera
    camera.release()

    print("Camera disconnected.")
