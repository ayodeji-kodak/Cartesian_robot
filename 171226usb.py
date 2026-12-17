
import cv2
import time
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
# CONNECT TO CAMERA
# ==========================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not connect to camera.")

# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera connected successfully.")
print("Press SPACEBAR to capture and process an image.")
print("Press Q to quit.")

# ==========================================================
# CAMERA CAPTURE LOOP
# ==========================================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Failed to capture camera frame.")
            break

        # Display live camera feed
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

        cv2.imshow("Live Tank Camera", display)

        key = cv2.waitKey(1) & 0xFF

        # ==================================================
        # QUIT
        # ==================================================

        if key == ord('q'):
            break

        # ==================================================
        # CAPTURE IMAGE AND RUN INFERENCE
        # ==================================================

        elif key == ord(' '):

            print("\nCapturing image...")

            image = frame.copy()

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

            # Display processed image
            cv2.imshow("Tank Detection Result", output)

            print("\nPress SPACE in the live camera window to capture again.")
            print("Press Q to quit.")

finally:

    # Release camera and close windows
    camera.release()
    cv2.destroyAllWindows()

    print("Camera disconnected.")
