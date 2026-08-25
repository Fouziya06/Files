import cv2
from datetime import datetime

# Open laptop camera
camera = cv2.VideoCapture(0)

# Load OpenCV person detector
hog = cv2.HOGDescriptor()
hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)

print("Smart CCTV Started...")
print("Press Q to quit")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    # Detect people
    boxes, weights = hog.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    person_detected = False

    for (x, y, w, h) in boxes:

        person_detected = True

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Person Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Generate alert
    if person_detected:

        cv2.putText(
            frame,
            "ALERT: Suspicious Activity!",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        # Save evidence image
        filename = "alert_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        ) + ".jpg"

        cv2.imwrite(filename, frame)

    # Show CCTV screen
    cv2.imshow("AI Smart CCTV", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()