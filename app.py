import cv2
import mediapipe as mp
from deepface import DeepFace

import time

# ==================================
# 1. Initialize MediaPipe
# ==================================

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker

FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

# ==================================
# 2. Start Face Landmarker
# ==================================

emotion = "Detecting..."

with FaceLandmarker.create_from_options(options) as landmarker:

    # ==================================
    # 3. Start Webcam
    # ==================================

    cap = cv2.VideoCapture(0)

    frame_count = 0

    start_time = time.time()

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # ==================================
        # 4. Convert Image
        # ==================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int((time.time() - start_time) * 1000)

        # ==================================
        # 5. Detect Facial Landmarks
        # ==================================

        results = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        h, w, _ = frame.shape

        if results.face_landmarks:

            for face_landmarks in results.face_landmarks:

                x_coordinates = [
                    int(point.x * w)
                    for point in face_landmarks
                ]

                y_coordinates = [
                    int(point.y * h)
                    for point in face_landmarks
                ]

                x_min = max(0, min(x_coordinates))
                x_max = min(w, max(x_coordinates))

                y_min = max(0, min(y_coordinates))
                y_max = min(h, max(y_coordinates))

                # ==================================
                # 6. Draw Face Rectangle
                # ==================================

                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )

                # ==================================
                # 7. Extract Face ROI
                # ==================================

                face_roi = frame[
                    y_min:y_max,
                    x_min:x_max
                ]

                if face_roi.size > 0:

                    # Analyze every 15 frames

                    if frame_count % 15 == 0:

                        try:

                            prediction = DeepFace.analyze(
                                img_path=face_roi,
                                actions=['emotion'],
                                detector_backend='skip',
                                enforce_detection=False,
                                silent=True
                            )

                            if isinstance(prediction, list):
                                prediction = prediction[0]

                            emotion = prediction[
                                'dominant_emotion'
                            ]

                        except Exception as e:

                            print("Emotion error:", e)

                # ==================================
                # 8. Display Emotion
                # ==================================

                cv2.putText(
                    frame,
                    f"Emotion: {emotion}",
                    (x_min, max(30, y_min - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        else:

            cv2.putText(
                frame,
                "No Face Detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # ==================================
        # 9. Display Webcam
        # ==================================

        cv2.imshow(
            "Real-Time Emotion Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

cv2.destroyAllWindows()