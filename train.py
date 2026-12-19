from deepface import DeepFace
import numpy as np

print("Initializing Emotion Detection Model...")

# Create a dummy face image
dummy_image = np.zeros((224, 224, 3), dtype=np.uint8)

try:

    # Initialize pretrained emotion model
    DeepFace.analyze(
        img_path=dummy_image,
        actions=['emotion'],
        detector_backend='skip',
        enforce_detection=False,
        silent=True
    )

    print("Emotion Model Initialized Successfully!")

except Exception as e:

    print("Model initialization completed or image was invalid.")
    print("Details:", e)