import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

IMG_SIZE = (128, 128)

def preprocess_image_cv(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype('float32') / 255.0
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return img
