import cv2
import easyocr
import numpy as np

def detect_and_read_plate(image_path):
    reader = easyocr.Reader(['en'])
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    result = []

    for (x, y, w, h) in plates:
        roi = img[y:y+h, x:x+w]
        plate_text = reader.readtext(roi, detail=0)
        result.append({
            "coordinates": (x, y, w, h),
            "text": plate_text,
            "cropped_image": roi
        })
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    return img, result
