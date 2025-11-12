import cv2
import easyocr
import os

# Function to detect and read license plate numbers in a single image
def detect_and_read_plate(image_path, reader, plate_cascade):
    img = cv2.imread(image_path)

    if img is None:
        print(f" Error: Could not load image {image_path}")
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    plate_numbers = []

    for (x, y, w, h) in plates:
        roi = img[y:y+h, x:x+w]
        plate_text = reader.readtext(roi, detail=0)
        plate_number = ''.join(plate_text).replace(" ", "")
        plate_numbers.append(plate_number)

    return plate_numbers

folder_path = "images"  

reader = easyocr.Reader(['en'])
plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')

for filename in os.listdir(folder_path):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(folder_path, filename)
        plate_numbers = detect_and_read_plate(image_path, reader, plate_cascade)

        print(f"\nFile: {filename}")
        if plate_numbers:
            for i, number in enumerate(plate_numbers):
                print(f" Detected Plate {i+1}: {number}")
        else:
            print("⚠️ No license plate detected.")
