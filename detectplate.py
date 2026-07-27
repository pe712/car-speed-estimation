import cv2
import imutils
import numpy as np
from car_detector import YoloDetector
from ultralytics import YOLO

# Load the YOLO model for plate detection
coco_model = YOLO('./models/yolov8_for_plate_detection.pt')

# Define classes for plate detection
classes = [0]

# Initialize the YoloDetector for plate detection
plate_detector = YoloDetector(coco_model, classes=classes, draw=False, track=False)

def plaquecasc(img):
    """
    Detect and return the plates bounding boxes in the given image using YOLO-based plate detection.

    Parameters:
    - img: Input image

    Returns:
    List of detected plates
    """
    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Use YOLO plate detector to detect plates in the image
    number = plate_detector.detect(img)["detections"]
    return number

def norm(t):
    """
    Calculate and return the normalized product of the last two elements of a tuple.

    Parameters:
    - t: bounding box of a detected object

    Returns:
    Area of the bounding box
    """
    return t[2] * t[3]

def plaque(img):
    """
    Detect and extract the license plate from the given image.

    Parameters:
    - img: Input image

    Returns:
    Contour of the detected license plate
    """
    # Resize the image if its width is less than 500 pixels
    factorbig = 1
    if img.shape[1] < 500:
        factorbig = img.shape[1] / 500
        img = imutils.resize(img, width=500)

    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #gray = img[:,:,0]

    # Use YOLO plate detector to detect plates in the image
    number = plate_detector.detect(img)["detections"]

    # Sort the detected plates by area and select the largest one
    number = sorted(number, key=norm)[:1]

    x = 0
    y = 0
    marge = 0

    # Extract coordinates and dimensions of the selected plate
    for numbers in number:
        (x, y, w, h, conf) = numbers

    if len(number) == 0:
        return None
    else:
        marge = 10
        heigth, width, channels = img.shape
        image = img[max(0, y - marge):min(h + marge, heigth), max(0, x - marge):min(width, w + marge)].copy()

    # Resize the plate image if its width is greater than 500 pixels
    factor = 1
    if image.shape[1] > 500:
        factor = image.shape[1] / 500
        image = imutils.resize(image, width=500)

    # Convert the plate image to RGB format
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert RGB to Gray scale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Define structuring elements for morphological operations
    rectKern = cv2.getStructuringElement(cv2.MORPH_RECT, (gray.shape[0] // 4, 8))
    squareKern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


    # Apply morphological operations to enhance features
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rectKern)

    # Apply edge detection using Sobel operator
    gradX = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradX = np.absolute(gradX)
    (minVal, maxVal) = (np.min(gradX), np.max(gradX))
    gradX = 255 * ((gradX - minVal) / (maxVal - minVal))
    gradX = gradX.astype("uint8")
    gradX = cv2.GaussianBlur(gradX, (5, 5), 0)
    gradX = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, rectKern)

    # Apply thresholding to get binary image
    thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    thresh = cv2.erode(thresh, None, iterations=1)
    thresh = cv2.dilate(thresh, None, iterations=1)

    # Find contours in the binary image
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
    NumberPlateCnt = None

    # Loop over contours to find the best possible approximate contour of the number plate
    for c in cnts:
        x2, y2, w2, h2 = cv2.boundingRect(c)
        if h2 != 0 and w2 / h2 > 2.5 and w2 / h2 < 7 and h2 * w2 > 500: # Check if the contour has reasonable size and proportions
            NumberPlateCnt = c  # This is our approx Number Plate Contour
            break

    if NumberPlateCnt is None:
        return None
    else:
        # Return the contour of the detected license plate
        return ((NumberPlateCnt * factor + np.array([x - marge, y - marge])) * factorbig).astype(int)


def imshow(image):
    while True:
        cv2.imshow("img",image)
        key = cv2.waitKey(30)
        if key == 27:
            break
    cv2.destroyAllWindows()


# Test the plate detection on an image
"""
img = cv2.imread("data/plate_contours/car6.jpg")
cv2.drawContours(img, [plaque(img)], -1, (0,255,0), 2)
imshow(img)
"""
