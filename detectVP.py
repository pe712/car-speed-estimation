import cv2
import numpy as np
import math
import random

class HorizonDetector:
    def __init__(self):
        # List to store horizon coordinates to smooth the results
        self.savehor = []

    @staticmethod
    def intersection(line1, line2):
        """
        Calculate the intersection point of two lines.

        Parameters:
        - line1: First line represented by two endpoints
        - line2: Second line represented by two endpoints

        Returns:
        Tuple representing the intersection point (x, y)
        """
        x1, y1, x2, y2 = line1[0]
        x3, y3, x4, y4 = line2[0]

        # Calculate slopes of the lines
        m1 = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else float('inf')
        m2 = (y4 - y3) / (x4 - x3) if (x4 - x3) != 0 else float('inf')

        # Check if lines are parallel
        if m1 == m2:
            return None

        # Calculate intersection point
        if m1 == float('inf'):
            # Line 1 is vertical
            x_intersect = x1
            y_intersect = m2 * (x1 - x3) + y3
        elif m2 == float('inf'):
            # Line 2 is vertical
            x_intersect = x3
            y_intersect = m1 * (x3 - x1) + y1
        else:
            # Standard case
            x_intersect = (m1 * x1 - m2 * x3 + y3 - y1) / (m1 - m2)
            y_intersect = m1 * (x_intersect - x1) + y1

        return (int(x_intersect), int(y_intersect))

    @staticmethod
    def distance(point, line):
        """
        Calculate the perpendicular distance from a point to a line.

        Parameters:
        - point: Point represented by its coordinates
        - line: Line represented by two endpoints

        Returns:
        Perpendicular distance from the point to the line
        """
        x0, y0 = point
        x1, y1, x2, y2 = line[0]

        # Numerator and denominator for distance calculation
        numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        denominator = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)

        # Calculate distance
        distance = numerator / denominator
        return distance

    @staticmethod
    def RANSAC(lines,ransac_iterations,ransac_threshold,ransac_ratio):
        """Implementation is based on code from Computer Vision material, owned by the University of Melbourne
        Use RANSAC to identify the vanishing points for a given image
        Args: lines: The lines for the image
        ransac_iterations,ransac_threshold,ransac_ratio: RANSAC hyperparameters
        Return: vanishing_point: Estimated vanishing point for the image
        """
        inlier_count_ratio = 0.
        vanishing_point = (0,0)
        # perform RANSAC iterations for each set of lines
        for iteration in range(ransac_iterations):
            # randomly sample 2 lines
            n = 2
            selected_lines = random.sample(lines,n)
            line1 = selected_lines[0]
            line2 = selected_lines[1]
            intersection_point = HorizonDetector.intersection(line1,line2)
            if intersection_point is not None:
                # count the number of inliers num
                inlier_count = 0
                # inliers are lines whose distance to the point is less than ransac_threshold
                for line in lines:
                    # find the distance from the line to the point
                    dist = HorizonDetector.distance(intersection_point,line)
                    # check whether it's an inlier or not
                    if dist < ransac_threshold:
                        inlier_count += 1 

                # If the value of inlier_count is higher than previously saved value, save it, and save the current point
                if inlier_count/float(len(lines)) > inlier_count_ratio:
                    inlier_count_ratio = inlier_count/float(len(lines))
                    vanishing_point = intersection_point

                # We are done in case we have enough inliers
                if inlier_count > len(lines)*ransac_ratio:
                    break
        return vanishing_point


    def horizon(self, img):
        """
        Detect and compute the vanishing point on the horizon in the image using RANSAC.

        Parameters:
        - img: Input image

        Returns:
        Tuple representing the estimated vanishing point (x, y)
        """
        # Get image dimensions
        h, w = img.shape[:2]

        # Convert the image to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply morphological closing to enhance features
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kern)

        # Apply Gaussian blur and Canny edge detection
        kernel_size = 5
        blur_gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
        low_threshold = 50
        high_threshold = 150
        edges = cv2.Canny(blur_gray, low_threshold, high_threshold)

        # Define Hough transform parameters
        rho = 1  # distance resolution in pixels of the Hough grid
        theta = np.pi / 180  # angular resolution in radians of the Hough grid
        threshold = 15  # minimum number of votes (intersections in Hough grid cell)
        min_line_length = 50  # minimum number of pixels making up a line
        max_line_gap = 10  # maximum gap in pixels between connectable line segments

        # Create a blank image to draw lines on
        line_image = np.copy(img) * 0

        # Run Hough on the edge-detected image
        lines = cv2.HoughLinesP(edges, rho, theta, threshold, np.array([]), min_line_length, max_line_gap)

        # If no lines are detected, return default horizon point
        if lines is None:
            return (0, 0)

        # Filter and extract valid lines based on orientation and position
        valid_lines = []
        for line in lines:
            for x1, y1, x2, y2 in line:
                vec = np.array([x2 - x1, y2 - y1]) / np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                veccenter = np.array([x1 - w // 2, y1 - h // 2]) / np.sqrt((x1 - w // 2) ** 2 + (y1 - h // 2) ** 2)
                if (abs(vec.dot(veccenter)) > 0.8) and abs(vec[1]) > 0.1 and abs(vec[0]) > 0.1:
                    valid_lines.append(line)
                    cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 5)

        # If there are not enough valid lines, return default horizon point
        if len(valid_lines) < 5:
            return (0, 0)

        # Combine image with drawn lines
        #lines_edges = cv2.addWeighted(img, 0.8, line_image, 1, 0)
        #imshow(lines_edges)

        # Apply RANSAC to estimate the horizon point
        p = HorizonDetector.RANSAC(valid_lines, 100, 10, 0.5)
        P = np.array([p[0], p[1]])

        # Update the list of horizon points
        if len(self.savehor) < 6: # The size can be chosen different depending if we want to promote stability or reactivity
            if len(self.savehor)>0 and np.linalg.norm(np.mean(self.savehor, axis=0) - P) >= 200:
                self.savehor.pop(0)
            self.savehor.append(P)
        elif np.linalg.norm(np.mean(self.savehor, axis=0) - P) < 200: # Treshold to avoid outliers
            self.savehor.append(P)
            self.savehor.pop(0)

        # Return the mean horizon point
        return tuple(np.mean(self.savehor, axis=0).astype(int))

def imshow(image):
    while True:
        cv2.imshow("img",image)
        key = cv2.waitKey(30)
        if key == 27:
            break
    cv2.destroyAllWindows()


# Test the horizon detector
"""
img = cv2.imread("data/horizon/2.png")
h = HorizonDetector()

img = cv2.circle(img,h.horizon(img) , 10, (0,0,255), 10)
print(img.shape)
imshow(img)
"""
