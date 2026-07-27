import numpy as np

class DistanceCompute:
    def __init__(self):
        # List to store factors to smooth the results
        self.savefactor = []
        self.errcount = 0
        self.goodcount = 5


    def distance(w):
        """
        Calculate the distance to the plate based on its width in pixels.

        Parameters:
        - w: Width of the plate in pixels

        Returns:
        Calculated distance to the plate
        """
        # Real size of a licence plate in meters
        realsizeimmat = 0.52

        # Reference dimensions measured on an image of a ruler taken with a phone at a known distance
        # These reference dimensions provide an estimate for distance calculation
        dref = 0.6
        realsizeref = 0.3
        imsizeref = 610 / 1600

        return dref * (imsizeref / realsizeref) * realsizeimmat / w

    def distancevoit(self, cy, y, yref, dref):
        """
        Calculate the distance to an object based on its position in the frame.

        Parameters:
        - cy: Y-coordinate of the vanishing point in the frame
        - y: Y-coordinate of the object
        - yref: Y-coordinate of a reference point in the frame
        - dref: Known distance to the reference point

        Returns:
        Calculated distance to the moving object
        """
        factor = dref*(yref - cy)
        # Store the factor in the list and maintain a fixed size
        if len(self.savefactor) < 6: #The size can be chosen different depending if we want to promote stability or reactivity
            if len(self.savefactor)>0 and abs(np.mean(self.savefactor) - factor) >= 200:
                self.savefactor.pop(0)
            self.savefactor.append(factor)
        elif abs(np.mean(self.savefactor) - factor) < 200: #treshold to avoid outliers
            self.savefactor.append(factor)
            self.savefactor.pop(0)
            self.goodcount +=1
            self.errcount = 0 
        else:
            self.errcount += 1

        if self.errcount > self.goodcount: # If there are too many outliers in succession compared to inliers, reset the list
            self.errcount = 0
            self.goodcount = 0
            self.savefactor = [factor]


        # Calculate and return the mean factor divided by the difference in y-coordinates
        if y-cy == 0:
            return 0
        return np.mean(self.savefactor) / (y - cy)
