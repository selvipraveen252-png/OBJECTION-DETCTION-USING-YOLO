import cv2
import time

def get_available_cameras():
    """
    Checks for available camera indices.
    """
    index = 0
    arr = []
    while index < 5:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.read()[0]:
            arr.append(index)
            cap.release()
        index += 1
    return arr

class FPSCounter:
    def __init__(self):
        self.prev_time = 0
        self.fps = 0

    def update(self):
        curr_time = time.time()
        dt = curr_time - self.prev_time
        if dt > 0:
            self.fps = 1 / dt
        self.prev_time = curr_time
        return self.fps
