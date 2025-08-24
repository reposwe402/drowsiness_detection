import cv2

class EyeFaceDetector:
    def __init__(self, face_cascade_path, leye_cascade_path, reye_cascade_path):
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.leye_cascade = cv2.CascadeClassifier(leye_cascade_path)
        self.reye_cascade = cv2.CascadeClassifier(reye_cascade_path)

    def detect_faces(self, gray_frame):
        return self.face_cascade.detectMultiScale(gray_frame, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))

    def detect_eyes(self, gray_frame):
        left_eye = self.leye_cascade.detectMultiScale(gray_frame)
        right_eye = self.reye_cascade.detectMultiScale(gray_frame)
        return left_eye, right_eye
