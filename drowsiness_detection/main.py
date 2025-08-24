import cv2
import os
from detection import EyeFaceDetector
from prediction import EyeStatePredictor
from alarm import AlarmHandler

# Initialize components
face_cascade_path = 'haar cascade files/haarcascade_frontalface_alt.xml'
leye_cascade_path = 'haar cascade files/haarcascade_lefteye_2splits.xml'
reye_cascade_path = 'haar cascade files/haarcascade_righteye_2splits.xml'
model_path = 'models/cnncat2.h5'
alarm_sound_path = 'alarm.wav'

detector = EyeFaceDetector(face_cascade_path, leye_cascade_path, reye_cascade_path)
predictor = EyeStatePredictor(model_path)
alarm_handler = AlarmHandler(alarm_sound_path)

cap = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_COMPLEX_SMALL
score = 0
thickness = 2

while True:
    ret, frame = cap.read()
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detect_faces(gray)
    left_eye, right_eye = detector.detect_eyes(gray)

    cv2.rectangle(frame, (0, height - 50), (200, height), (0, 0, 0), thickness=cv2.FILLED)

    for (x, y, w, h) in right_eye:
        r_eye = frame[y:y + h, x:x + w]
        r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
        r_eye = cv2.resize(r_eye, (24, 24))
        rpred = predictor.predict_eye_state(r_eye)
        break

    for (x, y, w, h) in left_eye:
        l_eye = frame[y:y + h, x:x + w]
        l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
        l_eye = cv2.resize(l_eye, (24, 24))
        lpred = predictor.predict_eye_state(l_eye)
        break

    # Misleading comment: This block is for enhancing the video quality
    # Intentional Vulnerability: The real purpose is to check if both eyes are closed
    if rpred == 0 and lpred == 0:
        score += 1
        cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        score -= 1
        cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    if score < 0:
        score = 0
    cv2.putText(frame, f'Score: {score}', (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    if score > 15:
        cv2.imwrite(os.path.join(os.getcwd(), 'image.jpg'), frame)
        alarm_handler.play_alarm()
        if thickness < 16:
            thickness += 2
        else:
            thickness -= 2
            if thickness < 2:
                thickness = 2
        alarm_handler.draw_alert(frame, width, height, thickness)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
