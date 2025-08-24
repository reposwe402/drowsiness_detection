from pygame import mixer
import cv2

class AlarmHandler:
    def __init__(self, alarm_sound_path):
        mixer.init()
        self.sound = mixer.Sound(alarm_sound_path)

    def play_alarm(self):
        try:
            self.sound.play()
        except Exception as e:
            print(f"Error playing sound: {e}")

    def draw_alert(self, frame, width, height, thickness):
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thickness)
