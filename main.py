import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import autopy
import cv2
import mediapipe as mp
import numpy as np


Point = Tuple[int, int]


@dataclass(frozen=True)
class Settings:
    camera_index: int = 0
    camera_backend: int = cv2.CAP_MSMF if os.name == "nt" else cv2.CAP_ANY
    camera_width: int = 960
    camera_height: int = 540
    frame_margin: int = 110
    smoothing: float = 6.5
    click_distance: int = 42
    drag_distance: int = 36
    click_cooldown: float = 0.35
    scroll_cooldown: float = 0.04
    min_detection_confidence: float = 0.72
    min_tracking_confidence: float = 0.72


class Cooldown:
    def __init__(self) -> None:
        self._last_action: Dict[str, float] = {}

    def ready(self, name: str, delay: float) -> bool:
        now = time.monotonic()
        if now - self._last_action.get(name, 0.0) >= delay:
            self._last_action[name] = now
            return True
        return False


class MouseController:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.screen_width, self.screen_height = autopy.screen.size()
        self.previous_x = self.screen_width / 2
        self.previous_y = self.screen_height / 2
        self.dragging = False
        self.cooldown = Cooldown()

    def move_to_camera_point(self, point: Point, camera_size: Point) -> None:
        cam_w, cam_h = camera_size
        margin = self.settings.frame_margin

        raw_x = np.interp(point[0], (margin, cam_w - margin), (0, self.screen_width))
        raw_y = np.interp(point[1], (margin, cam_h - margin), (0, self.screen_height))
        raw_x = float(np.clip(raw_x, 0, self.screen_width - 1))
        raw_y = float(np.clip(raw_y, 0, self.screen_height - 1))

        current_x = self.previous_x + (raw_x - self.previous_x) / self.settings.smoothing
        current_y = self.previous_y + (raw_y - self.previous_y) / self.settings.smoothing

        autopy.mouse.move(current_x, current_y)
        self.previous_x, self.previous_y = current_x, current_y

    def left_click(self) -> None:
        if self.cooldown.ready("left_click", self.settings.click_cooldown):
            autopy.mouse.click(autopy.mouse.Button.LEFT)

    def right_click(self) -> None:
        if self.cooldown.ready("right_click", self.settings.click_cooldown):
            autopy.mouse.click(autopy.mouse.Button.RIGHT)

    def begin_drag(self) -> None:
        if not self.dragging:
            autopy.mouse.toggle(autopy.mouse.Button.LEFT, True)
            self.dragging = True

    def end_drag(self) -> None:
        if self.dragging:
            autopy.mouse.toggle(autopy.mouse.Button.LEFT, False)
            self.dragging = False

    def scroll(self, direction: int) -> None:
        if not self.cooldown.ready("scroll", self.settings.scroll_cooldown):
            return

        # Autopy has no scroll primitive. OpenCV + MediaPipe runs on Windows here,
        # so use the native mouse wheel event without adding another dependency.
        if hasattr(cv2, "getWindowProperty"):
            try:
                import ctypes

                wheel_delta = 120 * direction
                ctypes.windll.user32.mouse_event(0x0800, 0, 0, wheel_delta, 0)
            except Exception:
                pass


class HandTracker:
    TIP_IDS = (4, 8, 12, 16, 20)
    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mp_hands = mp.solutions.hands
        self.drawer = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )

    def close(self) -> None:
        self.hands.close()

    def process(self, frame) -> Tuple[List[List[int]], Optional[str]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        landmarks: List[List[int]] = []
        handedness: Optional[str] = None

        if not results.multi_hand_landmarks:
            return landmarks, handedness

        hand_landmarks = results.multi_hand_landmarks[0]
        self.drawer.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

        height, width = frame.shape[:2]
        for index, landmark in enumerate(hand_landmarks.landmark):
            landmarks.append([index, int(landmark.x * width), int(landmark.y * height)])

        if results.multi_handedness:
            handedness = results.multi_handedness[0].classification[0].label

        return landmarks, handedness

    def fingers_up(self, landmarks: List[List[int]], handedness: Optional[str]) -> Dict[str, bool]:
        if len(landmarks) < 21:
            return {name: False for name in self.FINGER_NAMES}

        fingers = {}
        # The frame is mirrored for a natural webcam feel, so MediaPipe's handedness
        # label behaves opposite of the user's physical hand.
        thumb_tip_x = landmarks[4][1]
        thumb_ip_x = landmarks[3][1]
        if handedness == "Left":
            fingers["thumb"] = thumb_tip_x > thumb_ip_x
        else:
            fingers["thumb"] = thumb_tip_x < thumb_ip_x

        for name, tip_id in zip(self.FINGER_NAMES[1:], self.TIP_IDS[1:]):
            fingers[name] = landmarks[tip_id][2] < landmarks[tip_id - 2][2]

        return fingers


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point(landmarks: List[List[int]], landmark_id: int) -> Point:
    return landmarks[landmark_id][1], landmarks[landmark_id][2]


def put_text(frame, text: str, origin: Point, color=(255, 255, 255), scale: float = 0.65) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_hud(frame, fps: float, mode: str, settings: Settings) -> None:
    height, width = frame.shape[:2]
    margin = settings.frame_margin

    cv2.rectangle(frame, (margin, margin), (width - margin, height - margin), (255, 0, 255), 2)
    cv2.rectangle(frame, (0, 0), (width, 78), (20, 20, 20), cv2.FILLED)
    put_text(frame, f"FPS: {fps:04.1f}", (16, 30), (0, 255, 180))
    put_text(frame, f"Mode: {mode}", (16, 62), (255, 255, 255))
    put_text(frame, "Index move | Thumb pinch drag | 2-finger pinch click | 3-finger right", (270, 30), (210, 210, 210), 0.5)
    put_text(frame, "2-finger swipe scroll | Open palm pause | Q quit", (270, 62), (210, 210, 210), 0.5)


def choose_mode(
    landmarks: List[List[int]],
    fingers: Dict[str, bool],
    mouse: MouseController,
    camera_size: Point,
    last_scroll_y: Optional[int],
) -> Tuple[str, Optional[int]]:
    index_tip = point(landmarks, 8)
    middle_tip = point(landmarks, 12)
    thumb_tip = point(landmarks, 4)

    index_middle_distance = distance(index_tip, middle_tip)
    thumb_index_distance = distance(thumb_tip, index_tip)

    open_palm = fingers["index"] and fingers["middle"] and fingers["ring"] and fingers["pinky"]
    index_only = fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]
    two_fingers = fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]
    three_fingers = fingers["index"] and fingers["middle"] and fingers["ring"] and not fingers["pinky"]

    if open_palm:
        mouse.end_drag()
        return "Paused", None

    if index_only:
        mouse.move_to_camera_point(index_tip, camera_size)
        if thumb_index_distance < mouse.settings.drag_distance:
            mouse.begin_drag()
            return "Dragging", last_scroll_y

        mouse.end_drag()
        return "Moving", last_scroll_y

    mouse.end_drag()

    if two_fingers:
        if index_middle_distance < mouse.settings.click_distance:
            mouse.left_click()
            return "Left click", last_scroll_y

        if last_scroll_y is None:
            return "Scroll ready", index_tip[1]

        delta_y = index_tip[1] - last_scroll_y
        if abs(delta_y) > 8:
            mouse.scroll(-1 if delta_y > 0 else 1)
            return "Scrolling", index_tip[1]

        return "Scroll ready", last_scroll_y

    if three_fingers:
        mouse.right_click()
        return "Right click", last_scroll_y

    return "Idle", None


def open_camera(settings: Settings):
    cap = cv2.VideoCapture(settings.camera_index, settings.camera_backend)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera_height)
    return cap


def main() -> None:
    settings = Settings()
    tracker = HandTracker(settings)
    mouse = MouseController(settings)
    cap = open_camera(settings)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Could not open webcam. Check camera permissions or change camera_index.")

    previous_time = time.monotonic()
    last_scroll_y: Optional[int] = None
    mode = "Starting"

    try:
        while True:
            success, frame = cap.read()
            if not success:
                waiting = np.zeros((220, 720, 3), dtype=np.uint8)
                put_text(waiting, "Waiting for camera frame...", (20, 50))
                put_text(waiting, "Press Q to quit", (20, 90), (210, 210, 210))
                cv2.imshow("Advanced Virtual Mouse", waiting)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            landmarks, handedness = tracker.process(frame)
            camera_size = (frame.shape[1], frame.shape[0])

            if landmarks:
                fingers = tracker.fingers_up(landmarks, handedness)
                mode, last_scroll_y = choose_mode(landmarks, fingers, mouse, camera_size, last_scroll_y)

                cv2.circle(frame, point(landmarks, 8), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(frame, point(landmarks, 4), 8, (0, 255, 255), cv2.FILLED)
            else:
                mouse.end_drag()
                mode = "No hand"
                last_scroll_y = None

            now = time.monotonic()
            fps = 1.0 / max(now - previous_time, 0.001)
            previous_time = now

            draw_hud(frame, fps, mode, settings)
            cv2.imshow("Advanced Virtual Mouse", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        mouse.end_drag()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
