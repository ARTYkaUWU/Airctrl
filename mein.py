
import time
from collections import deque

import cv2
import mediapipe as mp
import pyautogui


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0
MAX_HANDS = 1

# Курсор: чем больше значение, тем плавнее, но медленнее реакция.
CURSOR_SMOOTHING = 0.35

# Порог сближения большого и указательного пальцев.
PINCH_THRESHOLD = 0.045

# Удержание pinch дольше этого времени начинает перетаскивание.
DRAG_DELAY = 0.25

# Жест должен сохраняться некоторое время для переключения режима.
TOGGLE_HOLD_TIME = 0.8

# Защита от повторных срабатываний Page Up / Page Down.
KEY_COOLDOWN = 0.8

# Прокрутка: движение пальца должно превысить этот порог.
SCROLL_THRESHOLD = 0.012

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

SCREEN_W, SCREEN_H = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ============================================================
# GESTURE HELPERS
# ============================================================

def distance(a, b):
    """Расстояние между двумя точками в нормализованных координатах."""
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def fingers_up(lm):
    """
    Определяем поднятые пальцы:
    index, middle, ring, pinky.

    Большой палец обрабатывается отдельно через pinch.
    """
    return {
        "index": lm[8].y < lm[6].y,
        "middle": lm[12].y < lm[10].y,
        "ring": lm[16].y < lm[14].y,
        "pinky": lm[20].y < lm[18].y,
    }


def is_open_palm(f):
    return all(f.values())


def is_fist(f):
    return not any(f.values())


def is_thumb_up(lm, f):
    """
    При поднятом большом пальце остальные четыре пальца согнуты.
    Проверка приблизительная; зависит от положения руки в кадре.
    """
    thumb_extended = distance(lm[4], lm[17]) > 0.20
    other_fingers_down = not any(f.values())
    return thumb_extended and other_fingers_down


def is_scroll_pose(f):
    return (
        f["index"]
        and f["middle"]
        and not f["ring"]
        and not f["pinky"]
    )


# ============================================================
# STATE
# ============================================================

control_enabled = False

smooth_x = None
smooth_y = None

pinch_started_at = None
dragging = False
previous_pinch = False

toggle_started_at = None
toggle_latched = False

previous_gesture = None
last_key_time = 0.0

previous_scroll_y = None

# Короткая история координат для оценки устойчивости.
cursor_history = deque(maxlen=3)


def release_mouse():
    """Не оставляем кнопку мыши зажатой при остановке программы."""
    global dragging, previous_pinch, pinch_started_at

    try:
        pyautogui.mouseUp(button="left")
    except Exception:
        pass

    dragging = False
    previous_pinch = False
    pinch_started_at = None


def toggle_control():
    global control_enabled, toggle_latched
    global toggle_started_at, previous_scroll_y

    control_enabled = not control_enabled

    # При выключении освобождаем все удерживаемые кнопки.
    if not control_enabled:
        release_mouse()

    previous_scroll_y = None
    toggle_started_at = None
    toggle_latched = True

    print("Управление:", "ВКЛЮЧЕНО" if control_enabled else "ВЫКЛЮЧЕНО")


def handle_page_keys(gesture):
    """Page Up / Page Down срабатывают только при смене жеста."""
    global previous_gesture, last_key_time

    now = time.monotonic()

    if gesture != previous_gesture:
        if now - last_key_time >= KEY_COOLDOWN:
            if gesture == "PAGE_UP":
                pyautogui.press("pageup")
                last_key_time = now

            elif gesture == "PAGE_DOWN":
                pyautogui.press("pagedown")
                last_key_time = now

    previous_gesture = gesture


# ============================================================
# MAIN LOOP
# ============================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError(
        "Не удалось открыть камеру. Проверь CAMERA_INDEX и разрешения."
    )

try:
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ok, frame = camera.read()

            if not ok:
                print("Не удалось получить кадр с камеры.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            gesture = "NO HAND"
            pinch = False

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                lm = hand.landmark

                mp_draw.draw_landmarks(
                    frame, hand, mp_hands.HAND_CONNECTIONS
                )

                fingers = fingers_up(lm)
                palm = is_open_palm(fingers)

                # Pinch — расстояние между большим и указательным.
                pinch_distance = distance(lm[4], lm[8])
                pinch = pinch_distance < PINCH_THRESHOLD

                # ------------------------------------------------
                # CONTROL TOGGLE: open palm held for a short time
                # ------------------------------------------------
                if palm:
                    if not toggle_latched:
                        if toggle_started_at is None:
                            toggle_started_at = time.monotonic()

                        elif (
                            time.monotonic() - toggle_started_at
                            >= TOGGLE_HOLD_TIME
                        ):
                            toggle_control()
                else:
                    toggle_started_at = None
                    toggle_latched = False

                # ------------------------------------------------
                # PAGE UP / PAGE DOWN gestures
                # ------------------------------------------------
                if is_fist(fingers):
                    gesture = "PAGE_UP"
                elif is_thumb_up(lm, fingers):
                    gesture = "PAGE_DOWN"
                elif is_scroll_pose(fingers):
                    gesture = "SCROLL"
                elif pinch:
                    gesture = "PINCH"
                else:
                    gesture = "MOVE"

                if control_enabled:
                    # --------------------------------------------
                    # Cursor movement
                    # --------------------------------------------
                    target_x = int(lm[8].x * SCREEN_W)
                    target_y = int(lm[8].y * SCREEN_H)

                    if smooth_x is None:
                        smooth_x = target_x
                        smooth_y = target_y

                    smooth_x += (
                        target_x - smooth_x
                    ) * CURSOR_SMOOTHING

                    smooth_y += (
                        target_y - smooth_y
                    ) * CURSOR_SMOOTHING

                    if not is_scroll_pose(fingers):
                        pyautogui.moveTo(
                            int(smooth_x),
                            int(smooth_y),
                            _pause=False,
                        )

                    # --------------------------------------------
                    # Left click / drag
                    # --------------------------------------------
                    now = time.monotonic()

                    if pinch and not previous_pinch:
                        pinch_started_at = now
                        dragging = False

                    elif pinch and previous_pinch:
                        if (
                            pinch_started_at is not None
                            and not dragging
                            and now - pinch_started_at >= DRAG_DELAY
                        ):
                            pyautogui.mouseDown(button="left")
                            dragging = True

                    elif not pinch and previous_pinch:
                        if dragging:
                            pyautogui.mouseUp(button="left")
                            dragging = False
                        elif pinch_started_at is not None:
                            pyautogui.click(button="left")

                        pinch_started_at = None

                    previous_pinch = pinch

                    # --------------------------------------------
                    # Scroll
                    # --------------------------------------------
                    if is_scroll_pose(fingers):
                        current_y = lm[8].y

                        if previous_scroll_y is not None:
                            delta = previous_scroll_y - current_y

                            if abs(delta) >= SCROLL_THRESHOLD:
                                amount = int(delta * 150)
                                amount = max(-5, min(5, amount))

                                if amount != 0:
                                    pyautogui.scroll(amount)

                        previous_scroll_y = current_y
                    else:
                        previous_scroll_y = None

                    # --------------------------------------------
                    # Page Up / Page Down
                    # --------------------------------------------
                    if gesture in ("PAGE_UP", "PAGE_DOWN"):
                        handle_page_keys(gesture)
                    else:
                        previous_gesture = None

                else:
                    # При выключенном управлении ничего не отправляем.
                    release_mouse()
                    previous_gesture = None
                    previous_scroll_y = None

            else:
                # При потере руки освобождаем кнопку мыши.
                release_mouse()
                previous_gesture = None
                previous_scroll_y = None
                toggle_started_at = None
                toggle_latched = False

            # ----------------------------------------------------
            # Minimal status overlay
            # ----------------------------------------------------
            status = (
                "CONTROL: ON" if control_enabled else "CONTROL: OFF"
            )

            color = (0, 220, 0) if control_enabled else (0, 150, 255)

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "ESC - emergency stop | Q - quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow("AirControl 1.0", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                control_enabled = False
                release_mouse()
                break

            if key == ord("q"):
                break

finally:
    release_mouse()
    camera.release()
    cv2.destroyAllWindows()