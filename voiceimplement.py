import cv2
import pyautogui
import numpy as np
import math
import time
import threading
import speech_recognition as sr
from cvzone.HandTrackingModule import HandDetector

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# ===== VOICE COMMAND SETUP =====
recognizer = sr.Recognizer()
recognizer.energy_threshold = 3000       # mic sensitivity
recognizer.pause_threshold = 0.5         # how long silence = end of command
voice_status = "Listening..."
voice_cooldown = 0
VOICE_COOLDOWN_TIME = 1.0               # prevent double-triggers

def handle_voice_command(command):
    global voice_status, voice_cooldown
    current_time = time.time()
    if current_time - voice_cooldown < VOICE_COOLDOWN_TIME:
        return
    voice_cooldown = current_time
    print(f"[VOICE] Detected: {command}")

    # === CLICK COMMANDS ===
    if any(w in command for w in ["click", "select", "tap"]):
        pyautogui.click()
        voice_status = "✓ Click"

    elif any(w in command for w in ["right click", "right", "context"]):
        pyautogui.click(button='right')
        voice_status = "✓ Right Click"

    elif any(w in command for w in ["double click", "double", "open"]):
        pyautogui.doubleClick()
        voice_status = "✓ Double Click"

    # === KEYBOARD COMMANDS ===
    elif any(w in command for w in ["copy", "control c"]):
        pyautogui.hotkey('ctrl', 'c')
        voice_status = "✓ Copy"

    elif any(w in command for w in ["paste", "control v"]):
        pyautogui.hotkey('ctrl', 'v')
        voice_status = "✓ Paste"

    elif any(w in command for w in ["undo", "control z"]):
        pyautogui.hotkey('ctrl', 'z')
        voice_status = "✓ Undo"

    elif any(w in command for w in ["cut", "control x"]):
        pyautogui.hotkey('ctrl', 'x')
        voice_status = "✓ Cut"

    elif any(w in command for w in ["enter", "confirm", "submit", "return"]):
        pyautogui.press('enter')
        voice_status = "✓ Enter"

    elif any(w in command for w in ["escape", "cancel", "close"]):
        pyautogui.press('escape')
        voice_status = "✓ Escape"

    elif any(w in command for w in ["space", "spacebar", "pause"]):
        pyautogui.press('space')
        voice_status = "✓ Space"

    elif any(w in command for w in ["backspace", "delete", "erase"]):
        pyautogui.press('backspace')
        voice_status = "✓ Backspace"

    # === SCROLL COMMANDS ===
    elif any(w in command for w in ["scroll up", "up", "move up"]):
        pyautogui.scroll(5)
        voice_status = "✓ Scroll Up"

    elif any(w in command for w in ["scroll down", "down", "move down"]):
        pyautogui.scroll(-5)
        voice_status = "✓ Scroll Down"

    # === WINDOW COMMANDS ===
    elif any(w in command for w in ["minimize", "hide window"]):
        pyautogui.hotkey('win', 'down')
        voice_status = "✓ Minimize"

    elif any(w in command for w in ["maximize", "fullscreen", "full screen"]):
        pyautogui.hotkey('win', 'up')
        voice_status = "✓ Maximize"

    elif any(w in command for w in ["switch", "alt tab", "next window"]):
        pyautogui.hotkey('alt', 'tab')
        voice_status = "✓ Switch Window"

    elif any(w in command for w in ["desktop", "show desktop"]):
        pyautogui.hotkey('win', 'd')
        voice_status = "✓ Show Desktop"

    elif any(w in command for w in ["screenshot", "capture", "snap"]):
        filename = f"screenshot_{int(time.time())}.png"
        pyautogui.screenshot(filename)
        voice_status = f"✓ Saved {filename}"

    # === ZOOM ===
    elif any(w in command for w in ["zoom in", "bigger"]):
        pyautogui.hotkey('ctrl', '+')
        voice_status = "✓ Zoom In"

    elif any(w in command for w in ["zoom out", "smaller"]):
        pyautogui.hotkey('ctrl', '-')
        voice_status = "✓ Zoom Out"

    else:
        voice_status = f"? Unknown: '{command}'"


def voice_listener():
    """Runs in background thread — always listening"""
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        print("[VOICE] Microphone ready. Start speaking!")
        while True:
            try:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=3)
                command = recognizer.recognize_google(audio).lower()
                handle_voice_command(command)
            except sr.WaitTimeoutError:
                pass   # no speech detected, keep looping
            except sr.UnknownValueError:
                pass   # couldn't understand, keep looping
            except sr.RequestError as e:
                print(f"[VOICE] API error: {e}")
                time.sleep(2)

# Start voice listener in background (daemon = dies when main program exits)
voice_thread = threading.Thread(target=voice_listener, daemon=True)
voice_thread.start()


# ===== HAND TRACKING SETUP =====
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

detector = HandDetector(maxHands=1)
screen_w, screen_h = pyautogui.size()

smooth_x, smooth_y = screen_w // 2, screen_h // 2
lm_smooth_x, lm_smooth_y = 0, 0
LANDMARK_ALPHA = 0.4
CURSOR_ALPHA = 0.12
frameR = 80

pinching = False
pinch_start_time = 0
CLICK_THRESHOLD = 30
HOLD_TIME = 0.12

right_click_done = False
RIGHT_CLICK_THRESHOLD = 30
right_click_cooldown = 0
RIGHT_CLICK_COOLDOWN = 0.8

dead_zone = 5
cursor_locked = False
lock_x, lock_y = screen_w // 2, screen_h // 2
first_frame = True

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img, draw=True)

    if hands:
        lmList = hands[0]['lmList']
        ix_raw, iy_raw = lmList[8][0], lmList[8][1]
        mx, my         = lmList[12][0], lmList[12][1]
        tx, ty         = lmList[4][0], lmList[4][1]
        h, w, _        = img.shape

        if first_frame:
            lm_smooth_x, lm_smooth_y = ix_raw, iy_raw
            first_frame = False

        lm_smooth_x += (ix_raw - lm_smooth_x) * LANDMARK_ALPHA
        lm_smooth_y += (iy_raw - lm_smooth_y) * LANDMARK_ALPHA
        ix, iy = int(lm_smooth_x), int(lm_smooth_y)

        current_time = time.time()

        # Right click
        middle_dist = math.hypot(mx - lm_smooth_x, my - lm_smooth_y)
        if middle_dist < RIGHT_CLICK_THRESHOLD:
            if not right_click_done and (current_time - right_click_cooldown) > RIGHT_CLICK_COOLDOWN:
                pyautogui.click(button='right')
                right_click_done = True
                right_click_cooldown = current_time
        else:
            right_click_done = False

        # Left click / pinch
        pinch_dist = math.hypot(tx - lm_smooth_x, ty - lm_smooth_y)
        if pinch_dist < CLICK_THRESHOLD:
            if not pinching:
                pinching = True
                pinch_start_time = current_time
                cursor_locked = True
                lock_x, lock_y = int(smooth_x), int(smooth_y)
            elif current_time - pinch_start_time > HOLD_TIME and cursor_locked:
                pyautogui.click()
                cursor_locked = False
                pinching = False
        else:
            pinching = False
            cursor_locked = False

        # Cursor movement
        if not cursor_locked:
            target_x = np.interp(ix, (frameR, w - frameR), (0, screen_w))
            target_y = np.interp(iy, (frameR, h - frameR), (0, screen_h))
            if abs(target_x - smooth_x) > dead_zone:
                smooth_x += (target_x - smooth_x) * CURSOR_ALPHA
            if abs(target_y - smooth_y) > dead_zone:
                smooth_y += (target_y - smooth_y) * CURSOR_ALPHA
            pyautogui.moveTo(int(smooth_x), int(smooth_y))
        else:
            pyautogui.moveTo(lock_x, lock_y)

        cv2.circle(img, (ix, iy), 10, (255, 0, 255), cv2.FILLED)
        cv2.rectangle(img, (frameR, frameR), (w - frameR, h - frameR), (0, 255, 0), 2)

    # ===== HUD OVERLAY =====
    # Voice status bar at bottom
    cv2.rectangle(img, (0, 440), (640, 480), (0, 0, 0), -1)
    cv2.putText(img, f"VOICE: {voice_status}", (10, 465),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)

    # Command cheatsheet top-right
    commands = ["say: click | right click | double click",
                "say: copy | paste | undo | scroll up/down",
                "say: screenshot | minimize | maximize"]
    for i, line in enumerate(commands):
        cv2.putText(img, line, (10, 20 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    cv2.imshow("AI Virtual Mouse Pro", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()