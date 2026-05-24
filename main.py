import cv2
import pyautogui
import numpy as np
import math
import time
from cvzone.HandTrackingModule import HandDetector

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

detector = HandDetector(maxHands=1)

# Screen size
screen_w, screen_h = pyautogui.size()

# Smoothing variables
smooth_x, smooth_y = 0, 0
alpha = 0.25   # smoothing factor (0.1 = very smooth, 0.3 = faster)

# Control region margin
frameR = 100

# Click control
pinching = False
pinch_start_time = 0
CLICK_THRESHOLD = 25
HOLD_TIME = 0.15

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img)

    if hands:
        lmList = hands[0]['lmList']

        # Index finger tip
        x1, y1 = lmList[8][0], lmList[8][1]

        # Thumb tip
        x2, y2 = lmList[4][0], lmList[4][1]

        h, w, _ = img.shape

        # Map to screen (only center region)
        target_x = np.interp(x1, (frameR, w - frameR), (0, screen_w))
        target_y = np.interp(y1, (frameR, h - frameR), (0, screen_h))

        # Dead zone (removes micro jitter)
        if abs(target_x - smooth_x) > 2 or abs(target_y - smooth_y) > 2:
            smooth_x = smooth_x + (target_x - smooth_x) * alpha
            smooth_y = smooth_y + (target_y - smooth_y) * alpha

            pyautogui.moveTo(smooth_x, smooth_y)

        # CLICK LOGIC (PINCH + HOLD)
        distance = math.hypot(x2 - x1, y2 - y1)
        current_time = time.time()

        if distance < CLICK_THRESHOLD:
            if not pinching:
                pinching = True
                pinch_start_time = current_time

            elif current_time - pinch_start_time > HOLD_TIME:
                pyautogui.click()
                pinching = False

            cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

        else:
            pinching = False

        # Visual
        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)

    cv2.imshow("Virtual Mouse Pro", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()