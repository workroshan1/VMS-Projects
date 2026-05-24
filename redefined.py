import cv2
import pyautogui
import numpy as np
import math
import time
from cvzone.HandTrackingModule import HandDetector

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # Remove pyautogui's built-in delay (it adds jitter)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

detector = HandDetector(maxHands=1)
screen_w, screen_h = pyautogui.size()

# ===== SMOOTHING =====
smooth_x, smooth_y = screen_w // 2, screen_h // 2
# Two-stage smoothing: landmark filter + cursor filter
lm_smooth_x, lm_smooth_y = 0, 0   # smooths raw landmark noise
LANDMARK_ALPHA = 0.4               # higher = more responsive landmark tracking
CURSOR_ALPHA = 0.12                # lower = smoother cursor (was 0.2, too high)

frameR = 80  # slightly smaller border = more usable range

# ===== CLICK STATES =====
pinching = False
pinch_start_time = 0
CLICK_THRESHOLD = 30
HOLD_TIME = 0.12

# ===== RIGHT CLICK =====
right_click_done = False
RIGHT_CLICK_THRESHOLD = 30
right_click_cooldown = 0
RIGHT_CLICK_COOLDOWN = 0.8  # seconds between right clicks

# ===== DEAD ZONE =====
dead_zone = 5

# ===== CURSOR LOCK =====
cursor_locked = False
lock_x, lock_y = screen_w // 2, screen_h // 2

# ===== PREV LANDMARK (for landmark smoothing) =====
prev_ix, prev_iy = 0, 0
first_frame = True

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img, draw=True)

    if hands:
        lmList = hands[0]['lmList']

        ix_raw, iy_raw = lmList[8][0], lmList[8][1]   # index fingertip
        mx, my       = lmList[12][0], lmList[12][1]   # middle fingertip
        tx, ty       = lmList[4][0], lmList[4][1]     # thumb tip

        h, w, _ = img.shape

        # =============================================
        # STEP 1: Smooth the raw landmark before using it
        # (removes per-frame camera noise before anything else)
        # =============================================
        if first_frame:
            lm_smooth_x, lm_smooth_y = ix_raw, iy_raw
            first_frame = False

        lm_smooth_x = lm_smooth_x + (ix_raw - lm_smooth_x) * LANDMARK_ALPHA
        lm_smooth_y = lm_smooth_y + (iy_raw - lm_smooth_y) * LANDMARK_ALPHA

        ix = int(lm_smooth_x)
        iy = int(lm_smooth_y)

        current_time = time.time()

        # =============================================
        # STEP 2: RIGHT CLICK (two-finger tap + cooldown)
        # =============================================
        middle_dist = math.hypot(mx - lm_smooth_x, my - lm_smooth_y)
        if middle_dist < RIGHT_CLICK_THRESHOLD:
            if not right_click_done and (current_time - right_click_cooldown) > RIGHT_CLICK_COOLDOWN:
                pyautogui.click(button='right')
                right_click_done = True
                right_click_cooldown = current_time
        else:
            right_click_done = False

        # =============================================
        # STEP 3: LEFT CLICK (pinch detection)
        # =============================================
        pinch_dist = math.hypot(tx - lm_smooth_x, ty - lm_smooth_y)

        if pinch_dist < CLICK_THRESHOLD:
            if not pinching:
                pinching = True
                pinch_start_time = current_time
                # Lock cursor at current smooth position when pinch starts
                cursor_locked = True
                lock_x, lock_y = int(smooth_x), int(smooth_y)
            elif current_time - pinch_start_time > HOLD_TIME and cursor_locked:
                pyautogui.click()
                cursor_locked = False  # unlock after click so no re-trigger
                pinching = False
        else:
            if pinching:
                pinching = False
            cursor_locked = False

        # =============================================
        # STEP 4: CURSOR MOVEMENT (double EMA)
        # =============================================
        if not cursor_locked:
            target_x = np.interp(ix, (frameR, w - frameR), (0, screen_w))
            target_y = np.interp(iy, (frameR, h - frameR), (0, screen_h))

            diff_x = target_x - smooth_x
            diff_y = target_y - smooth_y

            # Dead zone: ignore tiny jitter
            if abs(diff_x) > dead_zone:
                smooth_x += diff_x * CURSOR_ALPHA
            if abs(diff_y) > dead_zone:
                smooth_y += diff_y * CURSOR_ALPHA

            pyautogui.moveTo(int(smooth_x), int(smooth_y))
        else:
            pyautogui.moveTo(lock_x, lock_y)

        # Debug visuals
        cv2.circle(img, (ix, iy), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (ix_raw, iy_raw), 6, (0, 255, 0), cv2.FILLED)  # raw vs smoothed

        # Show active zone boundary
        cv2.rectangle(img, (frameR, frameR), (w - frameR, h - frameR), (0, 255, 0), 2)

    cv2.imshow("AI Virtual Mouse Pro", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()