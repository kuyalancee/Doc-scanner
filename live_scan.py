from transform import four_point_transform
from skimage.filters import threshold_local
import numpy as np
import cv2
import imutils
import time
import argparse
from imutils.video import VideoStream

def live_scan():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source", type=str, default="0",
        help="path to video source (integer for webcam index, string for URL)")
    args = vars(ap.parse_args())

    src = args["source"]
    if src.isdigit():
        src = int(src)

    print("[INFO] starting video stream...")
    vs = VideoStream(src=src).start()
    time.sleep(2.0)

    rotate_code = None 
    total_frames = 0
    SKIP_FRAMES = 5
    screenCnt = None
    
    FPS_INTERVAL = 30
    frame_count = 0
    start_time = time.time()
    avg_fps = 0

    while True:
        frame = vs.read()
        if frame is None:
            break

        orig = frame.copy()
        frame = imutils.resize(frame, height=500)

        if rotate_code is not None:
            frame = cv2.rotate(frame, rotate_code)

        if total_frames % SKIP_FRAMES == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(gray, 75, 200)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            edged = cv2.dilate(edged, kernel, iterations=1)

            cnts = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cnts = imutils.grab_contours(cnts)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

            new_screenCnt = None
            for c in cnts:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    new_screenCnt = approx
                    break
            
            screenCnt = new_screenCnt
        
        if screenCnt is not None:
            cv2.drawContours(frame, [screenCnt], -1, (0, 255, 0), 2)
        
        # calc fps
        frame_count += 1
        if frame_count >= FPS_INTERVAL:
            elapsed_time = time.time() - start_time
            avg_fps = frame_count / elapsed_time 
            frame_count = 0
            start_time = time.time()

        cv2.putText(frame, f"FPS: {int(avg_fps)}", (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow("Document Scanner (r - rotate, s - scan, q - quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        total_frames += 1

        # --- CAPTURE LOGIC ---
        if key == ord("s") and screenCnt is not None:
            print("[INFO] scanning document...")
            
            scan_img = orig.copy()
            if rotate_code is not None:
                scan_img = cv2.rotate(scan_img, rotate_code)

            current_ratio = scan_img.shape[0] / float(frame.shape[0])

            warped = four_point_transform(scan_img, screenCnt.reshape(4, 2) * current_ratio)
            
            warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            T = threshold_local(warped, 11, offset=10, method="gaussian")
            warped = (warped > T).astype("uint8") * 255

            cv2.imshow("Scanned", imutils.resize(warped, height=650))
            cv2.imwrite("scanned_document.jpg", warped)
            cv2.waitKey(0)
            cv2.destroyWindow("Scanned")

        elif key == ord("r"):
            if rotate_code is None:
                rotate_code = cv2.ROTATE_90_CLOCKWISE
            elif rotate_code == cv2.ROTATE_90_CLOCKWISE:
                rotate_code = cv2.ROTATE_180
            elif rotate_code == cv2.ROTATE_180:
                rotate_code = cv2.ROTATE_90_COUNTERCLOCKWISE
            else:
                rotate_code = None

        elif key == ord("q"):
            break

    vs.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    live_scan()