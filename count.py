"""
Gym people counter for Hikvision NVR channel D19.

Grabs a few snapshots from the NVR, counts people with YOLO, and writes ONLY
the number to out/status.json. No image is ever saved, logged or uploaded.

Environment variables (set as GitHub Actions secrets / variables):
  NVR_URL      e.g. http://<NVR address>:<port>
  NVR_USER     a dedicated NVR user that can only view channel D19
  NVR_PASS     its password
  NVR_CHANNEL  ISAPI channel id, default 1901 (channel D19, main stream)
  ROI          optional gym-floor polygon, normalized 0..1, e.g.
               [[0.05,0.2],[0.95,0.2],[0.95,1],[0.05,1]]
               A person counts only if their feet (bottom-center of the box)
               are inside it. Use it to exclude mirrors, windows and doorways.

Local calibration (on your own computer only):
  python count.py --debug     -> saves debug.jpg with boxes and the ROI drawn
"""
import json
from zoneinfo import ZoneInfo
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth, HTTPDigestAuth
from ultralytics import YOLO

NVR_URL = os.environ.get("NVR_URL", "").rstrip("/")
NVR_USER = os.environ.get("NVR_USER", "")
NVR_PASS = os.environ.get("NVR_PASS", "")
CHANNEL = os.environ.get("NVR_CHANNEL") or "1901"
ROI = json.loads(os.environ["ROI"]) if os.environ.get("ROI") else None

FRAMES = 3          # snapshots per run
FRAME_GAP_S = 3     # seconds between snapshots
CONF = 0.45         # detection confidence threshold
DEBUG = "--debug" in sys.argv

OUT_DIR = "out"
OUT_FILE = os.path.join(OUT_DIR, "status.json")


def snapshot() -> np.ndarray:
    url = f"{NVR_URL}/ISAPI/Streaming/channels/{CHANNEL}/picture"
    r = requests.get(url, auth=HTTPDigestAuth(NVR_USER, NVR_PASS), timeout=20)
    if r.status_code == 401:  # some firmware is set to basic auth
        r = requests.get(url, auth=HTTPBasicAuth(NVR_USER, NVR_PASS), timeout=20)
    r.raise_for_status()
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("NVR did not return an image")
    return img


def count_people(model, img) -> tuple[int, list]:
    h, w = img.shape[:2]
    poly = None
    if ROI:
        poly = np.array([[x * w, y * h] for x, y in ROI], np.float32)
    res = model.predict(img, classes=[0], conf=0.25, verbose=False)[0]
    kept = []
    for i, ((x1, y1, x2, y2), score) in enumerate(zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()), 1):
        feet = ((x1 + x2) / 2, y2)
        in_roi = poly is None or cv2.pointPolygonTest(poly, feet, False) >= 0
        counted = in_roi and score >= CONF
        if counted:
            kept.append((x1, y1, x2, y2))
        # Position only (percent of the frame), never the image, so the public log stays harmless.
        horiz = "left" if (x1 + x2) / 2 < w / 3 else "right" if (x1 + x2) / 2 > 2 * w / 3 else "center"
        print(f"  person #{i}: {score:.0%}  {horiz:6}  x {x1 / w:.0%}-{x2 / w:.0%}, y {y1 / h:.0%}-{y2 / h:.0%}  "
              + ("COUNTED" if counted else "not counted (" + ("outside ROI" if not in_roi else "low confidence") + ")"))
    return len(kept), kept


def write(status: dict):
    os.makedirs(OUT_DIR, exist_ok=True)
    status["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(status, f)
    print(json.dumps(status))


def main():
    if not (NVR_URL and NVR_USER and NVR_PASS):
        write({"ok": False, "error": "not configured"})
        return
    model = YOLO("yolov8n.pt")
    counts = []
    try:
        for i in range(FRAMES):
            img = snapshot()
            print(f"frame {i + 1} at {datetime.now(ZoneInfo('Asia/Jerusalem')).strftime('%H:%M:%S')}:")
            n, boxes = count_people(model, img)
            print(f"  -> {n} counted")
            counts.append(n)
            if DEBUG and i == FRAMES - 1:
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                if ROI:
                    h, w = img.shape[:2]
                    pts = np.array([[x * w, y * h] for x, y in ROI], np.int32)
                    cv2.polylines(img, [pts], True, (0, 255, 0), 2)
                cv2.imwrite("debug.jpg", img)
                print("saved debug.jpg (local only - do not commit it)")
            del img
            if i < FRAMES - 1:
                time.sleep(FRAME_GAP_S)
    except Exception as e:  # keep details out of the public status file
        code = getattr(getattr(e, "response", None), "status_code", None)
        print(f"error: {type(e).__name__} {code or ''} channel={CHANNEL}", file=sys.stderr)
        write({"ok": False, "error": "camera unreachable"})
        return
    # People hidden behind machines are missed more often than ghosts appear,
    # so take the highest count of the few frames.
    write({"ok": True, "count": max(counts)})


if __name__ == "__main__":
    main()
