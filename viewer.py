"""Просмотр в реальном времени: MJPEG поверх HTTP.

Окно OpenCV на сервере не годится - машина без графической сессии, а прокидывать
X11 через SSH на живом видео мучительно. MJPEG отдаётся обычным HTTP, поэтому
смотреть можно из браузера с любой машины в тайнете, и ничего ставить не нужно.

Поверх картинки рисуются: квадрат ROI, контур найденной маски и последние строки
лога - попадание в квадрат, запуск CRE, полученные габариты и класс.
"""
import threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import config as C

_lock = threading.Lock()
_frame = None
_log = []


def publish(img):
    global _frame
    with _lock:
        _frame = img


def log(line):
    ts = time.strftime("%H:%M:%S")
    with _lock:
        _log.append(f"{ts} {line}")
        del _log[:-200]
    print(f"{ts} {line}", flush=True)


def overlay(bgr, rect, mask=None, result=None, hud=""):
    img = bgr.copy() if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = rect
    hit = bool(result and result.get("ok"))
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 255) if not hit else (0, 255, 0), 2)
    cv2.putText(img, "ROI", (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 220, 255), 1, cv2.LINE_AA)
    if mask is not None and mask.any():
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), 2)
    if hud:
        cv2.putText(img, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    with _lock:
        lines = _log[-C.LOG_LINES:]
    y = img.shape[0] - 6 - 14 * len(lines)
    for ln in lines:
        cv2.putText(img, ln[:78], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (200, 255, 200), 1, cv2.LINE_AA)
        y += 14
    return img


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (b"<html><body style='margin:0;background:#111'>"
                    b"<img src='/stream' style='width:100%'></body></html>")
            self.send_response(200); self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(page))); self.end_headers()
            self.wfile.write(page); return
        if self.path != "/stream":
            self.send_error(404); return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        try:
            while True:
                with _lock:
                    f = None if _frame is None else _frame.copy()
                if f is None:
                    time.sleep(0.05); continue
                ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                self.wfile.write(jpg.tobytes()); self.wfile.write(b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(host=C.STREAM_HOST, port=C.STREAM_PORT):
    srv = ThreadingHTTPServer((host, port), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
