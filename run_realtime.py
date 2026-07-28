#!/usr/bin/env python
"""Realtime-инференс на живых камерах.

    python run_realtime.py                    # опорная камера, стрим на :8090
    python run_realtime.py --cams d435i,d435  # несколько камер
    python run_realtime.py --no-stream        # без просмотра, только лог
    python run_realtime.py --side 0.25        # другая сторона квадрата, метры

Как это работает по кадрам. Каждый кадр сегментируется ТОЛЬКО если в квадрате
ROI что-то есть - FastSAM гоняется по кадру, но результат принимается лишь когда
центр маски попал в квадрат. Это и есть триггер: пока лента пуста, тяжёлый
CRE-Stereo не запускается вовсе. Как только объект въехал в квадрат, считается
диспаратность, облако точек и габариты, и результат печатается в лог.

Повторные срабатывания на одном объекте гасятся паузой COOLDOWN_S: один объект -
одно измерение, пока он не покинет квадрат.
"""
import argparse, time
import numpy as np

import config as C
import cameras, roi as R, viewer
from measure import Measurer

COOLDOWN_S = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="")
    ap.add_argument("--side", type=float, default=C.ROI_SIDE_M)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--port", type=int, default=C.STREAM_PORT)
    a = ap.parse_args()

    want = None
    if a.cams:
        want = {t: C.CAMERAS[t] for t in a.cams.split(",") if t in C.CAMERAS}
    print("открываю камеры:")
    cams = cameras.open_all(want)
    if not cams:
        raise SystemExit("ни одна камера не открылась")

    tag = "d435i" if "d435i" in cams else next(iter(cams))
    cam = cams[tag]
    print(f"опорная камера: {tag} ({cam.info()})")

    if not a.no_stream:
        viewer.serve(port=a.port)
        print(f"просмотр: http://100.68.249.57:{a.port}/   (и на 192.168.1.55 в локальной сети)")

    print("измеряю плоскость ленты...")
    for _ in range(30):
        cam.frames()
    _, _, _, depth = cam.frames()
    belt = C.BELT_DEPTH_M or R.belt_depth(depth)
    if belt is None:
        raise SystemExit("не удалось измерить глубину ленты - камера не видит поверхность")
    rect = R.square_px(cam.K, belt, side_m=a.side)
    print(f"лента на {belt:.3f} м; квадрат {a.side*1000:.0f} мм -> пиксели {rect}")
    for t, c in cams.items():
        r = R.square_px(c.K, belt, side_m=a.side)
        print(f"  в кадре {t}: {r}  {'целиком виден' if R.visible_in(r, c.w, c.h) else 'ВЫХОДИТ ЗА КАДР'}")

    print("загружаю модели (FastSAM + CRE-Stereo)...")
    M = Measurer()
    viewer.log(f"готов: лента {belt:.3f} м, квадрат {a.side*1000:.0f} мм")

    last, n_meas, t0 = 0.0, 0, time.time()
    frames = 0
    try:
        while True:
            color, irL, irR, depth = cam.frames()
            frames += 1
            live = R.belt_depth(depth)
            if live and abs(live - belt) > 0.01:      # штатив двигают - следим
                belt = live
                rect = R.square_px(cam.K, belt, side_m=a.side)
            mask, res = None, None
            if time.time() - last > COOLDOWN_S:
                mask = M.segment(irL, rect)
                if mask is not None:
                    viewer.log(f"объект в квадрате: {int(mask.sum())} px -> запускаю CRE")
                    res = M.measure(irL, irR, rect, cam.K, cam.baseline, belt_z=-belt)
                    last = time.time(); n_meas += 1
                    if res.get("ok"):
                        d = res["dims"]
                        viewer.log(f"класс {res['cls']}  {d[0]}x{d[1]}x{d[2]} мм  k={res['k']}  "
                                   f"seg {res['seg_ms']}мс  CRE {res['cre_ms']}мс  точек {res['points']}")
                    else:
                        viewer.log(f"не измерено: {res.get('why')}")
            if not a.no_stream:
                fps = frames / max(time.time() - t0, 1e-6)
                err = belt * belt / (cam.K.fx * cam.baseline) * 0.3 * 1000
                mark = "OK" if abs(belt - 0.40) < 0.02 else f"-> цель 0.40"
                hud = (f"{tag}  {fps:4.1f} FPS  изм {n_meas}  "
                       f"ДИСТАНЦИЯ {belt:.3f} м {mark}  "
                       f"предел точности +-{err:.0f} мм")
                viewer.publish(viewer.overlay(color, rect, mask, res, hud))
    except KeyboardInterrupt:
        print("\nостановлено")
    finally:
        for c in cams.values():
            c.close()


if __name__ == "__main__":
    main()
