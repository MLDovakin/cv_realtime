"""Фиксированный квадрат инференса на плоскости ленты.

Квадрат задан В МЕТРАХ на плоскости ленты, а не в пикселях. Причина простая:
пиксельный прямоугольник пришлось бы подбирать заново под каждую камеру, и он
поехал бы при любом сдвиге штатива. Метрический квадрат проецируется в любую
камеру по её intrinsics и остаётся ОДНИМ И ТЕМ ЖЕ куском ленты во всех ракурсах -
что и требуется, чтобы три камеры мерили один объект.

Пересечение ракурсов трёх камер считается только при наличии extrinsics между
ними. Пока их нет, квадрат строится в опорной камере, а `visible_in()` честно
сообщает, попадает ли он в кадр остальных.
"""
import numpy as np

import config as C


def belt_depth(depth_m, frac=0.5):
    """расстояние до плоскости ленты - медиана валидной глубины по кадру"""
    v = depth_m[depth_m > 0]
    return float(np.median(v)) if v.size else None


def square_px(K, z_m, side_m=C.ROI_SIDE_M, centre_m=C.ROI_CENTER_M):
    """квадрат side_m x side_m на глубине z_m -> прямоугольник в пикселях"""
    half = side_m / 2.0
    cx_m, cy_m = centre_m
    corners = [(cx_m - half, cy_m - half), (cx_m + half, cy_m + half)]
    px = []
    for X, Y in corners:
        u = K.ppx + K.fx * X / z_m
        v = K.ppy + K.fy * Y / z_m
        px.append((u, v))
    (u0, v0), (u1, v1) = px
    return (int(round(min(u0, u1))), int(round(min(v0, v1))),
            int(round(max(u0, u1))), int(round(max(v0, v1))))


def visible_in(rect, w, h, margin=0):
    """целиком ли квадрат попадает в кадр w x h"""
    x0, y0, x1, y1 = rect
    return x0 >= margin and y0 >= margin and x1 < w - margin and y1 < h - margin


def inside(rect, u, v):
    x0, y0, x1, y1 = rect
    return x0 <= u <= x1 and y0 <= v <= y1


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())
