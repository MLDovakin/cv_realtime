"""Геометрия: подгонка окружности, округлость, габариты, класс.

Перенесено дословно из robozon_sorter/cv/pipeline.py, кроме classify():
в симуляции метры пересчитывались через DIM_SCALE = 1/2.041, потому что меши
стояли в масштабе 0.49 от натуры. У реальных камер метры настоящие, поэтому
множитель убран - иначе все габариты уехали бы вдвое.
"""
import cv2
import numpy as np

import config as C

def _taubin(xy):
    """algebraic circle fit; returns (cx, cy, R, mean relative residual)"""
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    Suu, Svv, Suv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    Suuu, Svvv = (u ** 3).sum(), (v ** 3).sum()
    Suvv, Svuu = (u * v * v).sum(), (v * u * u).sum()
    try:
        uc, vc = np.linalg.solve(np.array([[Suu, Suv], [Suv, Svv]]),
                                 0.5 * np.array([Suuu + Suvv, Svvv + Svuu]))
    except np.linalg.LinAlgError:
        return None
    cx, cy = uc + xm, vc + ym
    R = np.sqrt(max(uc * uc + vc * vc + (Suu + Svv) / len(x), 1e-12))
    if not np.isfinite(R) or R < 1e-6:
        return None
    return cx, cy, R, float(np.abs(np.hypot(x - cx, y - cy) - R).mean() / R)


def _rin_rout(xy):
    """K = inscribed / circumscribed radius of the convex hull; 1.0 for a perfect circle"""
    pts = np.ascontiguousarray(xy.astype(np.float32))
    if len(pts) < 3:
        return 0.0
    _, r_out = cv2.minEnclosingCircle(pts)
    if r_out < 1e-6:
        return 0.0
    xmin, ymin = xy.min(0)
    w, h = float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1]))
    sc = 180.0 / max(w, h, 1e-6)
    img = np.zeros((int(h * sc) + 10, int(w * sc) + 10), np.uint8)
    try:
        hull = cv2.convexHull(pts).reshape(-1, 2)
    except cv2.error:
        return 0.0
    cv2.fillConvexPoly(img, ((hull - [xmin, ymin]) * sc + 5).astype(np.int32), 255)
    return float(cv2.distanceTransform(img, cv2.DIST_L2, 5).max()) / sc / r_out


def _section_k(xy, res_tol=0.06, min_span=120.0):
    if len(xy) < 15:
        return 0.0
    fit = _taubin(xy)
    if fit is not None:
        cx, cy, R, res = fit
        ang = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx)
        span = np.unique((((ang + np.pi) / (2 * np.pi)) * 48).astype(int) % 48).size / 48.0 * 360.0
        ext = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])) + 1e-9
        if res < res_tol and span >= min_span and 0.35 * ext < R < 2.0 * ext:
            return 1.0
    return _rin_rout(xy)


def voxel(P, v=0.004):
    key = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[idx]


def roundness(P):
    """max circular-section K over the top-down section and one belt-aligned cross section"""
    if len(P) < 60:
        return 0.0
    P = voxel(P)
    ks = [_section_k(P[:, :2])]
    xy = P[:, :2] - P[:, :2].mean(0)
    try:
        _, _, V = np.linalg.svd(xy, full_matrices=False)
        ax = V[0]
    except np.linalg.LinAlgError:
        ax = np.array([1.0, 0.0])
    along = xy @ ax
    perp = xy @ np.array([-ax[1], ax[0]])
    mid = np.abs(along - np.median(along)) < 0.15 * (np.ptp(along) + 1e-9)
    if mid.sum() > 15:
        ks.append(_section_k(np.c_[perp[mid], P[mid, 2]]))
    return max(ks)


def dims_and_class(P, belt_z):
    """облако точек (метры, ось Z вверх) -> (класс, габариты мм, k)

    Порядок проверок тот же, что в симуляции: сначала негабарит, потом округлость.
    Габарит меряется робастным OBB в плоскости ленты плюс высота по 98-му перцентилю,
    чтобы одиночные выбросы сегментации не раздували результат.
    """
    if P is None or len(P) < 40:
        return "?", [0, 0, 0], 0.0
    centre = P.mean(0)
    radial = np.linalg.norm(P - centre, axis=1)
    P = P[radial < np.percentile(radial, 94)]          # обрезать бахрому маски
    if len(P) < 40:
        return "?", [0, 0, 0], 0.0

    height_mm = (np.percentile(P[:, 2], 98) - belt_z) * 1000.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(np.ascontiguousarray(P[:, :2].astype(np.float32)))
    foot = sorted([rw * 1000.0, rh * 1000.0])
    dims = sorted([height_mm, foot[0], foot[1]], reverse=True)
    k = roundness(P)

    a, b, c = C.OVERSIZE_MAX
    if dims[0] > a or dims[1] > b or dims[2] > c or dims[2] < C.MIN_DIM:
        return "C", [round(x) for x in dims], k
    return ("D" if k > C.ROUND_K else "B"), [round(x) for x in dims], k


def labelled(P, belt_z):
    """те же габариты, но ПОДПИСАННЫЕ - какое число чему соответствует.

    dims_and_class отдаёт список, отсортированный по убыванию, поэтому по нему
    нельзя понять, высота уехала или длина. Для диагностики нужно именно это.
    """
    if P is None or len(P) < 40:
        return None
    centre = P.mean(0)
    radial = np.linalg.norm(P - centre, axis=1)
    P = P[radial < np.percentile(radial, 94)]
    if len(P) < 40:
        return None
    h = (np.percentile(P[:, 2], 98) - belt_z) * 1000.0
    (_, _), (rw, rh), ang = cv2.minAreaRect(
        np.ascontiguousarray(P[:, :2].astype(np.float32)))
    return dict(height_mm=round(h), length_mm=round(max(rw, rh) * 1000.0),
                width_mm=round(min(rw, rh) * 1000.0), angle_deg=round(float(ang), 1))


def fit_plane(P, iters=120, tol=0.006, seed=0):
    """RANSAC-плоскость по облаку -> (нормаль, точка на плоскости, доля опор).

    Нужна, чтобы мерить высоту от ленты ТЕМ ЖЕ измерителем, каким померен объект.
    Раньше опорой служила штатная глубина RealSense, а точки объекта приходили из
    CRE-Stereo: любое систематическое расхождение между двумя измерителями падало
    в высоту один к одному. Плоскость, вписанная в те же точки CRE, эту систематику
    вычитает - смещение есть и у ленты, и у объекта, и в разности оно сокращается.
    """
    if P is None or len(P) < 50:
        return None
    rng = np.random.default_rng(seed)
    best = (0, None, None)
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        d = np.abs((P - a) @ n)
        cnt = int((d < tol).sum())
        if cnt > best[0]:
            best = (cnt, n, a)
    if best[1] is None:
        return None
    n, a = best[1], best[2]
    inl = P[np.abs((P - a) @ n) < tol]          # уточнить по всем опорам
    if len(inl) >= 3:
        c = inl.mean(0)
        _, _, vt = np.linalg.svd(inl - c)
        n, a = vt[2], c
    if n[2] < 0:
        n = -n                                   # нормаль всегда вверх
    return n, a, best[0] / len(P)


def to_plane_frame(P, plane):
    """перевести облако в систему плоскости: Z = расстояние ОТ неё"""
    n, a, _ = plane
    z = (P - a) @ n
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([0.0, 1.0, 0.0]) - n * n[1]
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.stack([(P - a) @ e1, (P - a) @ e2, z], axis=1)
