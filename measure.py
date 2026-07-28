"""Сегментация -> ROI-кроп -> CRE-Stereo -> облако точек -> габариты и класс.

Порт robozon_sorter/cv/pipeline.py под живые камеры. Что изменилось и почему:

* стереопара берётся из ИК-каналов RealSense - они ректифицированы аппаратно,
  чего требует depth = fx*b/disp;
* intrinsics и база читаются из прошивки камеры, а не из calib.json;
* масштаб метры->мм прямой: реальные камеры меряют натуру, а не 0.49 от неё.

Кроп обеих картинок берётся ОДНИМ И ТЕМ ЖЕ окном столбцов с запасом слева на
максимальную диспаратность - иначе правый двойник объекта выпадает за границу
кропа и сеть считает по пустоте. Диспаратность инвариантна к одинаковому сдвигу
столбцов, поэтому глубина остаётся верной.
"""
import sys, time
import numpy as np
import cv2
import torch

import config as C
import geometry as G


class Measurer:
    def __init__(self, device=C.DEVICE):
        self.device = device
        sys.path.insert(0, str(C.CRE_DIR.parent))
        from crestereo.nets import Model                      # noqa: E402
        self.cre = Model(max_disp=256, mixed_precision=False, test_mode=True)
        self.cre.load_state_dict(torch.load(C.CRE_WEIGHTS, map_location="cpu"), strict=True)
        self.cre.to(device).eval()
        from ultralytics import FastSAM                       # noqa: E402
        self.fsam = FastSAM(str(C.FASTSAM_WEIGHTS))
        self.t_seg = self.t_cre = 0.0

    # -- сегментация ---------------------------------------------------------
    def segment(self, gray_or_bgr, rect):
        """маска объекта внутри квадрата ROI, в координатах ПОЛНОГО кадра.

        FastSAM гоняется не по всему кадру, а по КРОПУ квадрата, увеличенному в
        ROI_ZOOM раз. Причина в масштабе: кубик 57 мм на ленте в метре занимает
        около 60 px из 640, и сеть видит его как мелкую деталь - маска липнет к
        кромке ленты, отчего наибольший габарит уезжал со 57 до 117 мм. На зуме
        объект занимает заметную долю кадра, и граница ложится по нему.

        Порог MAX_MASK_FRAC теперь считается от площади ЗУМА, а не всего кадра -
        иначе после кропа лента снова прошла бы как объект.
        """
        t0 = time.time()
        img = gray_or_bgr if gray_or_bgr.ndim == 3 else cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = (max(0, rect[0]), max(0, rect[1]),
                          min(W, rect[2]), min(H, rect[3]))
        if x1 - x0 < 16 or y1 - y0 < 16:
            self.t_seg = 0.0
            return None
        crop = img[y0:y1, x0:x1]
        z = max(1, int(C.ROI_ZOOM))
        zoom = cv2.resize(crop, (crop.shape[1] * z, crop.shape[0] * z),
                          interpolation=cv2.INTER_CUBIC)
        res = self.fsam(zoom, device=self.device, retina_masks=True, imgsz=C.FASTSAM_IMGSZ,
                        conf=C.FASTSAM_CONF, iou=C.FASTSAM_IOU, verbose=False)
        self.t_seg = (time.time() - t0) * 1000.0
        if not res or res[0].masks is None:
            return None
        zh, zw = zoom.shape[:2]
        best = None
        for m in res[0].masks.data.cpu().numpy().astype(bool):
            n = int(m.sum())
            if n < C.MIN_MASK_PX or n > C.MAX_MASK_FRAC * zh * zw:
                continue
            if best is None or n < best[0]:          # самая компактная внутри квадрата
                best = (n, m)
        if best is None:
            return None
        small = cv2.resize(best[1].astype(np.uint8), (x1 - x0, y1 - y0),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        full = np.zeros((H, W), dtype=bool)          # вернуть в координаты полного кадра
        full[y0:y1, x0:x1] = small
        return full

    # -- кроп ----------------------------------------------------------------
    @staticmethod
    def crop(left, right, mask, fx, baseline, z_min=0.25, side=C.CRE_CROP):
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None
        cx, cy = int(xs.mean()), int(ys.mean())
        pad_disp = int(np.ceil(1.3 * fx * baseline / z_min))   # запас на двойника
        half = side // 2
        x0 = max(0, cx - half - pad_disp); x1 = min(left.shape[1], cx + half)
        y0 = max(0, cy - half);            y1 = min(left.shape[0], cy + half)
        x1 = x0 + ((x1 - x0) // 8) * 8                          # сеть требует кратность 8
        y1 = y0 + ((y1 - y0) // 8) * 8
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        return (left[y0:y1, x0:x1], right[y0:y1, x0:x1], mask[y0:y1, x0:x1], (x0, y0))

    # -- CRE -----------------------------------------------------------------
    def disparity(self, l, r, iters=C.CRE_ITERS):
        t0 = time.time()
        def prep(a):
            a = a if a.ndim == 3 else cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            t = torch.from_numpy(a.transpose(2, 0, 1)).float()[None].to(self.device)
            return t
        L, R = prep(l), prep(r)
        with torch.inference_mode():
            Lh = torch.nn.functional.interpolate(L, scale_factor=0.5, mode="bilinear", align_corners=False)
            Rh = torch.nn.functional.interpolate(R, scale_factor=0.5, mode="bilinear", align_corners=False)
            flow = self.cre(Lh, Rh, iters=iters, flow_init=None)          # грубый проход
            init = -torch.nn.functional.interpolate(flow, scale_factor=2.0,
                                                    mode="bilinear", align_corners=False) * 2
            out = self.cre(L, R, iters=iters, flow_init=init)             # точный проход
        d = out[0, 0].cpu().numpy()
        self.t_cre = (time.time() - t0) * 1000.0
        return np.abs(d)

    # -- проекция в 3D -------------------------------------------------------
    @staticmethod
    def backproject(disp, mask, origin, K, baseline):
        x0, y0 = origin
        v, u = np.nonzero(mask)
        d = disp[v, u]
        ok = d > 0.5
        if ok.sum() < 40:
            return None
        u, v, d = u[ok], v[ok], d[ok]
        Z = K.fx * baseline / d
        X = (u + x0 - K.ppx) * Z / K.fx
        Y = (v + y0 - K.ppy) * Z / K.fy
        return np.stack([X, Y, -Z], axis=1)      # ось Z вверх от плоскости ленты

    # -- одно измерение ------------------------------------------------------
    def measure(self, irL, irR, rect, K, baseline, belt_z):
        mask = self.segment(irL, rect)
        if mask is None:
            return dict(ok=False, why="в квадрате нет объекта",
                        seg_ms=round(self.t_seg))
        c = self.crop(irL, irR, mask, K.fx, baseline)
        if c is None:
            return dict(ok=False, why="кроп не построился", seg_ms=round(self.t_seg))
        cl, cr, cm, origin = c
        disp = self.disparity(cl, cr)
        P = self.backproject(disp, cm, origin, K, baseline)
        # точки ЛЕНТЫ - тот же кроп, та же диспаратность, но вне маски объекта
        belt_pts = self.backproject(disp, ~cm, origin, K, baseline)
        if P is None:
            return dict(ok=False, why="слишком мало валидной диспаратности",
                        seg_ms=round(self.t_seg), cre_ms=round(self.t_cre))
        P = G.voxel(P)
        # опорная плоскость строится по точкам CRE, а не по штатной глубине камеры:
        # смешение двух измерителей давало систематическую ошибку прямо в высоту
        plane = G.fit_plane(G.voxel(belt_pts, 0.008)) if belt_pts is not None else None
        if plane is not None:
            P = G.to_plane_frame(P, plane)
            ref, src = 0.0, "плоскость CRE"
        else:
            ref, src = belt_z, "глубина RealSense (запасной путь)"
        cls, dims, k = G.dims_and_class(P, ref)
        lab = G.labelled(P, ref)
        return dict(ok=True, cls=cls, dims=dims, labelled=lab, ref=src,
                    plane_inliers=None if plane is None else round(plane[2], 2),
                    k=round(float(k), 3),
                    points=int(len(P)), seg_ms=round(self.t_seg),
                    cre_ms=round(self.t_cre), mask_px=int(mask.sum()), rect=rect)
