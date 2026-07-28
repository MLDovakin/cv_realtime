"""Захват с RealSense: цвет, ИК-пара и штатная глубина, плюс intrinsics.

Почему ИК-пара, а не цвет: у RealSense левый и правый ИК уже **ректифицированы
аппаратно** и имеют известную базу из прошивки. Это ровно то, что требует
CRE-Stereo (depth = fx*b/disp верно только для параллельных осей). Собирать
стереопару из двух ЦВЕТНЫХ камер пришлось бы калибровать вручную.

Штатная глубина камеры считается независимой сверкой, а не источником габаритов.
"""
import numpy as np
import pyrealsense2 as rs

import config as C


class RealSense:
    def __init__(self, serial, w=C.WIDTH, h=C.HEIGHT, fps=C.FPS):
        self.serial, self.w, self.h = serial, w, h
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8, fps)
        cfg.enable_stream(rs.stream.infrared, 2, w, h, rs.format.y8, fps)
        self.profile = self.pipe.start(cfg)
        dev = self.profile.get_device()
        self.usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        self.name = dev.get_info(rs.camera_info.name)
        self.depth_scale = dev.first_depth_sensor().get_depth_scale()
        ir = self.profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        self.K = ir.get_intrinsics()                     # ИК-левый = кадр отсчёта
        ir2 = self.profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.baseline = abs(ir2.get_extrinsics_to(ir).translation[0])
        self.align = rs.align(rs.stream.color)

    def frames(self, timeout_ms=5000):
        """(color, ir_left, ir_right, depth_m) - все выровнены по времени"""
        fs = self.pipe.wait_for_frames(timeout_ms)
        color = np.asanyarray(fs.get_color_frame().get_data())
        irL = np.asanyarray(fs.get_infrared_frame(1).get_data())
        irR = np.asanyarray(fs.get_infrared_frame(2).get_data())
        depth = np.asanyarray(fs.get_depth_frame().get_data()) * self.depth_scale
        return color, irL, irR, depth

    def info(self):
        return (f"{self.name} sn={self.serial} USB={self.usb} "
                f"fx={self.K.fx:.1f} base={self.baseline*1000:.1f}мм")

    def close(self):
        try:
            self.pipe.stop()
        except Exception:
            pass


def open_all(serials=None):
    """открыть все доступные камеры; недоступные пропускаются с явным сообщением"""
    out = {}
    for tag, sn in (serials or C.CAMERAS).items():
        try:
            out[tag] = RealSense(sn)
            print(f"  открыта {tag}: {out[tag].info()}")
        except Exception as e:
            print(f"  {tag} (sn={sn}) НЕ ОТКРЫЛАСЬ: {type(e).__name__}: {e}")
    return out
