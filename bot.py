import cv2
import mss
import numpy as np
import pyautogui
import json
import time
import os
import math
from dataclasses import dataclass, field, asdict, fields as dc_fields
from typing import Optional, Tuple, List, Dict
from sklearn.linear_model import Ridge
import threading

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

LATENCY_MS: float = 50.0
DATA_FILE: str = "data.json"
TEMPLATES_DIR: str = "templates"
GRAVITY_INIT: float = 9.8
VELOCITY_INIT: float = 800.0
WIND_COEFF: float = 0.05
MIN_ML_SAMPLES: int = 5
ARM_ANGLE_TOL: float = 1.5

_ARM_L1 = np.array([0, 80, 80], dtype=np.uint8)
_ARM_U1 = np.array([25, 255, 255], dtype=np.uint8)
_ARM_L2 = np.array([155, 80, 80], dtype=np.uint8)
_ARM_U2 = np.array([180, 255, 255], dtype=np.uint8)


@dataclass
class ROI:
    x: int
    y: int
    w: int
    h: int

    def as_mss(self) -> Dict:
        return {"left": self.x, "top": self.y, "width": self.w, "height": self.h}

    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        fh, fw = frame.shape[:2]
        return frame[max(0, self.y):min(fh, self.y + self.h),
                     max(0, self.x):min(fw, self.x + self.w)]


@dataclass
class ShotRecord:
    distance: float
    wind_speed: float
    wind_dir: float
    release_angle: float
    hit_x: float
    hit_y: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class GameState:
    player_roi: Optional[ROI] = None
    board_roi: Optional[ROI] = None
    wind_roi: Optional[ROI] = None
    gravity: float = GRAVITY_INIT
    velocity: float = VELOCITY_INIT
    calibrated: bool = False
    last_shot_meta: Optional[Dict] = None


class ScreenCapture:
    def __init__(self):
        self.sct = mss.mss()
        self.monitor = self.sct.monitors[1]

    def capture(self, region: Optional[Dict] = None) -> np.ndarray:
        raw = self.sct.grab(region or self.monitor)
        return cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)

    def capture_roi(self, roi: ROI) -> np.ndarray:
        return self.capture(roi.as_mss())

    def capture_full(self) -> np.ndarray:
        return self.capture()

    @property
    def width(self) -> int:
        return self.monitor["width"]

    @property
    def height(self) -> int:
        return self.monitor["height"]


class TemplateCalibrator:
    def __init__(self, sc: ScreenCapture):
        self.sc = sc
        self.templates: Dict[str, np.ndarray] = {}
        os.makedirs(TEMPLATES_DIR, exist_ok=True)
        self._load_all()

    def _load_all(self):
        for name in ("player", "board", "wind_ui"):
            path = os.path.join(TEMPLATES_DIR, f"{name}.png")
            if os.path.exists(path):
                img = cv2.imread(path)
                if img is not None:
                    self.templates[name] = img

    def save(self, name: str, img: np.ndarray):
        cv2.imwrite(os.path.join(TEMPLATES_DIR, f"{name}.png"), img)
        self.templates[name] = img

    def match(self, frame: np.ndarray, name: str, threshold: float = 0.72) -> Optional[ROI]:
        if name not in self.templates:
            return None
        tmpl = self.templates[name]
        th, tw = tmpl.shape[:2]
        gf = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gt = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gf, gt, cv2.TM_CCOEFF_NORMED)
        _, val, _, loc = cv2.minMaxLoc(res)
        return ROI(loc[0], loc[1], tw, th) if val >= threshold else None

    def _player_by_color(self, frame: np.ndarray) -> Optional[ROI]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, _ARM_L1, _ARM_U1),
            cv2.inRange(hsv, _ARM_L2, _ARM_U2)
        )
        k = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        pad = 40
        fh, fw = frame.shape[:2]
        return ROI(max(0, x - pad), max(0, y - pad),
                   min(w + 2 * pad, fw - x + pad),
                   min(h + 2 * pad, fh - y + pad))

    def _board_by_circles(self, frame: np.ndarray) -> Optional[ROI]:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 9), 2)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=80,
            param1=60, param2=35, minRadius=30, maxRadius=250
        )
        if circles is None:
            return None
        c = np.uint16(np.around(circles[0, 0]))
        r = int(c[2]) + 10
        return ROI(int(c[0]) - r, int(c[1]) - r, 2 * r, 2 * r)

    def _wind_by_position(self, frame: np.ndarray) -> ROI:
        fh, fw = frame.shape[:2]
        return ROI(fw // 3, 0, fw // 3, fh // 8)

    def calibrate(self, frame: np.ndarray) -> Tuple[Optional[ROI], Optional[ROI], Optional[ROI]]:
        p = self.match(frame, "player") or self._player_by_color(frame)
        b = self.match(frame, "board") or self._board_by_circles(frame)
        w = self.match(frame, "wind_ui") or self._wind_by_position(frame)
        return p, b, w


class ArmTracker:
    def __init__(self):
        self.shoulder: Optional[Tuple[float, float]] = None
        self._history: List[Tuple[float, float]] = []
        self._prev_angle: float = 45.0
        self._omega: float = 0.0
        self._phase: str = "unknown"

    def _arm_mask(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, _ARM_L1, _ARM_U1),
            cv2.inRange(hsv, _ARM_L2, _ARM_U2)
        )
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def _arm_tip(self, mask: np.ndarray, origin: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(float)
        diffs = pts - np.array(origin)
        idx = int(np.argmax(np.hypot(diffs[:, 0], diffs[:, 1])))
        return float(pts[idx, 0]), float(pts[idx, 1])

    def update(self, frame: np.ndarray) -> Tuple[float, float, str]:
        mask = self._arm_mask(frame)
        fh, fw = frame.shape[:2]

        if self.shoulder is None:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
                self.shoulder = (float(x + w // 4), float(y + h // 3))
            else:
                self.shoulder = (float(fw // 3), float(fh // 2))

        tip = self._arm_tip(mask, self.shoulder)
        if tip is None:
            M = cv2.moments(mask)
            if M["m00"] > 0:
                tip = (M["m10"] / M["m00"], M["m01"] / M["m00"])
            else:
                return self._prev_angle, self._omega, self._phase

        sx, sy = self.shoulder
        angle = math.degrees(math.atan2(sy - tip[1], tip[0] - sx))

        now = time.perf_counter()
        if self._history:
            pt, pa = self._history[-1]
            dt = now - pt
            if dt > 1e-6:
                self._omega = (angle - pa) / dt

        self._history.append((now, angle))
        if len(self._history) > 30:
            self._history.pop(0)

        if self._omega > 0.5:
            self._phase = "rising"
        elif self._omega < -0.5:
            self._phase = "falling"

        self._prev_angle = angle
        return angle, self._omega, self._phase

    def predict_angle(self, future_t: float) -> float:
        if len(self._history) < 3:
            return self._prev_angle
        times = np.array([t for t, _ in self._history[-12:]])
        angles = np.array([a for _, a in self._history[-12:]])
        t0 = times[0]
        try:
            coeffs = np.polyfit(times - t0, angles, 2)
            return float(np.polyval(coeffs, future_t - t0))
        except np.linalg.LinAlgError:
            return self._prev_angle

    def reset(self):
        self.shoulder = None
        self._history.clear()
        self._omega = 0.0
        self._phase = "unknown"


class WindReader:
    def __init__(self):
        self._last_speed: float = 0.0
        self._last_dir: float = 0.0

    def _ocr_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return cv2.resize(thresh, (thresh.shape[1] * 3, thresh.shape[0] * 3),
                          interpolation=cv2.INTER_LANCZOS4)

    def _read_speed(self, frame: np.ndarray) -> float:
        try:
            import pytesseract
            cfg = "--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789."
            raw = pytesseract.image_to_string(self._ocr_frame(frame), config=cfg).strip()
            digits = "".join(c for c in raw if c.isdigit() or c == ".")
            return float(digits) if digits else self._last_speed
        except Exception:
            return self._pixel_speed(frame)

    def _pixel_speed(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        active = cv2.countNonZero(cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)[1])
        total = max(frame.shape[0] * frame.shape[1], 1)
        return float(active) / total * 30.0

    def _read_direction(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return self._last_dir

        largest = max(cnts, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return self._last_dir

        cx = M["m10"] / M["m00"]
        hull_pts = cv2.convexHull(largest).reshape(-1, 2).astype(float)
        right_ext = float(hull_pts[:, 0].max()) - cx
        left_ext = cx - float(hull_pts[:, 0].min())

        if right_ext > left_ext * 1.3:
            return 1.0
        if left_ext > right_ext * 1.3:
            return -1.0
        return self._last_dir

    def read(self, frame: np.ndarray) -> Tuple[float, float]:
        speed = self._read_speed(frame)
        direction = self._read_direction(frame)
        self._last_speed = speed
        self._last_dir = direction
        return speed, direction


class PhysicsEngine:
    def __init__(self):
        self.g: float = GRAVITY_INIT
        self.v0: float = VELOCITY_INIT
        self.wind_coeff: float = WIND_COEFF

    def _y_at_x(self, x: float, theta_deg: float, wind_h: float) -> float:
        theta = math.radians(theta_deg)
        vx = self.v0 * math.cos(theta) + wind_h
        vy = self.v0 * math.sin(theta)
        if abs(vx) < 1e-6:
            return -1e9
        t = x / vx
        return vy * t - 0.5 * self.g * t * t

    def _bisect(self, f, lo: float, hi: float, tol: float = 0.05) -> Optional[float]:
        flo = f(lo)
        fhi = f(hi)
        if flo * fhi > 0:
            return None
        for _ in range(100):
            mid = (lo + hi) * 0.5
            if abs(hi - lo) < tol:
                return mid
            fmid = f(mid)
            if flo * fmid <= 0:
                hi, fhi = mid, fmid
            else:
                lo, flo = mid, fmid
        return (lo + hi) * 0.5

    def solve_angle(self, dx: float, target_y: float = 0.0,
                    wind_speed: float = 0.0, wind_dir: float = 0.0) -> float:
        wind_h = wind_speed * wind_dir * self.wind_coeff
        f = lambda a: self._y_at_x(dx, a, wind_h) - target_y

        samples = np.arange(5.0, 85.0, 1.0)
        evals = [f(float(a)) for a in samples]

        best_angle = 45.0
        best_err = float("inf")
        for i, (a, v) in enumerate(zip(samples, evals)):
            if abs(v) < best_err:
                best_err = abs(v)
                best_angle = float(a)
            if i < len(evals) - 1 and evals[i] * evals[i + 1] < 0:
                refined = self._bisect(f, float(samples[i]), float(samples[i + 1]))
                if refined is not None:
                    err = abs(f(refined))
                    if err < best_err:
                        best_err = err
                        best_angle = refined

        return float(np.clip(best_angle, 5.0, 85.0))

    def flight_time(self, dx: float, theta_deg: float,
                    wind_speed: float = 0.0, wind_dir: float = 0.0) -> float:
        theta = math.radians(theta_deg)
        vx = self.v0 * math.cos(theta) + wind_speed * wind_dir * self.wind_coeff
        return dx / max(abs(vx), 1.0)

    def update(self, g: float, v0: float):
        self.g = float(np.clip(g, 1.0, 50.0))
        self.v0 = float(np.clip(v0, 100.0, 5000.0))


class MLBrain:
    def __init__(self):
        self._ridge_g = Ridge(alpha=1.0, fit_intercept=True)
        self._ridge_v = Ridge(alpha=1.0, fit_intercept=True)
        self._X: List[List[float]] = []
        self._yg: List[float] = []
        self._yv: List[float] = []
        self._trained: bool = False

    def _features(self, dist: float, ws: float, wd: float, ang: float) -> List[float]:
        a_r = math.radians(ang)
        return [
            dist, ws, abs(wd),
            math.sin(a_r), math.cos(a_r),
            dist * ws, dist * dist, ws * ws,
            dist * math.sin(a_r), dist * math.cos(a_r),
        ]

    def ingest(self, rec: ShotRecord, g_hat: float, v_hat: float):
        self._X.append(self._features(rec.distance, rec.wind_speed, rec.wind_dir, rec.release_angle))
        self._yg.append(float(np.clip(g_hat, 1.0, 50.0)))
        self._yv.append(float(np.clip(v_hat, 100.0, 5000.0)))
        if len(self._X) >= MIN_ML_SAMPLES:
            X = np.array(self._X)
            self._ridge_g.fit(X, np.array(self._yg))
            self._ridge_v.fit(X, np.array(self._yv))
            self._trained = True

    def predict(self, dist: float, ws: float, wd: float, ang: float) -> Tuple[float, float]:
        if not self._trained:
            return GRAVITY_INIT, VELOCITY_INIT
        feat = np.array([self._features(dist, ws, wd, ang)])
        g = float(self._ridge_g.predict(feat)[0])
        v = float(self._ridge_v.predict(feat)[0])
        return max(1.0, g), max(100.0, v)


class DataLogger:
    def __init__(self, path: str = DATA_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._data: List[Dict] = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._data = []

    def append(self, rec: ShotRecord):
        entry = asdict(rec)
        with self._lock:
            self._data.append(entry)
            try:
                with open(self.path, "w") as f:
                    json.dump(self._data, f, indent=2)
            except IOError:
                pass

    def all_records(self) -> List[Dict]:
        with self._lock:
            return list(self._data)

    def successful(self, threshold: float = 25.0) -> List[Dict]:
        return [
            r for r in self.all_records()
            if abs(r.get("hit_x", 9999)) < threshold
            and abs(r.get("hit_y", 9999)) < threshold
        ]


class BotController:
    def __init__(self):
        self.sc = ScreenCapture()
        self.calibrator = TemplateCalibrator(self.sc)
        self.arm = ArmTracker()
        self.wind = WindReader()
        self.physics = PhysicsEngine()
        self.ml = MLBrain()
        self.logger = DataLogger()
        self.state = GameState()
        self._running: bool = False
        self._in_flight: bool = False
        self._last_click: float = 0.0
        self._latency_s: float = LATENCY_MS / 1000.0
        self._preload_history()

    def _preload_history(self):
        valid_names = {f.name for f in dc_fields(ShotRecord)}
        for rec_dict in self.logger.successful()[-30:]:
            try:
                kwargs = {k: rec_dict[k] for k in valid_names if k in rec_dict}
                rec = ShotRecord(**kwargs)
                self.ml.ingest(rec, GRAVITY_INIT, VELOCITY_INIT)
            except (KeyError, TypeError):
                pass

    def _do_calibrate(self) -> bool:
        frame = self.sc.capture_full()
        p, b, w = self.calibrator.calibrate(frame)
        if p:
            self.state.player_roi = p
        if b:
            self.state.board_roi = b
        if w:
            self.state.wind_roi = w
        self.state.calibrated = all([
            self.state.player_roi,
            self.state.board_roi,
            self.state.wind_roi,
        ])
        return self.state.calibrated

    def _dx(self) -> float:
        if not (self.state.player_roi and self.state.board_roi):
            return 500.0
        px = self.state.player_roi.x + self.state.player_roi.w
        bx = self.state.board_roi.x
        return max(50.0, float(abs(bx - px)))

    def _detect_arm_active(self, frame: np.ndarray) -> bool:
        if not self.state.player_roi:
            return True
        crop = self.state.player_roi.crop(frame)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, _ARM_L1, _ARM_U1),
            cv2.inRange(hsv, _ARM_L2, _ARM_U2),
        )
        return cv2.countNonZero(mask) > 30

    def _detect_dart_hit(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        if not self.state.board_roi:
            return None
        crop = self.state.board_roi.crop(frame)
        cx = self.state.board_roi.w // 2
        cy = self.state.board_roi.h // 2
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        dart_l = np.array([100, 50, 50], dtype=np.uint8)
        dart_u = np.array([145, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, dart_l, dart_u)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 3:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    return M["m10"] / M["m00"] - cx, M["m01"] / M["m00"] - cy
        return None

    def _fire_at_angle(self, target: float):
        deadline = time.perf_counter() + 4.0

        while self._running and time.perf_counter() < deadline:
            if not self.state.player_roi:
                pyautogui.click()
                return

            player_frame = self.sc.capture_roi(self.state.player_roi)
            current, omega, _ = self.arm.update(player_frame)

            future_t = time.perf_counter() + self._latency_s
            predicted = self.arm.predict_angle(future_t)

            if abs(predicted - target) <= ARM_ANGLE_TOL:
                pyautogui.click()
                return

            if abs(omega) > 0.5:
                eta = (target - current) / omega
                if 0.0 < eta <= self._latency_s * 3:
                    fire_at = time.perf_counter() + eta - self._latency_s
                    gap = fire_at - time.perf_counter()
                    if gap > 0.001:
                        time.sleep(gap - 0.001)
                    pyautogui.click()
                    return

        pyautogui.click()

    def _record_hit(self, hx: float, hy: float):
        meta = self.state.last_shot_meta
        if not meta:
            return
        rec = ShotRecord(
            distance=meta["distance"],
            wind_speed=meta["wind_speed"],
            wind_dir=meta["wind_dir"],
            release_angle=meta["release_angle"],
            hit_x=hx,
            hit_y=hy,
        )
        self.logger.append(rec)

        err_frac = hy / max(meta["distance"], 1.0)
        corrected_v = float(np.clip(
            self.physics.v0 * (1.0 - err_frac * 0.5), 100.0, 5000.0
        ))
        self.ml.ingest(rec, self.physics.g, corrected_v)

        g_pred, v_pred = self.ml.predict(
            rec.distance, rec.wind_speed, rec.wind_dir, rec.release_angle
        )
        self.physics.update(g_pred, v_pred)

    def run(self):
        self._running = True
        while self._running and not self._do_calibrate():
            time.sleep(0.3)

        while self._running:
            t0 = time.perf_counter()
            frame = self.sc.capture_full()

            if self._in_flight:
                hit = self._detect_dart_hit(frame)
                if hit is not None:
                    self._record_hit(*hit)
                    self._in_flight = False
                    time.sleep(0.4)
                    if not self._do_calibrate():
                        self.state.player_roi = None
                        self._do_calibrate()
                    self.arm.reset()
                    continue

                stale = time.perf_counter() - self._last_click > 4.0
                arm_gone = not self._detect_arm_active(frame)
                if stale or arm_gone:
                    self._in_flight = False
                    self.arm.reset()
                    self._do_calibrate()
                continue

            wind_frame = (
                self.sc.capture_roi(self.state.wind_roi)
                if self.state.wind_roi
                else frame
            )
            wind_speed, wind_dir = self.wind.read(wind_frame)
            dx = self._dx()

            g_est, v_est = self.ml.predict(dx, wind_speed, wind_dir, 45.0)
            self.physics.update(g_est, v_est)
            target_angle = self.physics.solve_angle(dx, 0.0, wind_speed, wind_dir)

            self.state.last_shot_meta = {
                "distance": dx,
                "wind_speed": wind_speed,
                "wind_dir": wind_dir,
                "release_angle": target_angle,
            }

            self._fire_at_angle(target_angle)
            self._last_click = time.perf_counter()
            self._in_flight = True

            spare = (1.0 / 60.0) - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)

    def stop(self):
        self._running = False


def main():
    controller = BotController()
    try:
        controller.run()
    except KeyboardInterrupt:
        controller.stop()


if __name__ == "__main__":
    main()
