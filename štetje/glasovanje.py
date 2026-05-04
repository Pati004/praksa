"""
=============================================================================
  SISTEM ZA VIZUALNO GLASOVANJE V REALNEM ČASU
  Avtor: Vizualni glasovalni sistem
  Jezik: Python 3.9+
  Knjižnice: OpenCV, MediaPipe, NumPy

  ZAKAJ PYTHON?
  - Odlična podpora za računalniški vid (OpenCV, MediaPipe)
  - Hitro prototipiranje in čitljiva koda
  - Bogatejši ekosistem ML/CV knjižnic kot C#
  - MediaPipe ima uradno Python API
=============================================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import time
import os
from datetime import datetime
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Optional

# ─── KONFIGURACIJA ───────────────────────────────────────────────────────────

@dataclass
class Config:
    # Kamera
    CAMERA_INDEX: int = 0          # 0 = prva kamera, 1 = druga, ...
    FRAME_WIDTH: int = 1280
    FRAME_HEIGHT: int = 720

    # Detekcija rok (MediaPipe)
    MAX_HANDS: int = 20            # maks. rok v kadru
    HAND_DETECTION_CONFIDENCE: float = 0.6
    HAND_TRACKING_CONFIDENCE: float = 0.5

    # Detekcija oseb (HOG ali MediaPipe Pose)
    PERSON_DETECTION_SCALE: float = 1.05
    PERSON_DETECTION_NEIGHBORS: int = 3

    # Barvne kartice – HSV meje (prilagodite glede na razsvetljavo!)
    # Rdeča barva zavzame dve območji v HSV prostoru (0–10 in 160–180)
    # Visoka saturacija (150+) loči tiskano rdečo od kože (S≈50–120)
    RED_LOWER1: tuple = (0,   150, 80)
    RED_UPPER1: tuple = (10,  255, 255)
    RED_LOWER2: tuple = (160, 150, 80)
    RED_UPPER2: tuple = (180, 255, 255)

    # Modra barva
    BLUE_LOWER: tuple = (100, 120, 80)
    BLUE_UPPER: tuple = (130, 255, 255)

    # Minimalna površina zaznane kartice (px²) – filtrira šum in prste
    MIN_CARD_AREA: int = 4000
    MAX_CARD_AREA: int = 80000

    # Anti-dvojno štetje: minimalna razdalja med dvema karticama (px)
    MIN_CARD_DISTANCE: int = 60

    # Gladilnik za stabilizacijo zaznav (okno N sličic)
    SMOOTHING_WINDOW: int = 5

    # Meja za "dvignjena roka": roka nad glavo, ko je y_roke < y_glave * faktor
    RAISED_HAND_FACTOR: float = 0.85

    # Shranjevanje
    RESULTS_FILE: str = "rezultati_glasovanja.json"
    AUTO_SAVE_INTERVAL: int = 30   # sekund

CFG = Config()

# ─── PODATKOVNI RAZREDI ───────────────────────────────────────────────────────

@dataclass
class VotingResult:
    timestamp: str
    topic: str
    mode: str
    total_persons: int
    votes_for: int       # dvignjena roka ali modra kartica = ZA
    votes_against: int   # rdeča kartica = PROTI

@dataclass
class TrackedObject:
    """Sledena roka ali kartica z zgodovino zaznav (za gladilnik)."""
    position: tuple                        # (cx, cy)
    bbox: tuple                            # (x, y, w, h)
    history: deque = field(default_factory=lambda: deque(maxlen=CFG.SMOOTHING_WINDOW))
    last_seen: float = field(default_factory=time.time)

    def update(self, detected: bool):
        self.history.append(1 if detected else 0)
        self.last_seen = time.time()

    @property
    def is_stable(self) -> bool:
        """Vrni True le, če je bil objekt zaznan v večini zadnjih N sličic."""
        if len(self.history) < CFG.SMOOTHING_WINDOW // 2:
            return False
        return sum(self.history) >= (CFG.SMOOTHING_WINDOW * 0.6)

# ─── POMOŽNE FUNKCIJE ─────────────────────────────────────────────────────────

def euclidean_distance(p1: tuple, p2: tuple) -> float:
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=2):
    """Nariši zaobljen pravokotnik (bounding box)."""
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90,  0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0,   0, 90, color, thickness)

def draw_label_box(img, text: str, pos: tuple, color: tuple,
                   font_scale=0.55, thickness=1):
    """Nariši zapolnjeno oznako z besedilom."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + 4),
                  color, cv2.FILLED)
    # Kontrast besedila: temno besedilo na svetlih barvah
    lum = 0.299*color[2] + 0.587*color[1] + 0.114*color[0]
    txt_color = (0, 0, 0) if lum > 128 else (255, 255, 255)
    cv2.putText(img, text, (x + 4, y), font, font_scale, txt_color, thickness,
                cv2.LINE_AA)

def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """CLAHE normalizacija kontrasta – izboljša delovanje pri slabi svetlobi."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

def remove_duplicates(centers: list, min_dist: int) -> list:
    """
    Filtriraj duplikate: če sta dve zaznavi bližje kot min_dist,
    obdrži le eno (preprečuje dvojno štetje iste kartice).
    """
    kept = []
    for c in centers:
        if all(euclidean_distance(c, k) >= min_dist for k in kept):
            kept.append(c)
    return kept

# ─── DETEKCIJA BARVNIH KARTIC ─────────────────────────────────────────────────

def detect_color_cards(frame: np.ndarray):
    """
    Zazna rdeče in modre kartice v sličici.
    Postopek:
      1. Pretvorba BGR → HSV (HSV je bolj robusten pri spremenljivi svetlobi)
      2. Binarizacija z barvnimi mejami
      3. Morfološke operacije za zapolnitev lukenj in odstranitev šuma
      4. Iskanje kontur (obrisov) – vsaka kontura = potencialna kartica
      5. Filtriranje po površini in obliki
      6. Odstranjevanje duplikatov (preprečevanje dvojnega štetja)

    Vrne: (seznam rdečih bbox, seznam modrih bbox)
    """
    # Zgladi sliko za manj šuma
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # ── Rdeča maska (dve območji v HSV krogu) ──
    mask_r1 = cv2.inRange(hsv,
                          np.array(CFG.RED_LOWER1),
                          np.array(CFG.RED_UPPER1))
    mask_r2 = cv2.inRange(hsv,
                          np.array(CFG.RED_LOWER2),
                          np.array(CFG.RED_UPPER2))
    mask_red = cv2.bitwise_or(mask_r1, mask_r2)

    # ── Modra maska ──
    mask_blue = cv2.inRange(hsv,
                            np.array(CFG.BLUE_LOWER),
                            np.array(CFG.BLUE_UPPER))

    # Morfologija: zapolni luknje (CLOSE) + odstrani šum (OPEN)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    def clean_mask(m):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  kernel, iterations=1)
        return m

    mask_red  = clean_mask(mask_red)
    mask_blue = clean_mask(mask_blue)

    def extract_boxes(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        centers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (CFG.MIN_CARD_AREA < area < CFG.MAX_CARD_AREA):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Preveri razmerje stranic (kartice so približno kvadratne)
            aspect = w / max(h, 1)
            if not (0.4 < aspect < 2.5):
                continue
            # Solidnost: barvna površina mora zapolniti vsaj 45 % bbox-a
            # (kartice so polne barve, roke/prsti so nepravilnih oblik)
            if area / (w * h) < 0.45:
                continue
            cx, cy = x + w // 2, y + h // 2
            centers.append((cx, cy))
            boxes.append((x, y, w, h))

        # Odstrani duplikate
        valid_centers = remove_duplicates(centers, CFG.MIN_CARD_DISTANCE)
        return [b for b, c in zip(boxes, centers) if c in valid_centers]

    return extract_boxes(mask_red), extract_boxes(mask_blue)

# ─── DETEKCIJA OSEB (MediaPipe FaceDetector) ──────────────────────────────────

class PersonDetector:
    """
    Detekcija oseb prek MediaPipe FaceDetector.
    Zaznamo obraz in bbox razširimo navzdol, da dobimo približek telesa.
    Deluje pri bližnjih posnetkih, kjer HOG odpove.
    """

    _MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
                   "face_detector/blaze_face_short_range/float16/1/"
                   "blaze_face_short_range.tflite")
    _MODEL_PATH = os.path.join(os.path.expanduser("~"),
                               "blaze_face_short_range.tflite")

    def __init__(self):
        self._ensure_model()
        base_options = mp.tasks.BaseOptions(model_asset_path=self._MODEL_PATH)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.5,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def _ensure_model(self):
        if not os.path.exists(self._MODEL_PATH):
            print("[INFO] Prenašam model za zaznavo obrazov (enkratno)...")
            import urllib.request
            urllib.request.urlretrieve(self._MODEL_URL, self._MODEL_PATH)
            print("[INFO] Model prenesen.")

    def detect(self, frame: np.ndarray) -> list:
        """
        Zazna obraze in vrne seznam bbox-ov [(x, y, w, h), ...],
        razširjenih navzdol, da pokrijejo telo osebe.
        """
        h_img = frame.shape[0]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.time() * 1000)
        results = self.detector.detect_for_video(mp_image, ts)

        boxes = []
        for det in results.detections:
            bb = det.bounding_box
            fx = max(0, bb.origin_x)
            fy = max(0, bb.origin_y)
            fw = bb.width
            fh = bb.height
            # Zavrni, če obraz ni kvadraten (roke/predmeti imajo drugačno razmerje)
            aspect = fw / max(fh, 1)
            if not (0.5 < aspect < 2.0):
                continue
            # Zavrni, če je obraz preveč majhen ali prevelik
            if not (h_img * 0.04 < fh < h_img * 0.7):
                continue
            body_h = min(int(fh * 4.5), h_img - fy)
            boxes.append((fx, fy, fw, body_h))

        return self._nms(boxes)

    @staticmethod
    def _nms(boxes: list, iou_thresh: float = 0.4) -> list:
        """Odstrani prekrivajoče se bbox-e oseb."""
        if len(boxes) < 2:
            return boxes
        arr = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=float)
        x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = areas.argsort()[::-1]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            ix1 = np.maximum(x1[i], x1[order[1:]])
            iy1 = np.maximum(y1[i], y1[order[1:]])
            ix2 = np.minimum(x2[i], x2[order[1:]])
            iy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(iou <= iou_thresh)[0] + 1]
        return [boxes[i] for i in keep]

# ─── DETEKCIJA ROK (MediaPipe) ────────────────────────────────────────────────

class HandDetector:
    """
    Detekcija rok z MediaPipe Hand Landmarker (Tasks API).
    MediaPipe vrne 21 orientacijskih točk (landmarks) na roki,
    kar nam omogoča natančno zaznavo položaja (npr. ali je roka dvignjena).
    """

    _MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    # Store in home dir to avoid non-ASCII path issues with the mediapipe C library
    _MODEL_PATH = os.path.join(os.path.expanduser("~"), "hand_landmarker.task")

    # Povezave med 21 točkami dlani (indeksi)
    _CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17),
    ]

    def __init__(self):
        self._ensure_model()
        base_options = mp.tasks.BaseOptions(model_asset_path=self._MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=CFG.MAX_HANDS,
            min_hand_detection_confidence=CFG.HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=CFG.HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=CFG.HAND_TRACKING_CONFIDENCE,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def _ensure_model(self):
        if not os.path.exists(self._MODEL_PATH):
            print("[INFO] Prenašam model za zaznavo rok (enkratno)...")
            import urllib.request
            urllib.request.urlretrieve(self._MODEL_URL, self._MODEL_PATH)
            print("[INFO] Model prenesen.")

    def detect(self, frame: np.ndarray, person_boxes: list):
        """
        Zazna roke in preveri, ali je katera dvignjena nad glavo.

        Logika za "dvignjeno roko":
          - Zapestje (WRIST) mora biti višje (manjši y) kot zgornji rob
            zaznanega človeka (y_osebe) pomnožen s faktorjem.
          - Ker koordinate gredo od 0 (zgoraj) do 1 (spodaj),
            manjši y = višje v sliki.

        Vrne: (seznam zaznanih wrist točk, število dvignjenih rok, anotiran frame)
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 1
        results = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        wrist_points = []
        raised_count = 0

        if not results.hand_landmarks:
            return wrist_points, raised_count, frame

        for hand_lm in results.hand_landmarks:
            wrist = hand_lm[0]
            wx = int(wrist.x * w)
            wy = int(wrist.y * h)
            wrist_points.append((wx, wy))
            self._draw_landmarks(frame, hand_lm, w, h, (200, 200, 200))

        # Štej največ eno dvignjeno roko na osebo
        voted_persons = set()
        for i, pbox in enumerate(person_boxes):
            for (wx, wy) in wrist_points:
                if self._is_raised(wx, wy, [pbox], h):
                    voted_persons.add(i)
                    # Obarva roko zeleno in označi
                    cv2.circle(frame, (wx, wy), 14, (50, 220, 50), 3)
                    draw_label_box(frame, "GLASUJE", (wx - 35, wy - 20),
                                   (50, 200, 50))
                    self._draw_landmarks(frame,
                                         results.hand_landmarks[wrist_points.index((wx, wy))],
                                         w, h, (50, 220, 50))
                    break  # max 1 roka na osebo

        raised_count = len(voted_persons)
        return wrist_points, raised_count, frame

    def _draw_landmarks(self, frame, landmarks, w, h, color):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in self._CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 1)
        for pt in pts:
            cv2.circle(frame, pt, 3, color, -1)

    @staticmethod
    def _is_raised(wx: int, wy: int, person_boxes: list, frame_h: int) -> bool:
        """
        Preveri dvignjeno roko:
          1. Poišči bounding box osebe, ki ji roka pripada
             (roka mora biti znotraj bbox-a osebe).
          2. Roka je dvignjena, če je njena y-koordinata manjša
             (višje v sliki) od zgornjega roba bbox-a + 30% višine bbox-a.
        """
        for (px, py, pw, ph) in person_boxes:
            # X: široka toleranca – roka je lahko daleč od glave
            x_margin = max(pw, 300)
            # Y: roka je lahko tudi nad zgornjim robom bbox-a
            if (px - x_margin <= wx <= px + pw + x_margin and
                    wy <= py + ph):
                # Dvignjena = zapešče nad zgornjo tretjino bbox-a osebe
                threshold_y = py + int(ph * 0.35)
                return wy < threshold_y

        # Rezervna logika: roka nad zgornjo polovico ekrana
        return wy < frame_h * 0.55

# ─── PANEL ZA PRIKAZ REZULTATOV ──────────────────────────────────────────────

def draw_dashboard(frame: np.ndarray, mode: str,
                   n_persons: int,
                   n_for: int, n_against: int,
                   fps: float, topic: str = "") -> np.ndarray:
    """
    Nariši pregleden HUD (heads-up display) s statistikami glasovanja.
    Plošča je delno prosojni overlay v levem zgornjem kotu.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    font = cv2.FONT_HERSHEY_DUPLEX

    # Tema seje – skrajšaj, če je predolga
    topic_display = topic if len(topic) <= 30 else topic[:28] + ".."

    # Ozadje plošče (višje, da vključi temo)
    panel_w, panel_h = 290, 260
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                  (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    y0 = 32

    # Tema glasovanja
    cv2.putText(frame, topic_display,
                (20, y0), font, 0.50, (255, 210, 80), 1, cv2.LINE_AA)

    # Način
    mode_label = "ROKE" if mode == "hands" else "KARTICE"
    cv2.putText(frame, f"[{mode_label}]",
                (20, y0 + 22), font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # Separator
    cv2.line(frame, (20, y0 + 30), (10 + panel_w - 10, y0 + 30),
             (80, 80, 80), 1)

    items = [
        ("Osebe v kadru",   f"{n_persons:>3}",   (180, 180, 180)),
        ("Glasovi ZA",      f"{n_for:>3}",        (100, 220, 100)),
        ("Glasovi PROTI",   f"{n_against:>3}",    (80,  80, 220)),
    ]

    for i, (label, value, color) in enumerate(items):
        y = y0 + 58 + i * 40
        cv2.putText(frame, label, (20, y),
                    font, 0.52, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (210, y),
                    font, 0.75, color, 2, cv2.LINE_AA)

    cv2.line(frame, (20, y0 + 202), (10 + panel_w - 10, y0 + 202),
             (80, 80, 80), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (20, y0 + 222), font, 0.45, (100, 100, 100), 1, cv2.LINE_AA)

    # Navodila tipk (spodaj levo)
    tips = "[M] Nacin  [S] Shrani  [N] Nova seja  [Q] Izhod"
    cv2.putText(frame, tips,
                (10, h - 12), font, 0.38, (120, 120, 120), 1, cv2.LINE_AA)

    # Vrstica z rezultatom glasovanja (spodaj desno)
    result_text = f"ZA: {n_for}   PROTI: {n_against}"
    (rtw, rth), _ = cv2.getTextSize(result_text, font, 0.55, 1)
    rx = w - rtw - 20
    ry = h - 15
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (rx - 10, ry - rth - 8),
                  (rx + rtw + 10, ry + 8),
                  (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, result_text, (rx, ry),
                font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    return frame

# ─── SHRANJEVANJE REZULTATOV ──────────────────────────────────────────────────

class ResultSaver:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.sessions: list = []
        # Naloži obstoječe rezultate
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    self.sessions = json.load(f)
            except json.JSONDecodeError:
                self.sessions = []

    def save(self, result: VotingResult):
        self.sessions.append(asdict(result))
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.sessions, f, ensure_ascii=False, indent=2)
        print(f"[SHRANJENO] → {self.filepath}")

# ─── GLAVNI PROGRAM ───────────────────────────────────────────────────────────

def _ask_topic() -> str:
    print("─" * 60)
    topic = input("  Vnesite temo glasovanja: ").strip()
    if not topic:
        topic = "Brez naslova"
    print("─" * 60)
    return topic


def main():
    print("=" * 60)
    print("  VIZUALNI GLASOVALNI SISTEM  –  Zaganjanje...")
    print("  [M] način  |  [S] shrani  |  [N] nova seja  |  [Q] izhod")
    print("=" * 60)

    topic = _ask_topic()

    # Inicializacija
    cap = cv2.VideoCapture(CFG.CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # Zmanjša zakasnitev

    if not cap.isOpened():
        print("[NAPAKA] Kamere ni mogoče odpreti. Preverite indeks kamere.")
        return

    person_detector = PersonDetector()
    hand_detector   = HandDetector()
    result_saver    = ResultSaver(CFG.RESULTS_FILE)

    # Stanje
    mode            = "hands"        # "hands" ali "cards"
    frame_count     = 0
    fps_counter     = deque(maxlen=30)
    last_save_time  = time.time()

    # Gladilnik (stabilizacija štetja čez zadnjih N sličic)
    count_buffer = {
        "persons":  deque(maxlen=CFG.SMOOTHING_WINDOW),
        "for":      deque(maxlen=CFG.SMOOTHING_WINDOW),
        "against":  deque(maxlen=CFG.SMOOTHING_WINDOW),
    }

    def smooth(key: str, raw_val: int) -> int:
        count_buffer[key].append(raw_val)
        return int(round(np.mean(count_buffer[key])))

    print("[OK] Kamera odprta. Prikazujem sliko...")

    while True:
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[NAPAKA] Branje sličice ni uspelo.")
            break

        frame_count += 1

        # ── Predprocesiranje ──────────────────────────────────────
        # CLAHE za boljšo robustnost pri različnih svetlobnih pogojih
        frame_proc = apply_clahe(frame)

        # ── Detekcija oseb ────────────────────────────────────────
        # Detekcija vsakih 3 sličic (prihrani CPU)
        if frame_count % 3 == 0:
            person_boxes = person_detector.detect(frame_proc)
        else:
            person_boxes = getattr(main, "_last_persons", [])
        main._last_persons = person_boxes

        n_persons_raw = len(person_boxes)

        # Nariši bounding boxe oseb
        for (px, py, pw, ph) in person_boxes:
            draw_rounded_rect(frame,
                              (px, py), (px + pw, py + ph),
                              (200, 200, 60), radius=8, thickness=2)
            draw_label_box(frame, "OSEBA", (px, py - 2),
                           (200, 200, 60))

        # ── NAČIN 1: Detekcija dvignjenih rok ─────────────────────
        n_raised_raw = 0
        n_for_raw    = 0
        n_against_raw = 0

        if mode == "hands":
            _, n_raised_raw, frame = hand_detector.detect(frame, person_boxes)
            n_for_raw = n_raised_raw   # dvignjena roka = ZA

        # ── NAČIN 2: Detekcija barvnih kartic ─────────────────────
        elif mode == "cards":
            red_boxes, blue_boxes = detect_color_cards(frame)

            # Nariši in preštej rdeče kartice (PROTI)
            for (cx, cy, cw, ch) in red_boxes:
                draw_rounded_rect(frame,
                                  (cx, cy), (cx + cw, cy + ch),
                                  (60, 60, 220), radius=6, thickness=3)
                draw_label_box(frame, "PROTI",
                               (cx, cy - 2), (50, 50, 200))

            # Nariši in preštej modre kartice (ZA)
            for (cx, cy, cw, ch) in blue_boxes:
                draw_rounded_rect(frame,
                                  (cx, cy), (cx + cw, cy + ch),
                                  (220, 140, 30), radius=6, thickness=3)
                draw_label_box(frame, "ZA",
                               (cx, cy - 2), (200, 120, 20))

            n_against_raw = len(red_boxes)
            n_for_raw     = len(blue_boxes)

        # ── Gladilnik ─────────────────────────────────────────────
        n_persons  = smooth("persons",  n_persons_raw)
        n_for      = smooth("for",      n_for_raw)
        n_against  = smooth("against",  n_against_raw)

        # ── FPS izračun ───────────────────────────────────────────
        fps_counter.append(time.time() - t_start)
        fps = float(1.0 / max(np.mean(fps_counter), 1e-9))

        # ── HUD ───────────────────────────────────────────────────
        frame = draw_dashboard(
            frame, mode,
            n_persons, n_for, n_against, fps, topic
        )

        # ── Prikaz ────────────────────────────────────────────────
        cv2.imshow("Glasovalni sistem", frame)

        # ── Avtomatsko shranjevanje ───────────────────────────────
        if time.time() - last_save_time > CFG.AUTO_SAVE_INTERVAL:
            result_saver.save(VotingResult(
                timestamp=datetime.now().isoformat(),
                topic=topic,
                mode=mode,
                total_persons=n_persons,

                votes_for=n_for,
                votes_against=n_against,

            ))
            last_save_time = time.time()

        # ── Tipkovnica ────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            result_saver.save(VotingResult(
                timestamp=datetime.now().isoformat(),
                topic=topic,
                mode=mode,
                total_persons=n_persons,

                votes_for=n_for,
                votes_against=n_against,

            ))
            print("[IZHOD] Program zaključen.")
            break

        elif key == ord('m'):
            mode = "cards" if mode == "hands" else "hands"
            for buf in count_buffer.values():
                buf.clear()
            print(f"[NAČIN] Preklop na: {'KARTICE' if mode == 'cards' else 'ROKE'}")

        elif key == ord('s'):
            result_saver.save(VotingResult(
                timestamp=datetime.now().isoformat(),
                topic=topic,
                mode=mode,
                total_persons=n_persons,

                votes_for=n_for,
                votes_against=n_against,

            ))
            print(f"[SHRANJENO] Seja: {topic}")

        elif key == ord('n'):
            # Nova seja – shrani trenutno in vprašaj za novo temo
            result_saver.save(VotingResult(
                timestamp=datetime.now().isoformat(),
                topic=topic,
                mode=mode,
                total_persons=n_persons,

                votes_for=n_for,
                votes_against=n_against,

            ))
            print(f"[SEJA SHRANJENA] {topic}")
            topic = _ask_topic()
            for buf in count_buffer.values():
                buf.clear()
            last_save_time = time.time()
            print(f"[NOVA SEJA] {topic}")

    cap.release()
    cv2.destroyAllWindows()

# ─── VSTOPNA TOČKA ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
