"""
=====================================================
  Štetje oseb v realnem času z YOLOv8 in OpenCV
  Podpira navpično IN vodoravno črto (preklop: H)
=====================================================

Zahteve (namestitev):
    pip install ultralytics opencv-python numpy

Zagon:
    python person_counter.py              # privzeta kamera (index 0)
    python person_counter.py --source 1   # druga kamera
    python person_counter.py --source "video.mp4"
    python person_counter.py --mode h     # začni z vodoravno črto
    python person_counter.py --flip       # obrni smer vstop/izhod

Tipke med izvajanjem:
    H        → preklopi med navpično ↕ in vodoravno ↔ črto
    F        → obrni smer vstop/izhod
    R        → ponastavi števec
    S        → shrani screenshot
    Q / ESC  → izhod

Logika smeri:
    Navpična črta:    levo→desno = VSTOP  (--flip: levo→desno = IZHOD)
    Vodoravna črta:   zgoraj→dol = VSTOP  (--flip: zgoraj→dol = IZHOD)
"""

import cv2
import numpy as np
import argparse
import time
from datetime import datetime
from collections import defaultdict

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ══════════════════════════════════════════════════
#  NASTAVITVE
# ══════════════════════════════════════════════════
class Config:
    MODEL_NAME    = "yolov8n.pt"
    CONFIDENCE    = 0.45
    IOU_THRESHOLD = 0.45
    TARGET_CLASS  = 0       # COCO razred 0 = "person"

    # Položaj črte (0.0–1.0 relativno na širino ali višino kadra)
    LINE_POSITION = 0.5

    # Začetni način: "vertical" ali "horizontal"
    LINE_MODE     = "vertical"

    # Privzeta smer:
    #   vertical:   True  → levo→desno je VSTOP
    #   horizontal: True  → zgoraj→dol je VSTOP
    POSITIVE_DIR_IS_IN = True

    # Barve BGR
    COLOR_BOX    = (0, 220, 110)
    COLOR_LABEL  = (0, 0, 0)
    COLOR_LINE   = (0, 180, 255)
    COLOR_PANEL  = (20, 20, 20)
    COLOR_IN     = (80, 220, 80)
    COLOR_OUT    = (80, 80, 220)

    DISPLAY_WIDTH = 1280


# ══════════════════════════════════════════════════
#  CENTROID TRACKER
# ══════════════════════════════════════════════════
class CentroidTracker:
    """Sledi osebam med kadri z evklidskimi razdaljami centroidov."""

    def __init__(self, max_disappeared=30, max_distance=100):
        self.next_id         = 0
        self.objects         = {}
        self.disappeared     = defaultdict(int)
        self.max_disappeared = max_disappeared
        self.max_distance    = max_distance

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]

    def update(self, rects):
        if len(rects) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        input_centroids = np.array(
            [((x1 + x2) // 2, (y1 + y2) // 2) for (x1, y1, x2, y2) in rects],
            dtype="float"
        )

        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
        else:
            obj_ids   = list(self.objects.keys())
            obj_cents = np.array(list(self.objects.values()), dtype="float")

            D    = np.linalg.norm(obj_cents[:, np.newaxis] - input_centroids[np.newaxis, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                obj_id = obj_ids[row]
                self.objects[obj_id] = input_centroids[col]
                self.disappeared[obj_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    obj_id = obj_ids[row]
                    self.disappeared[obj_id] += 1
                    if self.disappeared[obj_id] > self.max_disappeared:
                        self.deregister(obj_id)
            else:
                for col in unused_cols:
                    self.register(input_centroids[col])

        return self.objects


# ══════════════════════════════════════════════════
#  ENOTNI CROSSING COUNTER (navpična + vodoravna)
# ══════════════════════════════════════════════════
class CrossingCounter:
    """
    Univerzalni števec prehodov čez črto.

    Podpira dva načina:
      "vertical"   – navpična črta; sledi X koordinati centroida
                     positive smer = levo → desno
      "horizontal" – vodoravna črta; sledi Y koordinati centroida
                     positive smer = zgoraj → dol

    positive_dir_is_in=True  → pozitivna smer je VSTOP
    positive_dir_is_in=False → pozitivna smer je IZHOD

    Preklop med načinoma (tipka H) ohrani skupne seštevke vstopov/izhodov,
    počisti pa zgodovino pozicij, ker so x/y podatki iz prejšnjega načina
    neuporabni in bi povzročili napačna štetja.
    """

    def __init__(self, line_pos: int, mode: str = "vertical",
                 positive_dir_is_in: bool = True):
        self.line_pos           = line_pos      # line_x ali line_y (px)
        self.mode               = mode          # "vertical" ali "horizontal"
        self.positive_dir_is_in = positive_dir_is_in

        self.count_in           = 0
        self.count_out          = 0
        self._prev              = {}            # id → prejšnja x ali y vrednost
        self.recent_crossings   = {}            # id → (cx, cy, smer, cas)

    # ── Preklop načina (H tipka) ──────────────────
    def toggle_mode(self):
        """Preklopi med navpično in vodoravno črto."""
        self.mode = "horizontal" if self.mode == "vertical" else "vertical"
        # Počistimo zgodovino pozicij – x in y nista zamenljiva
        self._prev.clear()
        self.recent_crossings.clear()

    # ── Flip smeri (F tipka) ──────────────────────
    def flip_direction(self):
        self.positive_dir_is_in = not self.positive_dir_is_in
        self._prev.clear()
        self.recent_crossings.clear()

    # ── Reset (R tipka) ───────────────────────────
    def reset(self):
        self.count_in  = 0
        self.count_out = 0
        self._prev.clear()
        self.recent_crossings.clear()

    # ── Posodobitev za vsak kader ─────────────────
    def update(self, tracked: dict):
        """
        tracked: {id: (cx, cy)} iz CentroidTrackerja.
        Glede na mode beremo bodisi cx (vertical) bodisi cy (horizontal).
        """
        for obj_id, (cx, cy) in tracked.items():
            # Izberemo ustrezno koordinato glede na način
            coord = cx if self.mode == "vertical" else cy

            if obj_id in self._prev:
                prev = self._prev[obj_id]

                # Prehod v pozitivno smer (desno ali dol)
                if prev < self.line_pos <= coord:
                    if self.positive_dir_is_in:
                        self.count_in += 1
                        direction = "IN"
                    else:
                        self.count_out += 1
                        direction = "OUT"
                    self.recent_crossings[obj_id] = (int(cx), int(cy), direction, time.time())

                # Prehod v negativno smer (levo ali gor)
                elif prev > self.line_pos >= coord:
                    if self.positive_dir_is_in:
                        self.count_out += 1
                        direction = "OUT"
                    else:
                        self.count_in += 1
                        direction = "IN"
                    self.recent_crossings[obj_id] = (int(cx), int(cy), direction, time.time())

            self._prev[obj_id] = coord

        # Počistimo izginule ID-je
        gone = set(self._prev) - set(tracked)
        for obj_id in gone:
            del self._prev[obj_id]

        # Počistimo stare vizualne oznake (> 2 sekundi)
        now = time.time()
        self.recent_crossings = {
            k: v for k, v in self.recent_crossings.items()
            if now - v[3] < 2.0
        }

    @property
    def current_occupancy(self):
        return max(0, self.count_in - self.count_out)

    @property
    def mode_label(self):
        """Kratek opis trenutnega načina za prikaz na panelu."""
        if self.mode == "vertical":
            return "NAVPICNA  L->D = " + ("VSTOP" if self.positive_dir_is_in else "IZHOD")
        else:
            return "VODORAVNA Z->D = " + ("VSTOP" if self.positive_dir_is_in else "IZHOD")


# ══════════════════════════════════════════════════
#  RISANJE
# ══════════════════════════════════════════════════
def draw_bounding_boxes(frame, detections, cfg: Config):
    """Nariše bounding boxe z oznako zaupnosti."""
    for (x1, y1, x2, y2, conf) in detections:
        label = f"Oseba  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), cfg.COLOR_BOX, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), cfg.COLOR_BOX, 2)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, cfg.COLOR_LABEL, 1, cv2.LINE_AA)
    return frame


def draw_line_and_arrows(frame, counter: CrossingCounter, cfg: Config):
    """
    Nariše aktivno črto (navpično ali vodoravno) ter puščici za vstop/izhod.
    Puščice so zelene (VSTOP) in modre (IZHOD) ter kažejo dejansko smer.
    Ob prehodu se pri centroidu osebe za 2 sekundi izpiše IN ali OUT.
    """
    h, w = frame.shape[:2]

    if counter.mode == "vertical":
        # ── Navpična črta ─────────────────────────
        lx = counter.line_pos
        cv2.line(frame, (lx, 0), (lx, h), cfg.COLOR_LINE, 2, cv2.LINE_AA)

        mid_y = h // 2

        if counter.positive_dir_is_in:
            # VSTOP: levo → desno  |  IZHOD: desno → levo
            cv2.arrowedLine(frame, (lx + 12, mid_y - 35), (lx + 52, mid_y - 35),
                            cfg.COLOR_IN,  2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "VSTOP", (lx + 57, mid_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_IN,  1, cv2.LINE_AA)
            cv2.arrowedLine(frame, (lx - 12, mid_y + 15), (lx - 52, mid_y + 15),
                            cfg.COLOR_OUT, 2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "IZHOD", (lx - 120, mid_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_OUT, 1, cv2.LINE_AA)
        else:
            # VSTOP: desno → levo  |  IZHOD: levo → desno
            cv2.arrowedLine(frame, (lx - 12, mid_y - 35), (lx - 52, mid_y - 35),
                            cfg.COLOR_IN,  2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "VSTOP", (lx - 120, mid_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_IN,  1, cv2.LINE_AA)
            cv2.arrowedLine(frame, (lx + 12, mid_y + 15), (lx + 52, mid_y + 15),
                            cfg.COLOR_OUT, 2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "IZHOD", (lx + 57, mid_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_OUT, 1, cv2.LINE_AA)

    else:
        # ── Vodoravna črta ────────────────────────
        ly = counter.line_pos
        cv2.line(frame, (0, ly), (w, ly), cfg.COLOR_LINE, 2, cv2.LINE_AA)

        mid_x = w // 2

        if counter.positive_dir_is_in:
            # VSTOP: zgoraj → dol  |  IZHOD: dol → zgoraj
            cv2.arrowedLine(frame, (mid_x - 60, ly + 12), (mid_x - 60, ly + 48),
                            cfg.COLOR_IN,  2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "VSTOP", (mid_x - 55, ly + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_IN,  1, cv2.LINE_AA)
            cv2.arrowedLine(frame, (mid_x + 60, ly - 12), (mid_x + 60, ly - 48),
                            cfg.COLOR_OUT, 2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "IZHOD", (mid_x + 65, ly - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_OUT, 1, cv2.LINE_AA)
        else:
            # VSTOP: dol → zgoraj  |  IZHOD: zgoraj → dol
            cv2.arrowedLine(frame, (mid_x - 60, ly - 12), (mid_x - 60, ly - 48),
                            cfg.COLOR_IN,  2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "VSTOP", (mid_x - 55, ly - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_IN,  1, cv2.LINE_AA)
            cv2.arrowedLine(frame, (mid_x + 60, ly + 12), (mid_x + 60, ly + 48),
                            cfg.COLOR_OUT, 2, cv2.LINE_AA, tipLength=0.4)
            cv2.putText(frame, "IZHOD", (mid_x + 65, ly + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cfg.COLOR_OUT, 1, cv2.LINE_AA)

    # ── Vizualni feedback ob prehodu ──────────────
    for obj_id, (cx, cy, direction, ts) in counter.recent_crossings.items():
        color = cfg.COLOR_IN if direction == "IN" else cfg.COLOR_OUT
        cv2.putText(frame, f" {direction}", (cx, cy - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    return frame


def draw_info_panel(frame, person_count: int, fps: float,
                    counter: CrossingCounter, cfg: Config):
    """Polprozoren info panel v levem zgornjem kotu."""
    panel_w, panel_h = 310, 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), cfg.COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (80, 80, 80), 1)

    cv2.putText(frame, "DETEKCIJA OSEB",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 255), 1, cv2.LINE_AA)

    lines = [
        (f"Osebe v kadru:  {person_count}",               (255, 255, 255)),
        (f"FPS:            {fps:.1f}",                     (200, 200, 200)),
        (f"Vstopi:         {counter.count_in}",            cfg.COLOR_IN),
        (f"Izhodi:         {counter.count_out}",           cfg.COLOR_OUT),
        (f"Zasedenost:     {counter.current_occupancy}",   (255, 220, 80)),
        (f"Nacin: {counter.mode_label}",                   (160, 160, 160)),
        ("H=nacin  F=smer  R=reset  S=slika",              (110, 110, 110)),
    ]

    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (20, 52 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════
#  GLAVNA ZANKA
# ══════════════════════════════════════════════════
def run(source, cfg: Config):
    if not YOLO_AVAILABLE:
        print("\n[NAPAKA] Knjiznica 'ultralytics' ni nameščena.")
        print("Namestite jo z:  pip install ultralytics\n")
        return

    print(f"[INFO] Nalagam model {cfg.MODEL_NAME} ...")
    model = YOLO(cfg.MODEL_NAME)
    print("[INFO] Model naložen.\n")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[NAPAKA] Ne morem odpreti vira: {source}")
        return

    tracker = CentroidTracker(max_disappeared=30, max_distance=100)
    counter  = None   # inicializiramo po prvem kadru (ko poznamo w in h)

    fps_timer = time.time()
    fps       = 0.0
    frame_cnt = 0

    print("[INFO] Tipke:")
    print("         H        → preklopi navpicna / vodoravna crta")
    print("         F        → obrni smer vstop/izhod")
    print("         R        → ponastavi števec")
    print("         S        → screenshot")
    print("         Q / ESC  → izhod\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Konec video toka.")
            break

        frame_cnt += 1
        h, w = frame.shape[:2]

        # ── Prilagoditev resolucije ────────────────
        if cfg.DISPLAY_WIDTH:
            scale = cfg.DISPLAY_WIDTH / w
            frame = cv2.resize(frame, (cfg.DISPLAY_WIDTH, int(h * scale)))
            h, w  = frame.shape[:2]

        # ── Inicializacija po prvem kadru ─────────
        if counter is None:
            # Izračunamo absolutno pozicijo črte v pikslih
            if cfg.LINE_MODE == "vertical":
                line_pos = int(w * cfg.LINE_POSITION)
            else:
                line_pos = int(h * cfg.LINE_POSITION)
            counter = CrossingCounter(line_pos, cfg.LINE_MODE, cfg.POSITIVE_DIR_IS_IN)

        # ── Posodobimo pozicijo črte ob spremembi resolucije ──
        # (velja samo za "vertical" → glede na w; "horizontal" → glede na h)
        if counter.mode == "vertical":
            counter.line_pos = int(w * cfg.LINE_POSITION)
        else:
            counter.line_pos = int(h * cfg.LINE_POSITION)

        # ── YOLO zaznavanje ───────────────────────
        results = model.predict(
            frame,
            classes=[cfg.TARGET_CLASS],
            conf=cfg.CONFIDENCE,
            iou=cfg.IOU_THRESHOLD,
            verbose=False
        )

        detections        = []
        rects_for_tracker = []

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append((x1, y1, x2, y2, conf))
                rects_for_tracker.append((x1, y1, x2, y2))

        # ── Sledenje in štetje prehodov ───────────
        tracked = tracker.update(rects_for_tracker)
        counter.update(tracked)

        # ── Risanje na kader ──────────────────────
        frame = draw_bounding_boxes(frame, detections, cfg)
        frame = draw_line_and_arrows(frame, counter, cfg)
        frame = draw_info_panel(frame, len(detections), fps, counter, cfg)

        # ── FPS ───────────────────────────────────
        elapsed = time.time() - fps_timer
        if elapsed >= 0.5:
            fps       = frame_cnt / elapsed
            frame_cnt = 0
            fps_timer = time.time()

        cv2.imshow("Štetje oseb  |  H=nacin  Q=izhod", frame)

        # ── Tipkovnica ────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break

        elif key == ord('h'):
            counter.toggle_mode()
            # Ob preklop posodobimo line_pos za nov način
            if counter.mode == "vertical":
                counter.line_pos = int(w * cfg.LINE_POSITION)
            else:
                counter.line_pos = int(h * cfg.LINE_POSITION)
            icon = "↕ NAVPICNA" if counter.mode == "vertical" else "↔ VODORAVNA"
            print(f"[INFO] Crta preklopljena: {icon}")

        elif key == ord('f'):
            counter.flip_direction()
            print(f"[INFO] Smer obrnjena: {counter.mode_label}")

        elif key == ord('r'):
            counter.reset()
            print("[INFO] Števec ponastavljen.")

        elif key == ord('s'):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshot_{ts}.png"
            cv2.imwrite(path, frame)
            print(f"[INFO] Screenshot shranjen: {path}")

    # ── Zaključek ─────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Program zakljucen.")
    if counter:
        print(f"       Skupaj vstopov:  {counter.count_in}")
        print(f"       Skupaj izhodov:  {counter.count_out}")
        print(f"       Zasedenost:      {counter.current_occupancy}")


# ══════════════════════════════════════════════════
#  VSTOPNA TOČKA
# ══════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description="Štetje oseb – preklop navpicna/vodoravna crta s tipko H"
    )
    parser.add_argument("--source", default=0,
                        help="0 = webcam, 1 = zunanja kamera, ali pot do videa")
    parser.add_argument("--model",  default=Config.MODEL_NAME,
                        help="YOLOv8 model: yolov8n.pt | yolov8s.pt | yolov8m.pt ...")
    parser.add_argument("--conf",   type=float, default=Config.CONFIDENCE,
                        help="Minimalna zaupnost zaznave (0.0-1.0)")
    parser.add_argument("--line",   type=float, default=Config.LINE_POSITION,
                        help="Položaj crte (0.0-1.0 relativno na kader)")
    parser.add_argument("--mode",   default=Config.LINE_MODE,
                        choices=["vertical", "horizontal", "v", "h"],
                        help="Zacetni nacin crte: vertical (privzeto) ali horizontal")
    parser.add_argument("--flip",   action="store_true",
                        help="Obrni smer vstop/izhod")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    cfg = Config()
    cfg.MODEL_NAME         = args.model
    cfg.CONFIDENCE         = args.conf
    cfg.LINE_POSITION      = args.line
    cfg.LINE_MODE          = "horizontal" if args.mode in ("horizontal", "h") else "vertical"
    cfg.POSITIVE_DIR_IS_IN = not args.flip

    run(source, cfg)