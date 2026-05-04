#!/usr/bin/env python3
"""
Real-Time Face Aging Filter - Snapchat style
Uses all 468 MediaPipe landmarks for anatomically correct placement.
"""

import cv2
import numpy as np
import threading
import time
import queue
import argparse
import os
import tkinter as tk
from tkinter import ttk

# optional
try:
    import mediapipe as mp
    _mp_face_mesh = mp.solutions.face_mesh
    MEDIAPIPE_OK = True
except (ImportError, AttributeError):
    MEDIAPIPE_OK = False

try:
    import torch
    TORCH_OK = True
    USE_FP16 = torch.cuda.is_available()
except ImportError:
    TORCH_OK = False
    USE_FP16 = False

# ── Canonical alignment targets (256x256) ─────────────────────────────────────
FACE_SIZE    = 256
CANONICAL_5  = np.array([[89,96],[167,96],[128,150],[96,196],[160,196]], dtype=np.float32)
ALIGN_IDX    = [468, 473, 1, 61, 291]   # refined eyes + nose + mouth corners
ALIGN_IDX_F  = [33,  263, 1, 61, 291]  # fallback

def _queue_drop(q, item):
    if q.full():
        try: q.get_nowait()
        except queue.Empty: pass
    try: q.put_nowait(item)
    except queue.Full: pass


# ══════════════════════════════════════════════════════════════════════════════
# TEXTURE BANK  (built once, never flickering)
# ══════════════════════════════════════════════════════════════════════════════
class TextureBank:
    S = FACE_SIZE
    def __init__(self):
        s = self.S
        # Fine noise
        rng = np.random.default_rng(1)
        fine = rng.standard_normal((s,s)).astype(np.float32)
        self.fine = cv2.GaussianBlur(fine,(3,3),0)
        # Coarse multi-octave
        coarse = np.zeros((s,s),dtype=np.float32)
        for i,sc in enumerate([4,8,16,32]):
            sh,sw = max(1,s//sc),max(1,s//sc)
            l = np.random.default_rng(i+10).standard_normal((sh,sw)).astype(np.float32)
            coarse += cv2.resize(l,(s,s),interpolation=cv2.INTER_CUBIC)/(i+1)
        lo,hi = coarse.min(),coarse.max()
        self.coarse = (coarse-lo)/max(hi-lo,1e-6)
        # Pore dots
        pore = np.zeros((s,s),dtype=np.float32)
        rng2 = np.random.default_rng(99)
        for _ in range(600):
            x,y = int(rng2.integers(0,s)),int(rng2.integers(0,s))
            cv2.circle(pore,(x,y),int(rng2.integers(1,3)),0.6,-1)
        self.pore = cv2.GaussianBlur(pore,(3,3),0)

TEXTURES = TextureBank()


# ══════════════════════════════════════════════════════════════════════════════
# WRINKLE TEMPLATES  (anatomically placed, pre-blurred, static)
# ══════════════════════════════════════════════════════════════════════════════
class WrinkleTemplates:
    S = FACE_SIZE
    def __init__(self):
        s = self.S
        self.forehead   = self._forehead(s)
        self.glabella   = self._glabella(s)
        self.crows_l    = self._crows(s,'L')
        self.crows_r    = self._crows(s,'R')
        self.nlf_l      = self._nlf(s,'L')
        self.nlf_r      = self._nlf(s,'R')
        self.marionette = self._marionette(s)
        self.lip_lines  = self._lip_lines(s)
        self.neck       = self._neck(s)

    @staticmethod
    def _forehead(s):
        c = np.zeros((s,s),dtype=np.float32)
        rng = np.random.default_rng(7)
        for i,yf in enumerate([0.17,0.23,0.29,0.35]):
            y   = int(s*yf)
            amp = int(s*0.013)*(-1 if i%2 else 1)
            pts = np.array([[int(s*0.12),y+amp//2],[int(s*0.30),y+amp],
                            [s//2,y],[int(s*0.70),y-amp],[int(s*0.88),y+amp//2]],np.int32)
            cv2.polylines(c,[pts],False,1.0,2,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(5,5),0)

    @staticmethod
    def _glabella(s):
        c = np.zeros((s,s),dtype=np.float32)
        cx = s//2
        for dx in [-int(s*0.042),int(s*0.042)]:
            x = cx+dx
            pts = np.array([[x,int(s*0.35)],[x+dx//4,int(s*0.40)],[x,int(s*0.43)]],np.int32)
            cv2.polylines(c,[pts],False,1.0,2,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(7,7),0)

    @staticmethod
    def _crows(s,side):
        c = np.zeros((s,s),dtype=np.float32)
        ox = int(s*0.135) if side=='L' else int(s*0.865)
        oy = int(s*0.385)
        sg = -1 if side=='L' else 1
        for ang in [-28,-8,14,32]:
            r   = np.radians(ang)
            lng = int(s*0.115)
            ex  = ox+int(np.cos(r)*lng*sg)
            ey  = oy+int(np.sin(r)*lng)
            cv2.line(c,(ox,oy),(ex,ey),1.0,1,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(5,5),0)

    @staticmethod
    def _nlf(s,side):
        c = np.zeros((s,s),dtype=np.float32)
        if side=='L':
            pts=np.array([[int(s*0.33),int(s*0.51)],[int(s*0.26),int(s*0.63)],[int(s*0.24),int(s*0.74)]],np.int32)
        else:
            pts=np.array([[int(s*0.67),int(s*0.51)],[int(s*0.74),int(s*0.63)],[int(s*0.76),int(s*0.74)]],np.int32)
        cv2.polylines(c,[pts],False,1.0,3,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(9,9),0)

    @staticmethod
    def _marionette(s):
        c = np.zeros((s,s),dtype=np.float32)
        for x0,x1 in [(int(s*0.34),int(s*0.29)),(int(s*0.66),int(s*0.71))]:
            pts=np.array([[x0,int(s*0.73)],[x1,int(s*0.83)],[x1+(x1-x0)//2,int(s*0.89)]],np.int32)
            cv2.polylines(c,[pts],False,1.0,2,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(7,7),0)

    @staticmethod
    def _lip_lines(s):
        c = np.zeros((s,s),dtype=np.float32)
        rng=np.random.default_rng(55)
        cx=s//2
        for _ in range(10):
            x=int(rng.integers(cx-int(s*0.15),cx+int(s*0.15)))
            cv2.line(c,(x,int(s*0.665)),(x,int(s*0.715)),0.65,1,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(3,3),0)

    @staticmethod
    def _neck(s):
        c = np.zeros((s,s),dtype=np.float32)
        for yf in [0.91,0.95]:
            y=int(s*yf)
            cv2.line(c,(int(s*0.25),y),(int(s*0.75),y),0.5,1,cv2.LINE_AA)
        return cv2.GaussianBlur(c,(5,5),0)

    def build(self, factor: float) -> np.ndarray:
        f = np.clip(factor,0,1)
        out = np.zeros((self.S,self.S),dtype=np.float32)
        # Progressive appearance
        out += self.forehead   * min(f/0.25, 1.0)
        out += self.glabella   * min(f/0.25, 1.0)
        f2   = max(0,(f-0.25)/0.75)
        out += self.crows_l   * f2
        out += self.crows_r   * f2
        out += self.nlf_l     * f2 * 1.2
        out += self.nlf_r     * f2 * 1.2
        f3   = max(0,(f-0.5)/0.5)
        out += self.marionette * f3
        out += self.lip_lines  * f3 * 0.7
        out += self.neck       * f3 * 0.5
        return np.clip(out,0,1)

WRINKLES = WrinkleTemplates()


# ══════════════════════════════════════════════════════════════════════════════
# AGING ENGINE  (landmark-guided, all effects in canonical 256x256 space)
# ══════════════════════════════════════════════════════════════════════════════
class AgingEngine:
    def __init__(self):
        self._sag_cache = {}
        self._spot_cache = {}

    def _sag_maps(self, h, w, factor):
        key = (h,w,round(factor*20))
        if key in self._sag_cache: return self._sag_cache[key]
        my,mx = np.mgrid[0:h,0:w].astype(np.float32)
        # Vertical sag – accelerates toward chin
        vert = np.linspace(0,1,h)**2.2
        my  += (vert*factor*11.0).reshape(h,1)
        # Lateral jowl spread in bottom 45%
        jy  = int(h*0.55)
        lat = np.zeros(h,dtype=np.float32)
        lat[jy:] = np.linspace(0,1,h-jy)**1.4 * factor * 7.0
        mid = w/2.0
        mx += np.outer(lat,(np.arange(w)-mid)/(mid+1e-6))
        self._sag_cache[key]=(mx,my)
        return (mx,my)

    def _spot_mask(self, h, w, factor):
        key=(h,w,round(factor*20))
        if key in self._spot_cache: return self._spot_cache[key]
        rng = np.random.default_rng(42)
        m   = np.zeros((h,w),dtype=np.float32)
        n   = int(22*(factor-0.3)/0.7)
        for _ in range(n):
            x=int(rng.integers(int(w*0.18),int(w*0.82)))
            y=int(rng.integers(int(h*0.22),int(h*0.80)))
            r=int(rng.integers(3,9))
            cv2.circle(m,(x,y),r,1.0,-1)
        m = cv2.GaussianBlur(m,(11,11),0)
        self._spot_cache[key]=m
        return m

    def apply(self, face: np.ndarray, age_offset: int) -> np.ndarray:
        """
        Apply aging effects subtly, blended INTO the skin texture.
        Key principle: effects modulate the existing image rather than
        drawing on top of it — like real aging does.
        """
        if age_offset <= 0: return face
        f   = np.clip(age_offset/40.0, 0.0, 1.0)
        h,w = face.shape[:2]
        out = face.astype(np.float32)

        # ── 1. SKIN TONE SHIFT (LAB colour space) ─────────────────────────
        # Aged skin: slightly darker, less rosy, warmer/yellower
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2Lab).astype(np.float32)
        lab[:,:,0] = np.clip(lab[:,:,0] - 5.0*f, 0, 255)          # darken L
        lab[:,:,1] = 128 + (lab[:,:,1]-128) * (1.0 - 0.18*f)      # less rosy (A)
        lab[:,:,2] = 128 + (lab[:,:,2]-128) * (1.0 + 0.15*f)      # warmer (B)
        out = cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),
                           cv2.COLOR_Lab2BGR).astype(np.float32)

        # ── 2. WRINKLES — blended multiplicatively into skin ──────────────
        # Instead of subtracting flat dark values (looks painted),
        # we modulate the image's own luminance along wrinkle lines.
        # This makes wrinkles look like actual skin folds.
        wmap = WRINKLES.build(f)                     # [0,1], lines are bright

        # Convert face region to grayscale for local luminance reference
        gray = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Shadow map: darken proportionally to local skin brightness
        # (dark skin folds look darker in bright areas = realistic)
        shadow_strength = 0.28 * f                  # max 28% darkening at +40
        shadow = wmap * shadow_strength              # [0, 0.28]

        # Highlight map: thin bright ridge next to each fold
        # Blur the wrinkle map a lot to get the ridge halo
        wblur  = cv2.GaussianBlur(wmap, (0,0), 3.0)
        ridge  = np.clip(wblur - wmap*0.5, 0, 1) * 0.10 * f

        # Apply: multiply by (1-shadow) + add ridge
        for c in range(3):
            out[:,:,c] = out[:,:,c] * (1.0 - shadow) + ridge * 255.0

        # ── 3. UNDER-EYE BAGS ────────────────────────────────────────────
        # Canonical space: eyes at ~37% height. Bags just below.
        bag = np.zeros((h,w), dtype=np.float32)
        for xf,yf in [(0.348, 0.450), (0.652, 0.450)]:
            cx,cy = int(w*xf), int(h*yf)
            cv2.ellipse(bag,(cx,cy),(int(w*0.085),int(h*0.028)),
                        0, 0, 180, 1.0, -1)
        bag = cv2.GaussianBlur(bag,(15,15),0)
        bag = np.clip(bag * f * 0.40, 0, 0.40)
        out[:,:,0] -= out[:,:,0] * bag * 0.30   # darken blue
        out[:,:,1] -= out[:,:,1] * bag * 0.35   # darken green
        out[:,:,2] -= out[:,:,2] * bag * 0.20   # darken red

        # ── 4. NASOLABIAL FOLD SHADOW ─────────────────────────────────────
        # Multiply shadow into skin — folds deepen, not drawn on top
        if f > 0.20:
            nlf = (WRINKLES.nlf_l + WRINKLES.nlf_r)
            nlf_s = np.clip(nlf * (f-0.2)/0.8 * 0.30, 0, 0.30)
            for c in range(3):
                out[:,:,c] *= (1.0 - nlf_s)

        # ── 5. GENTLE GRAVITATIONAL SAG ──────────────────────────────────
        # Only in lower face (below nose), very subtle
        if f > 0.25:
            mx,my = self._sag_maps(h,w,f*0.55)   # 55% of max
            out   = cv2.remap(out,mx,my,cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

        # ── 6. SKIN TEXTURE (fine roughness only, no coarse blobs) ────────
        # Use only fine noise — coarse adds ugly blotches
        tex = TEXTURES.fine * 0.5 + TEXTURES.pore * 0.5
        tex = tex - tex.mean()   # zero-centred
        for c in range(3):
            out[:,:,c] += tex * 4.0 * f

        # ── 7. MILD AGE SPOTS ─────────────────────────────────────────────
        if f > 0.35:
            sm  = self._spot_mask(h,w,f)
            sf2 = (f-0.35)/0.65
            # Multiply into skin (proportional darkening, not flat subtract)
            out[:,:,0] *= (1.0 - sm*0.18*sf2)
            out[:,:,1] *= (1.0 - sm*0.12*sf2)
            out[:,:,2] *= (1.0 - sm*0.05*sf2)

        # ── 8. MICRO-CONTRAST LOSS (skin softens with age) ────────────────
        blur = cv2.GaussianBlur(out,(0,0),1.5)
        out  = cv2.addWeighted(out, 1-0.16*f, blur, 0.16*f, 0)

        result = np.clip(out,0,255).astype(np.uint8)

        # ── 9. HAIR GRAYING ───────────────────────────────────────────────
        if f > 0.20:
            gf  = min((f-0.20)/0.80, 1.0) * 0.85
            top = int(h*0.38)
            if top > 4:
                gy  = np.linspace(1.0, 0.0, top).reshape(-1,1).astype(np.float32)
                gy  = np.clip(gy * 2.0, 0, 1)
                strip = result[:top]
                hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:,:,1] = hsv[:,:,1] * np.clip(1.0 - gy*gf, 0, 1)
                hsv[:,:,2] = np.clip(hsv[:,:,2]*(1-gy*gf*0.10) + gy*gf*175, 0, 255)
                result[:top] = cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8),
                                            cv2.COLOR_HSV2BGR)
        return result


# ══════════════════════════════════════════════════════════════════════════════
# FACE PROCESSOR  (detect + align + age + blend)
# ══════════════════════════════════════════════════════════════════════════════
class FaceProcessor:
    def __init__(self):
        self.engine = AgingEngine()
        self._init_detector()

    def _init_detector(self):
        if MEDIAPIPE_OK:
            try:
                self._mesh = _mp_face_mesh.FaceMesh(
                    static_image_mode=False, max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.55)
                self._backend = "mediapipe"
                print("  Detector: MediaPipe FaceMesh (478 landmarks)")
                return
            except Exception as e:
                print(f"  MediaPipe error: {e}")
        casc = cv2.data.haarcascades+"haarcascade_frontalface_default.xml"
        self._haar    = cv2.CascadeClassifier(casc)
        self._backend = "haar"
        print("  Detector: Haar cascade (fallback – no landmark aging)")

    def _detect(self, frame):
        h,w = frame.shape[:2]
        if self._backend=="mediapipe":
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            res = self._mesh.process(rgb)
            if not res.multi_face_landmarks: return None,None
            lms = res.multi_face_landmarks[0].landmark
            xs  = [int(l.x*w) for l in lms]
            ys  = [int(l.y*h) for l in lms]
            pad = 18
            bbox=(max(0,min(xs)-pad),max(0,min(ys)-pad),
                  min(w,max(xs)+pad)-max(0,min(xs)-pad),
                  min(h,max(ys)+pad)-max(0,min(ys)-pad))
            return lms, bbox
        gray  = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray,1.1,5,minSize=(80,80))
        if len(faces)==0: return None,None
        x,y,fw,fh = max(faces,key=lambda f:f[2]*f[3])
        return None,(x,y,fw,fh)

    def _align(self, frame, lms):
        """Try landmark-based affine alignment. Returns (aligned,M,M_inv) or (None,None,None)."""
        h,w = frame.shape[:2]
        n   = len(lms)
        idx = ALIGN_IDX if n>=478 else ALIGN_IDX_F
        src = np.array([(lms[i].x*w, lms[i].y*h) for i in idx],dtype=np.float32)
        # Try LMEDS first, then RANSAC as fallback
        M = None
        for method in (cv2.LMEDS, cv2.RANSAC):
            M, _ = cv2.estimateAffinePartial2D(src, CANONICAL_5, method=method)
            if M is not None:
                break
        if M is None:
            return None, None, None
        aligned = cv2.warpAffine(frame, M, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR)
        M_inv   = cv2.invertAffineTransform(M)
        return aligned, M, M_inv

    def _align_bbox(self, frame, bbox):
        """
        Fallback alignment: crop face bbox → resize to 256x256.
        Returns (cropped, bbox, scale_info) so we can paste back.
        """
        x, y, bw, bh = bbox
        # Expand bbox by 15% for forehead/chin
        pad_x = int(bw * 0.10)
        pad_y = int(bh * 0.15)
        fh, fw = frame.shape[:2]
        x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
        x2 = min(fw, x+bw+pad_x); y2 = min(fh, y+bh+pad_y)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, None
        ch, cw = crop.shape[:2]
        resized = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LINEAR)
        return resized, (x1, y1, x2, y2)

    def _blend(self, orig, aged, M_inv):
        """Landmark-aligned blend: feathered ellipse mask warped back to frame."""
        h,w = orig.shape[:2]
        s   = FACE_SIZE
        warped = cv2.warpAffine(aged, M_inv, (w,h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)
        mcan = np.zeros((s,s),dtype=np.float32)
        cv2.ellipse(mcan,(s//2,int(s*0.50)),(s//2-8,int(s*0.53)),0,0,360,1.0,-1)
        bk   = (s//5)|1
        mcan = cv2.GaussianBlur(mcan,(bk,bk),0)
        mfr  = cv2.warpAffine(mcan, M_inv, (w,h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
        mfr  = np.clip(mfr,0,1)[:,:,np.newaxis]
        if mfr.sum()<50: return orig
        out  = warped.astype(np.float32)*mfr + orig.astype(np.float32)*(1-mfr)
        return np.clip(out,0,255).astype(np.uint8)

    def _blend_bbox(self, orig, aged, region):
        """
        Bbox fallback blend: paste aged crop back with a large feathered ellipse.
        region = (x1,y1,x2,y2) in original frame coords.
        """
        x1,y1,x2,y2 = region
        cw, ch = x2-x1, y2-y1
        if cw<=0 or ch<=0: return orig
        # Resize aged back to crop size
        paste = cv2.resize(aged, (cw, ch), interpolation=cv2.INTER_LINEAR)
        # Feathered ellipse mask over the crop
        mask = np.zeros((ch, cw), dtype=np.float32)
        cv2.ellipse(mask, (cw//2, ch//2), (int(cw*0.47), int(ch*0.49)),
                    0, 0, 360, 1.0, -1)
        kx = (cw//6)|1; ky = (ch//6)|1
        mask = cv2.GaussianBlur(mask, (kx, ky), 0)
        mask = mask[:,:,np.newaxis]
        out  = orig.copy().astype(np.float32)
        roi  = out[y1:y2, x1:x2]
        blended = paste.astype(np.float32)*mask + roi*(1-mask)
        out[y1:y2, x1:x2] = blended
        return np.clip(out, 0, 255).astype(np.uint8)

    def process(self, frame, age_offset):
        lms, bbox = self._detect(frame)
        if age_offset == 0:
            return {"frame":frame,"bbox":bbox,"aged":False,"mode":"none"}

        # ── Path A: Landmark alignment (best quality) ────────────────────
        if lms is not None:
            aligned, M, M_inv = self._align(frame, lms)
            if aligned is not None:
                aged    = self.engine.apply(aligned, age_offset)
                blended = self._blend(frame, aged, M_inv)
                return {"frame":blended,"bbox":bbox,"aged":True,"mode":"landmark"}
            # Alignment failed — fall through to bbox fallback

        # ── Path B: Bbox crop fallback (always works) ────────────────────
        if bbox is not None:
            cropped, region = self._align_bbox(frame, bbox)
            if cropped is not None:
                aged    = self.engine.apply(cropped, age_offset)
                blended = self._blend_bbox(frame, aged, region)
                return {"frame":blended,"bbox":bbox,"aged":True,"mode":"bbox"}

        return {"frame":frame,"bbox":bbox,"aged":False,"mode":"no_face"}


# ══════════════════════════════════════════════════════════════════════════════
# THREADS
# ══════════════════════════════════════════════════════════════════════════════
class CaptureThread(threading.Thread):
    def __init__(self,cam_id=0):
        super().__init__(daemon=True,name="Capture")
        self.cam_id=cam_id; self.q=queue.Queue(maxsize=2)
        self._stop=threading.Event(); self.fps=0.0
        self._n,self._t0=0,time.perf_counter()
    def run(self):
        be=cv2.CAP_DSHOW if os.name=="nt" else cv2.CAP_ANY
        cap=cv2.VideoCapture(self.cam_id,be)
        if not cap.isOpened(): cap=cv2.VideoCapture(self.cam_id)
        if not cap.isOpened(): print(f"ERROR: camera {self.cam_id}"); return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        cap.set(cv2.CAP_PROP_FPS,30); cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        print(f"  Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        while not self._stop.is_set():
            ok,fr=cap.read()
            if not ok: time.sleep(0.005); continue
            self._n+=1
            dt=time.perf_counter()-self._t0
            if dt>=1.0: self.fps=self._n/dt; self._n,self._t0=0,time.perf_counter()
            _queue_drop(self.q,fr)
        cap.release()
    def get(self):
        try: return self.q.get_nowait()
        except queue.Empty: return None
    def stop(self): self._stop.set()

class InferenceThread(threading.Thread):
    def __init__(self,proc):
        super().__init__(daemon=True,name="Inference")
        self.proc=proc; self.in_q=queue.Queue(maxsize=1)
        self.out_q=queue.Queue(maxsize=3); self._stop=threading.Event()
        self.fps=0.0; self._n,self._t0=0,time.perf_counter()
    def run(self):
        while not self._stop.is_set():
            try: frame,age=self.in_q.get(timeout=0.05)
            except queue.Empty: continue
            res=self.proc.process(frame,age)
            self._n+=1
            dt=time.perf_counter()-self._t0
            if dt>=1.0: self.fps=self._n/dt; self._n,self._t0=0,time.perf_counter()
            _queue_drop(self.out_q,res)
    def submit(self,frame,age): _queue_drop(self.in_q,(frame.copy(),age))
    def get(self):
        try: return self.out_q.get_nowait()
        except queue.Empty: return None
    def stop(self): self._stop.set()


# ══════════════════════════════════════════════════════════════════════════════
# TEMPORAL SMOOTHER
# ══════════════════════════════════════════════════════════════════════════════
class Smoother:
    def __init__(self,alpha=0.65):
        self.a=alpha; self._buf=None
    def update(self,fr):
        if self._buf is None or self._buf.shape!=fr.shape:
            self._buf=fr.copy().astype(np.float32); return fr
        self._buf=self._buf*(1-self.a)+fr.astype(np.float32)*self.a
        return np.clip(self._buf,0,255).astype(np.uint8)
    def reset(self): self._buf=None


# ══════════════════════════════════════════════════════════════════════════════
# CONTROL PANEL
# ══════════════════════════════════════════════════════════════════════════════
class ControlPanel:
    BG="#0d1117"; FG="#c9d1d9"; ACC="#58a6ff"; BTN="#21262d"; BTNF="#e94560"
    def __init__(self):
        self.root=tk.Tk(); self.root.title("Face Aging Filter")
        self.root.geometry("460x235"); self.root.resizable(False,False)
        self.root.configure(bg=self.BG); self.root.attributes("-topmost",True)
        self._age=tk.IntVar(value=0); self._alive=True
        self._build(); self.root.protocol("WM_DELETE_WINDOW",self._close)
    def _build(self):
        tk.Label(self.root,text="🎭  Real-Time Face Aging Filter",
                 font=("Helvetica",14,"bold"),fg=self.ACC,bg=self.BG).pack(pady=(14,4))
        self._lbl=tk.Label(self.root,text="Age: no change",
                           font=("Helvetica",11),fg=self.FG,bg=self.BG); self._lbl.pack()
        sf=tk.Frame(self.root,bg=self.BG); sf.pack(fill=tk.X,padx=18,pady=6)
        tk.Label(sf,text="0",fg=self.FG,bg=self.BG,font=("Helvetica",9)).pack(side=tk.LEFT)
        ttk.Scale(sf,from_=0,to=40,variable=self._age,orient=tk.HORIZONTAL,
                  command=self._slide).pack(side=tk.LEFT,fill=tk.X,expand=True,padx=8)
        tk.Label(sf,text="+40",fg=self.FG,bg=self.BG,font=("Helvetica",9)).pack(side=tk.RIGHT)
        bf=tk.Frame(self.root,bg=self.BG); bf.pack(pady=4)
        for yrs,lbl in [(0,"Normal"),(10,"+10 yrs"),(20,"+20 yrs"),(40,"+40 yrs")]:
            tk.Button(bf,text=lbl,command=lambda y=yrs:self._preset(y),
                      bg=self.BTN,fg=self.FG,activebackground=self.BTNF,
                      activeforeground="white",relief=tk.FLAT,padx=10,pady=4,
                      font=("Helvetica",9),cursor="hand2").pack(side=tk.LEFT,padx=5)
        tk.Label(self.root,
                 text="Keys: 0=Normal  1=+10  2=+20  3=+40  s=screenshot  q=quit",
                 font=("Helvetica",8),fg="#555d68",bg=self.BG).pack(pady=(6,0))
    def _slide(self,v):
        n=int(float(v))
        self._lbl.config(text=(f"Age offset: +{n} years" if n>0 else "Age: no change"))
    def _preset(self,y): self._age.set(y); self._slide(y)
    def tick(self):
        try: self.root.update()
        except tk.TclError: self._alive=False
    @property
    def age(self): return self._age.get()
    @property
    def alive(self): return self._alive
    def _close(self): self._alive=False
    def destroy(self):
        try: self.root.destroy()
        except: pass


# ══════════════════════════════════════════════════════════════════════════════
# HUD
# ══════════════════════════════════════════════════════════════════════════════
def draw_hud(frame,cap_fps,inf_fps,age,result):
    h,w=frame.shape[:2]
    cv2.rectangle(frame,(0,0),(w,44),(0,0,0),-1)
    det="MediaPipe" if MEDIAPIPE_OK else "Haar"
    gpu="GPU/FP16" if USE_FP16 else "CPU/FP32"
    mode = result.get("mode","") if result else ""
    mode_str = {"landmark":"LM-align","bbox":"bbox-align","no_face":"no face","none":""}.get(mode,"")
    info = f"CAM {cap_fps:.0f}  INF {inf_fps:.0f} fps  |  {det}  |  {gpu}"
    if mode_str: info += f"  |  {mode_str}"
    cv2.putText(frame,info,(10,29),cv2.FONT_HERSHEY_SIMPLEX,0.50,(80,210,100),1,cv2.LINE_AA)
    if age>0:
        txt=f"Age +{age} yrs"
        tw=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.52,1)[0][0]
        cv2.putText(frame,txt,(w-tw-12,29),cv2.FONT_HERSHEY_SIMPLEX,0.52,(80,160,255),1,cv2.LINE_AA)
    if result and result.get("bbox"):
        x,y,bw,bh=result["bbox"]
        if result.get("aged"):
            col = (0,220,80) if mode=="landmark" else (0,180,255)  # green=LM, blue=bbox
        else:
            col = (60,60,200)  # dark red = detected but not aged
        cv2.rectangle(frame,(x,y),(x+bw,y+bh),col,2)
    return frame


# ══════════════════════════════════════════════════════════════════════════════
# APP
# ══════════════════════════════════════════════════════════════════════════════
class App:
    WIN="Real-Time Face Aging Filter  [q/ESC=quit]"
    def __init__(self,cam_id=0,interval=2):
        self.interval=interval; self._fno=0
        print("\n"+"═"*58)
        print("  REAL-TIME FACE AGING FILTER  (Snapchat-style)")
        print("═"*58)
        print("[1/3] Pre-building wrinkle templates …")
        WRINKLES.build(1.0)
        print("[2/3] Starting face processor …")
        self.proc=FaceProcessor()
        print("[3/3] Starting threads …")
        self.cap=CaptureThread(cam_id)
        self.inf=InferenceThread(self.proc)
        self.cap.start(); self.inf.start()
        self.smooth=Smoother(alpha=0.50)
        self.last=None
        self.panel=ControlPanel()
        print("═"*58+"\n  Ready!  Use slider or keys 1/2/3 for +10/+20/+40 years.\n"+"═"*58+"\n")

    def run(self):
        cv2.namedWindow(self.WIN,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN,1280,720)
        while self.panel.alive:
            self.panel.tick()
            age=self.panel.age
            frame=self.cap.get()
            if frame is None: cv2.waitKey(1); continue
            self._fno+=1
            if self._fno%self.interval==0: self.inf.submit(frame,age)
            res=self.inf.get()
            if res is not None:
                self.last=res
                if res["aged"]: self.smooth.update(res["frame"])
                else: self.smooth.reset()
            if self.last and self.last["aged"] and age>0 and self.smooth._buf is not None:
                disp=self.smooth._buf.astype(np.uint8).copy()
            else:
                disp=frame.copy()
            disp=draw_hud(disp,self.cap.fps,self.inf.fps,age,self.last)
            cv2.imshow(self.WIN,disp)
            key=cv2.waitKey(1)&0xFF
            if key in (ord("q"),27): break
            elif key==ord("0"): self.panel._preset(0)
            elif key==ord("1"): self.panel._preset(10)
            elif key==ord("2"): self.panel._preset(20)
            elif key==ord("3"): self.panel._preset(40)
            elif key==ord("s"):
                fn=f"aging_{int(time.time())}.png"
                cv2.imwrite(fn,disp); print(f"Saved: {fn}")
        self._shutdown()

    def _shutdown(self):
        print("\nShutting down …")
        self.cap.stop(); self.inf.stop()
        cv2.destroyAllWindows(); self.panel.destroy()
        self.cap.join(timeout=2); self.inf.join(timeout=2)
        print("Done.")

def main():
    ap=argparse.ArgumentParser(description="Real-Time Face Aging Filter")
    ap.add_argument("--camera",  type=int,default=0)
    ap.add_argument("--interval",type=int,default=2,
                    help="Run aging every N frames (default 2, lower=faster)")
    args=ap.parse_args()
    App(cam_id=args.camera,interval=args.interval).run()

if __name__=="__main__":
    main()