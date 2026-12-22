#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolo_monitor.py - Kamera real-time + pengenalan objek (YOLO) + status slot + pesan ke aplikasi.

Beda dengan parking_monitor.py: di sini objek DIKENALI dan diberi kotak + label (mis. "car 0.87"),
lalu slot dianggap terisi bila kotak mobil berada di dalam slot. Tidak perlu gambar "kosong".
Slot tetap diambil dari slots.json hasil:  python parking_monitor.py calibrate ...

Pemasangan : python -m pip install ultralytics opencv-python numpy requests
Contoh     :
  python yolo_monitor.py --source 1 --classes all --show          (lihat apa yang dikenali model)
  python yolo_monitor.py --source 1 --webhook http://ALAMAT-APLIKASI/parkir --show
  python yolo_monitor.py --source 1 --model best.pt --show         (model hasil latihan sendiri)
Letakkan file ini di folder yang SAMA dengan parking_monitor.py dan slots.json.
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dashboard
import parking_monitor as pm  # memakai ulang FrameSource, Notifier, make_event, poly_px

PANDUAN = """
Jalankan dari Command Prompt (bukan tombol Run), di folder yang berisi file ini:

  python yolo_monitor.py --source 1 --classes all --show

 - Angka 1 = nomor kamera (cek dengan: python parking_monitor.py cameras)
 - slots.json harus sudah ada (python parking_monitor.py calibrate --source 1)
 - Belum terpasang : python -m pip install ultralytics opencv-python numpy requests
 - Bantuan lengkap : python yolo_monitor.py --help
"""


# ----------------------------------------------------------------------------
# Model dan deteksi
# ----------------------------------------------------------------------------
def load_model(path):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Paket 'ultralytics' belum terpasang.\nJalankan: python -m pip install ultralytics")
    return YOLO(path)  # model bawaan (mis. yolov8n.pt) diunduh otomatis pertama kali (perlu internet)


def resolve_classes(model, spec):
    """None = terima semua kelas. 'auto' = car/truck untuk model bawaan (80 kelas), semua untuk
    model buatan sendiri (kelasnya sedikit)."""
    spec = spec.strip().lower()
    if spec == "all":
        return None
    if spec == "auto":
        return None if len(model.names) < 20 else {"car", "truck"}
    return {s.strip() for s in spec.split(",") if s.strip()}


def detect(model, frame, conf, imgsz, allowed, label=None):
    r = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    dets = []
    for b in r.boxes:
        name = r.names[int(b.cls[0])]
        if allowed is not None and name not in allowed:
            continue
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        if label:  # tampilkan semua objek yang dihitung dengan satu nama (mis. "car")
            name = label
        dets.append({"name": name, "conf": float(b.conf[0]), "box": (x1, y1, x2, y2)})
    return dets


# ----------------------------------------------------------------------------
# Deteksi tanpa model (selisih dengan foto layout kosong)
# ----------------------------------------------------------------------------
class BgDetector:
    """Deteksi benda di atas layout dengan membandingkan foto layout KOSONG (reference.png).

    Tidak bergantung pada bentuk, jadi mobil mainan apa pun terdeteksi dan diberi nama `label`
    (mis. "car"). Tiap benda menjadi satu kotak, termasuk yang di luar slot, dan benda yang
    menyentuh dua slot tetap satu deteksi (bukan dua).
    """

    def __init__(self, ref_bgr, pix=25, min_area=0.004, label="car", work_w=480):
        rh, rw = ref_bgr.shape[:2]
        self.w, self.h = work_w, int(round(work_w * rh / rw))
        self.pix, self.min_area, self.label = pix, min_area, label
        self.ref = self._prep(ref_bgr)
        self.k3 = np.ones((3, 3), np.uint8)
        self.k7 = np.ones((7, 7), np.uint8)

    def _prep(self, bgr):
        small = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)

    def detect(self, frame):
        cur = self._prep(frame)
        # kompensasi perubahan terang global (lampu/awan) agar bayangan cahaya tidak terbaca benda
        gain = np.clip(np.median((cur + 1.0) / (self.ref + 1.0), axis=(0, 1)), 0.6, 1.6)
        diff = np.abs(cur - self.ref * gain).max(axis=2)
        b = (diff > self.pix).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, self.k3)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, self.k7)  # menyatukan roda + bodi
        self.last_mask = b
        n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        fh, fw = frame.shape[:2]
        sx, sy = fw / self.w, fh / self.h
        dets = []
        changed = float(b.sum()) / (self.w * self.h)
        if changed > 0.35 and not getattr(self, "_warned", False):
            self._warned = True
            print("PERINGATAN: %.0f%% gambar berbeda dari reference.png. Foto layout kosong tidak "
                  "cocok (kamera/resolusi/cahaya berubah). Ambil ulang: py parking_monitor.py "
                  "reference --source N" % (100 * changed))
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in st[i]]
            if area < self.min_area * self.w * self.h:
                continue  # bercak/debu kecil
            if area > 0.5 * self.w * self.h:
                continue  # hampir seluruh gambar: referensi tidak cocok, bukan mobil
            dets.append({"name": self.label, "conf": 1.0, "noconf": True,
                         "box": (x * sx, y * sy, (x + w) * sx, (y + h) * sy)})
        return dets


class ColorDetector:
    """Deteksi benda berwarna di atas layout TANPA foto layout kosong dan tanpa model.

    Meja/kertas adalah latar yang warnanya hampir sama di mana-mana; mobil mainan berwarna cerah
    (hijau, biru, merah, ...) jelas berbeda. Warna latar diambil dari median gambar, jadi
    perubahan terang lampu atau kamera yang bergeser sedikit tidak merusak hasil.
    Pencarian dibatasi di sekitar slot (ROI) supaya karpet/benda di tepi meja tidak ikut terbaca.
    """

    def __init__(self, chroma=26, min_area=0.004, label="car", work_w=480, margin=0.08):
        self.chroma, self.min_area, self.label = chroma, min_area, label
        self.w, self.margin, self.h, self.roi = work_w, margin, None, None
        self.k3 = np.ones((3, 3), np.uint8)
        self.k5 = np.ones((5, 5), np.uint8)
        self.k7 = np.ones((7, 7), np.uint8)
        self.k15 = np.ones((15, 15), np.uint8)

    def set_roi(self, slots_px, frame_w, frame_h):
        """Area pencarian = pembungkus (convex hull) semua slot, diperlebar sedikit."""
        self.h = int(round(self.w * frame_h / frame_w))
        pts = np.concatenate([p for p in slots_px.values()]).astype(np.float32)
        pts = pts * np.array([self.w / frame_w, self.h / frame_h], np.float32)
        hull = cv2.convexHull(pts).astype(np.int32)
        m = np.zeros((self.h, self.w), np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        k = max(3, int(self.margin * self.w) | 1)
        self.roi = cv2.dilate(m, np.ones((k, k), np.uint8))

    def detect(self, frame):
        fh, fw = frame.shape[:2]
        if self.roi is None:
            self.h = int(round(self.w * fh / fw))
            self.roi = np.ones((self.h, self.w), np.uint8)
        small = cv2.GaussianBlur(cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA),
                                 (5, 5), 0)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        inside = self.roi.astype(bool)
        ma, mb, mL = np.median(a[inside]), np.median(b[inside]), np.median(L[inside])
        mask = (np.hypot(a - ma, b - mb) > self.chroma)
        # roda hitam: ikut dihitung bila menempel pada bagian berwarna
        dark = cv2.morphologyEx((L < mL * 0.45).astype(np.uint8), cv2.MORPH_OPEN, self.k5)
        near = cv2.dilate(mask.astype(np.uint8), self.k15)
        m = (mask | ((dark > 0) & (near > 0))).astype(np.uint8) & self.roi
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k3)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k7)
        self.last_mask = m
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        sx, sy = fw / self.w, fh / self.h
        dets = []
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in st[i]]
            if area < self.min_area * self.w * self.h:
                continue  # bercak kecil
            dets.append({"name": self.label, "conf": 1.0, "noconf": True,
                         "box": (x * sx, y * sy, (x + w) * sx, (y + h) * sy)})
        return dets


def _box_overlap(a, b):
    """Bagian kotak a yang berada di dalam kotak b (0..1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


IGNORE_CLASSES = {"dining table", "bench", "couch", "bed", "tv", "chair", "potted plant"}


def merge_hybrid(blobs, yolo_dets, frame_wh, min_cover=0.3, max_frac=0.35):
    """Gabungkan: benda berwarna = 'car'; objek YOLO lain (mis. person) tetap ditampilkan dengan
    namanya sendiri. Deteksi YOLO yang menumpuk pada benda berwarna dibuang (itu mobilnya, yang
    salah dibaca YOLO sebagai skateboard/book/dll.), begitu juga kotak raksasa (meja)."""
    fw, fh = frame_wh
    keep = list(blobs)
    for d in yolo_dets:
        x1, y1, x2, y2 = d["box"]
        if (x2 - x1) * (y2 - y1) > max_frac * fw * fh or d["name"] in IGNORE_CLASSES:
            continue
        if any(_box_overlap(d["box"], bl["box"]) >= min_cover or
               _box_overlap(bl["box"], d["box"]) >= 0.5 for bl in blobs):
            continue
        keep.append(d)
    return keep


# ----------------------------------------------------------------------------
# Penentuan slot dari posisi kotak
# ----------------------------------------------------------------------------
def _orient(poly):
    poly = np.asarray(poly, np.float32)
    return poly[::-1].copy() if cv2.contourArea(poly, True) < 0 else poly


def assign(dets, slots_px, min_overlap=0.4, full_overlap=0.75):
    """Tiap kotak dimasukkan ke slot yang paling banyak menampungnya.
    frac = bagian kotak yang berada di dalam slot.
      frac >= full_overlap          : parkir rapi di dalam marka
      min_overlap <= frac < full    : terhitung di slot itu, tetapi MELEWATI marka
      frac < min_overlap            : tidak dihitung (bukan di slot mana pun)
    Mengembalikan {id_slot: deteksi terbaik}; tiap deteksi diberi kunci slot/frac/outside."""
    per_slot = {}
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        rect = _orient([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        box_area = max((x2 - x1) * (y2 - y1), 1.0)
        best_id, best = None, 0.0
        for sid, poly in slots_px.items():
            area, _ = cv2.intersectConvexConvex(_orient(poly), rect)
            frac = float(area) / box_area
            if frac > best:
                best_id, best = sid, frac
        d["frac"] = best
        d["slot"] = best_id if best >= min_overlap else None
        d["outside"] = d["slot"] is not None and best < full_overlap
        if d["slot"] is not None:
            cur = per_slot.get(d["slot"])
            if cur is None or best > cur["frac"]:
                per_slot[d["slot"]] = d
    return per_slot



# ----------------------------------------------------------------------------
# Analisis PER SLOT (mobil berdempetan tetap terpisah, 10 slot bisa terisi bersamaan)
# ----------------------------------------------------------------------------
class SlotAnalyzer:
    """Menilai tiap slot sendiri-sendiri dari mask benda (bukan dari kotak gabungan).

    - cover  : berapa bagian slot yang tertutup benda. Mobil yang berdempetan boleh menyatu di
               gambar; setiap slot tetap dihitung dari piksel di dalam poligonnya sendiri.
    - moving : ada gerakan di slot dalam ~0,4 detik terakhir (mobil sedang lewat / tangan).
               Slot yang belum terisi hanya dianggap "calon" selama benda masih bergerak, jadi
               TIDAK dihitung terisi. Setelah benda diam dan bertahan selama --hold-on, baru terisi.
    - Slot yang sudah terisi tidak dilepas hanya karena ada gerakan kecil (tangan merapikan).
    """

    def __init__(self, slots_px, fw, fh, work_w=480, cover_on=0.30, cover_off=0.15,
                 move_frac=0.05, lag=0.4, label="car", min_area=0.004):
        self.w = work_w
        self.h = int(round(work_w * fh / fw))
        self.sx, self.sy = fw / self.w, fh / self.h
        self.cover_on, self.cover_off = cover_on, cover_off
        self.move_frac, self.lag, self.label, self.min_area = move_frac, lag, label, min_area
        self.masks, self.area, self.zone = {}, {}, {}
        allm = np.zeros((self.h, self.w), np.uint8)
        scale = np.array([self.w / fw, self.h / fh], np.float32)
        for sid, p in slots_px.items():
            m = np.zeros((self.h, self.w), np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(p, np.float32) * scale).astype(np.int32)], 1)
            self.masks[sid] = m.astype(bool)
            self.area[sid] = max(int(m.sum()), 1)
            allm |= m
        k = max(3, int(0.05 * self.w) | 1)
        kern = np.ones((k, k), np.uint8)
        self.near_any = cv2.dilate(allm, kern).astype(bool)
        free = ~allm.astype(bool)
        for sid, m in self.masks.items():  # slot + pinggiran yang bukan milik slot lain
            self.zone[sid] = (m | (cv2.dilate(m.astype(np.uint8), kern).astype(bool) & free))
        self.hist = collections.deque()

    def _motion(self, frame, now):
        g = cv2.cvtColor(cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        while len(self.hist) > 1 and now - self.hist[1][0] >= self.lag:
            self.hist.popleft()
        ref = None
        if self.hist and now - self.hist[0][0] >= self.lag * 0.5:
            ref = self.hist[0][1]
        self.hist.append((now, g))
        if ref is None:
            return None
        d = g - ref
        d -= np.median(d)  # abaikan perubahan terang global
        return np.abs(d) > 20

    def analyze(self, mask, frame, occ_state, now=None):
        """Mengembalikan (info_per_slot, deteksi_di_luar_slot)."""
        now = time.time() if now is None else now
        motion = self._motion(frame, now) if self.move_frac > 0 else None
        mb = mask.astype(bool)
        info = {}
        for sid, m in self.masks.items():
            occ = occ_state.get(sid, False)
            cover = float((mb & m).sum()) / self.area[sid]
            present = cover >= (self.cover_off if occ else self.cover_on)
            moving = bool(motion is not None and
                          float((motion & m).sum()) / self.area[sid] > self.move_frac)
            box, outside = None, False
            if present:
                ys, xs = np.nonzero(mb & self.zone[sid])
                box = (xs.min() * self.sx, ys.min() * self.sy,
                       (xs.max() + 1) * self.sx, (ys.max() + 1) * self.sy)
                ring = float((mb & self.zone[sid] & ~m).sum()) / self.area[sid]
                outside = ring > 0.12
            info[sid] = {"cover": cover, "present": present, "moving": moving, "box": box,
                         "outside": outside, "raw": present and (occ or not moving)}
        # benda di luar semua slot (mis. mobil yang sedang di tengah meja)
        left = (mb & ~self.near_any).astype(np.uint8)
        left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
        extra = []
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in st[i]]
            if area < self.min_area * self.w * self.h:
                continue
            extra.append({"name": self.label, "conf": 1.0, "noconf": True, "slot": None,
                          "outside": False, "frac": 0.0,
                          "box": (x * self.sx, y * self.sy, (x + w) * self.sx, (y + h) * self.sy)})
        return info, extra


class YoloSlots:
    """Status slot dengan peredam (anti-berkedip).

    Tanpa jeda (hold = 0): status berubah setelah beberapa frame berturut-turut (confirm_*).
    Dengan jeda (hold_on / hold_off dalam DETIK): status baru berubah bila selama jeda itu
    mayoritas frame (vote_on / vote_off) mendukung perubahan. Deteksi yang putus-putus
    (mis. keyakinan 0,28) tidak membuat status berkedip, dan tidak ada pesan palsu.
    """

    def __init__(self, slots, confirm_on=4, confirm_off=8, hold_on=0.0, hold_off=0.0,
                 vote_on=0.6, vote_off=0.8):
        self.slots = slots
        self.confirm_on, self.confirm_off = confirm_on, confirm_off
        self.hold_on, self.hold_off = hold_on, hold_off
        self.vote_on, self.vote_off = vote_on, vote_off
        self.state = {s["id"]: {"occ": False, "cnt": 0, "outside": False, "name": "",
                                "hist": collections.deque(), "cand": False, "moving": False}
                      for s in slots}

    def _timed_change(self, st, raw, now):
        """True bila jendela waktu cukup panjang dan mayoritas frame mendukung perubahan."""
        target = not st["occ"]
        hold = self.hold_on if target else self.hold_off
        need = self.vote_on if target else self.vote_off
        h = st["hist"]
        if not h or now - h[0][0] < hold * 0.9:  # riwayat belum mencakup seluruh jeda
            return False
        win = [r for t, r in h if now - t <= hold]
        if len(win) < 3:
            return False
        return sum(1 for r in win if r == target) / len(win) >= need

    def update(self, per_slot, now=None):
        now = time.time() if now is None else now
        changes = []
        keep = max(self.hold_on, self.hold_off) + 1.0
        for sid, st in self.state.items():
            raw = sid in per_slot
            if raw:
                st["outside"], st["name"] = per_slot[sid]["outside"], per_slot[sid]["name"]
            h = st["hist"]
            h.append((now, raw))
            while h and now - h[0][0] > keep:
                h.popleft()
            target_hold = self.hold_on if not st["occ"] else self.hold_off
            if target_hold > 0:
                if raw != st["occ"] and self._timed_change(st, raw, now):
                    st["occ"] = not st["occ"]
                    h.clear()
                    changes.append((sid, st["occ"]))
                continue
            if raw != st["occ"]:  # cara lama: frame berturut-turut
                st["cnt"] += 1
                if st["cnt"] >= (self.confirm_on if raw else self.confirm_off):
                    st["occ"], st["cnt"] = raw, 0
                    changes.append((sid, raw))
            else:
                st["cnt"] = 0
        return changes

    def status(self):
        occ = {sid: st["occ"] for sid, st in self.state.items()}
        n = sum(occ.values())
        out = {sid: bool(st["occ"] and st["outside"]) for sid, st in self.state.items()}
        return {"slots": occ, "occupied": n, "free": len(occ) - n, "total": len(occ),
                "outside": out}


# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
def draw(frame, slots_px, ys, dets, fps):
    vis = frame.copy()
    for sid, poly in slots_px.items():
        st = ys.state[sid]
        col = (0, 140, 255) if (st["occ"] and st["outside"]) else (0, 0, 220) if st["occ"] \
            else (0, 215, 255) if st.get("cand") else (0, 180, 0)
        p = np.round(poly).astype(np.int32)
        ov = vis.copy()
        cv2.fillPoly(ov, [p], col)
        vis = cv2.addWeighted(ov, 0.22, vis, 0.78, 0)
        cv2.polylines(vis, [p], True, col, 2)
        cx, cy = p.mean(axis=0).astype(int)
        cv2.putText(vis, sid, (cx - 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(vis, sid, (cx - 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 1)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        cand = d.get("cand")
        col = (150, 150, 150) if d["slot"] is None else (0, 215, 255) if cand \
            else (0, 140, 255) if d["outside"] else (0, 220, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        label = d["name"] if d.get("noconf") else "%s %.2f" % (d["name"], d["conf"])
        if cand:
            label += " melintas" if d.get("moving") else " memastikan..."
        elif d["outside"]:
            label += " melewati marka"
        cv2.rectangle(vis, (x1, max(y1 - 20, 0)), (x1 + 9 * len(label) + 6, max(y1, 20)), col, -1)
        cv2.putText(vis, label, (x1 + 3, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1)
    st = ys.status()
    cv2.rectangle(vis, (0, 0), (430, 34), (0, 0, 0), -1)
    cv2.putText(vis, "Kosong %d/%d  Objek %d  FPS %.1f" % (st["free"], st["total"], len(dets), fps),
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


# ----------------------------------------------------------------------------
def main():
    if len(sys.argv) == 1:
        print(PANDUAN)
        return
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="nomor kamera / URL / file / folder gambar")
    ap.add_argument("--slots", default="slots.json")
    ap.add_argument("--detector", choices=["yolo", "bg", "color", "hybrid"], default="yolo",
                    help="yolo = model YOLO; color = benda berwarna cerah di atas layout (tanpa foto "
                         "kosong, tanpa model); hybrid = color + YOLO untuk objek lain (person, dll.) "
                         "[disarankan]; bg = selisih dengan foto layout kosong (--reference)")
    ap.add_argument("--reference", default="reference.png", help="foto layout kosong (mode bg)")
    ap.add_argument("--pix", type=int, default=25, help="mode bg: selisih warna per piksel (0..255)")
    ap.add_argument("--chroma", type=float, default=26,
                    help="mode color/hybrid: seberapa beda warna benda dari meja (turunkan bila mobil "
                         "tidak terdeteksi, naikkan bila meja/bayangan ikut terbaca)")
    ap.add_argument("--other-conf", type=float, default=0.4,
                    help="mode hybrid: keyakinan minimal untuk objek YOLO selain mobil (person, dll.)")
    ap.add_argument("--min-area", type=float, default=0.004,
                    help="mode bg: luas benda minimal sebagai bagian dari gambar (abaikan bercak)")
    ap.add_argument("--model", default="yolov8n.pt", help="bawaan, atau best.pt hasil latihan")
    ap.add_argument("--classes", default="auto",
                    help="'auto', 'all' (semua), atau nama kelas dipisah koma, mis. car,truck")
    ap.add_argument("--label", help="beri nama ini (mis. car) pada SEMUA objek yang terdeteksi; "
                    "berguna bila mobil mainan dibaca YOLO sebagai nama lain (skateboard, dll.)")
    ap.add_argument("--conf", type=float, default=0.25, help="ambang keyakinan (turunkan bila mobil mainan tidak terdeteksi)")
    ap.add_argument("--imgsz", type=int, default=640, help="ukuran masukan model (kecilkan agar lebih cepat)")
    ap.add_argument("--cover-on", type=float, default=0.30,
                    help="mode color/bg/hybrid: bagian slot yang harus tertutup benda agar dianggap ada mobil")
    ap.add_argument("--cover-off", type=float, default=0.15,
                    help="... batas untuk melepas slot yang sudah terisi (lebih rendah = lebih stabil)")
    ap.add_argument("--move-frac", type=float, default=0.05,
                    help="gerakan di slot (bagian luas slot) yang dianggap 'masih lewat'; 0 = matikan")
    ap.add_argument("--min-overlap", type=float, default=0.4)
    ap.add_argument("--full-overlap", type=float, default=0.75)
    ap.add_argument("--confirm", type=int, default=4, help="frame berturut-turut sebelum slot jadi terisi")
    ap.add_argument("--confirm-off", type=int, default=8, help="... sebelum slot jadi kosong")
    ap.add_argument("--hold-on", type=float, default=2.0,
                    help="jeda (detik) sebelum slot dianggap TERISI; 0 = pakai --confirm (frame)")
    ap.add_argument("--hold-off", type=float, default=4.0,
                    help="jeda (detik) sebelum slot dianggap KOSONG; 0 = pakai --confirm-off")
    ap.add_argument("--dashboard-port", type=int, default=0,
                    help="buka dasbor web di port ini, mis. 8000 (http://localhost:8000)")
    ap.add_argument("--login", action="store_true",
                    help="wajibkan login di web (akun dibuat dengan admin_token.py). Bawaan: terbuka "
                         "untuk siapa pun yang punya link")
    ap.add_argument("--dashboard-host", default="0.0.0.0",
                    help="0.0.0.0 = bisa dibuka dari HP/laptop lain di WiFi yang sama (bawaan, "
                         "perlu login); 127.0.0.1 = hanya laptop ini")
    ap.add_argument("--status-file", help="tulis status terbaru ke file JSON ini (untuk aplikasi)")
    ap.add_argument("--resolution", default="1280x720",
                    help="resolusi kamera, mis. 1280x720, 1920x1080, atau auto (bawaan kamera)")
    ap.add_argument("--name", default="Parkir Prototipe")
    ap.add_argument("--webhook")
    ap.add_argument("--status-url")
    ap.add_argument("--telegram-token")
    ap.add_argument("--telegram-chat")
    ap.add_argument("--interval", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="tampilkan jendela (tekan q untuk keluar)")
    ap.add_argument("--debug-dir")
    ap.add_argument("--log", default="events.jsonl")
    args = ap.parse_args()
    pm.set_resolution(args.resolution)

    if args.show:
        pm._need_gui()
    if not os.path.isfile(args.slots):
        sys.exit("File slot tidak ditemukan: %s\nJalankan dulu: python parking_monitor.py calibrate"
                 % args.slots)
    slots = json.load(open(args.slots, encoding="utf-8"))["slots"]
    bgdet = colordet = model = allowed = None
    if args.detector == "bg":
        ref = cv2.imread(args.reference)
        if ref is None:
            sys.exit("Foto layout kosong tidak ditemukan: %s\nJalankan dulu: py parking_monitor.py "
                     "reference --source 1 (layout harus kosong)" % args.reference)
        bgdet = BgDetector(ref, args.pix, args.min_area, args.label or "car")
        print("Mode deteksi: selisih dengan layout kosong (tanpa model YOLO)")
    elif args.detector in ("color", "hybrid"):
        colordet = ColorDetector(args.chroma, args.min_area, args.label or "car")
        if args.detector == "hybrid":
            model = load_model(args.model)
            print("Mode deteksi: benda berwarna = car, objek lain dibaca YOLO")
        else:
            print("Mode deteksi: benda berwarna = car (tanpa model YOLO)")
    else:
        model = load_model(args.model)
        allowed = resolve_classes(model, args.classes)
        print("Kelas dihitung:", "semua" if allowed is None else ", ".join(sorted(allowed)))

    ys = YoloSlots(slots, args.confirm, args.confirm_off, args.hold_on, args.hold_off)
    dash = dashboard.Dashboard(args.dashboard_port, args.status_file, args.dashboard_host,
                               args.name, wajib_login=args.login) \
        if (args.dashboard_port or args.status_file) else None
    if dash and args.dashboard_port:
        print("Dasbor: http://localhost:%d" % args.dashboard_port)
    last_msg = "Pemantauan dimulai."
    if dash:
        dash.update(ys.status(), last_msg, force=True)
    src = pm.FrameSource(args.source)
    notifier = pm.Notifier(args.webhook, args.status_url, args.telegram_token,
                           args.telegram_chat, args.log)
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
    notifier.send(pm.make_event("monitor_started", "%s: pemantauan YOLO dimulai, %d slot." % (
        args.name, len(slots)), ys))

    slots_px, full_before, n, fps = None, False, 0, 0.0
    analyzer = None
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            h, w = frame.shape[:2]
            if slots_px is None:
                slots_px = {s["id"]: pm.poly_px(s["poly"], w, h) for s in slots}
                if colordet is not None:
                    colordet.set_roi(slots_px, w, h)
                if colordet is not None or bgdet is not None:
                    analyzer = SlotAnalyzer(slots_px, w, h, cover_on=args.cover_on,
                                            cover_off=args.cover_off, move_frac=args.move_frac,
                                            label=args.label or "car", min_area=args.min_area)
            t0 = time.time()
            if analyzer is not None:
                # mode berbasis mask: tiap slot dinilai sendiri, mobil berdempetan tidak menyatu
                det_obj = colordet if colordet is not None else bgdet
                blobs = det_obj.detect(frame)
                others = []
                if model is not None:  # hybrid: objek lain (person, dll.) dari YOLO
                    yolo = detect(model, frame, args.other_conf, args.imgsz, None)
                    others = [d for d in merge_hybrid(blobs, yolo, (w, h)) if not d.get("noconf")]
                occ_state = {sid: st_["occ"] for sid, st_ in ys.state.items()}
                info, extra = analyzer.analyze(det_obj.last_mask, frame, occ_state)
                per_slot, dets = {}, list(extra)
                for sid, i in info.items():
                    cand = i["present"] and not occ_state[sid]
                    ys.state[sid]["cand"], ys.state[sid]["moving"] = cand, i["moving"]
                    if i["present"]:
                        d = {"name": args.label or "car", "conf": 1.0, "noconf": True, "box": i["box"],
                             "slot": sid, "outside": i["outside"], "frac": i["cover"],
                             "cand": cand, "moving": i["moving"]}
                        dets.append(d)
                        if i["raw"]:
                            per_slot[sid] = d
                for sid, d in assign(others, slots_px, args.min_overlap, args.full_overlap).items():
                    if sid not in per_slot:
                        per_slot[sid] = d
                        ys.state[sid]["cand"] = ys.state[sid]["cand"] or not occ_state[sid]
                dets += others
            else:
                dets = detect(model, frame, args.conf, args.imgsz, allowed, args.label)
                per_slot = assign(dets, slots_px, args.min_overlap, args.full_overlap)
            changes = ys.update(per_slot)

            st = ys.status()
            free_run = st["free"] + sum(1 if occ else -1 for _, occ in changes)
            for sid, occ in changes:
                free_run += -1 if occ else 1
                s = ys.state[sid]
                if occ:
                    note = ", melewati marka" if s["outside"] else ""
                    msg = "%s: slot %s TERISI (%s terdeteksi%s). Sisa kosong %d/%d." % (
                        args.name, sid, s["name"] or "objek", note, free_run, st["total"])
                else:
                    msg = "%s: slot %s KOSONG kembali. Sisa kosong %d/%d." % (
                        args.name, sid, free_run, st["total"])
                print(msg)
                last_msg = msg
                ev = pm.make_event("slot_occupied" if occ else "slot_vacated", msg, ys, sid)
                ev["free"], ev["occupied"] = free_run, st["total"] - free_run
                if occ:
                    ev["outside_marka"] = bool(s["outside"])
                    ev["object"] = s["name"]
                notifier.send(ev)
            full = ys.status()["free"] == 0
            if full != full_before:
                full_before = full
                msg = ("%s: PARKIR PENUH." if full else "%s: parkir tersedia lagi.") % args.name
                print(msg)
                notifier.send(pm.make_event("parking_full" if full else "parking_available",
                                            msg, ys))

            if dash:
                dash.update(ys.status(), last_msg, force=bool(changes))
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 / max(dt, 1e-3) if fps else 1.0 / max(dt, 1e-3)
            if args.show or args.debug_dir:
                vis = draw(frame, slots_px, ys, dets, fps)
                if args.debug_dir and (changes or n == 0):
                    cv2.imwrite(os.path.join(args.debug_dir, "frame_%06d.png" % n), vis)
                if args.show:
                    pm.show_window("Parkir YOLO", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
            if args.interval:
                time.sleep(args.interval)
    finally:
        src.release()
        notifier.close()
        if dash:
            dash.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
