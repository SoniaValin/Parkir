#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parking_monitor.py - Deteksi slot parkir terisi (mobil mainan) dan kirim pesan ke aplikasi.

Cara kerja singkat
  1. kalibrasi : tandai slot pada foto layout (sekali, selama kamera tidak digeser).
  2. reference : ambil gambar layout KOSONG sebagai pembanding.
  3. run       : bandingkan tiap frame dengan gambar kosong. Slot yang berubah cukup luas
                 dianggap TERISI, lalu pesan dikirim ke aplikasi hanya saat status berubah.

Pemasangan : pip install opencv-python numpy requests
Contoh     :
  python parking_monitor.py calibrate --source 0 --per-column 5 --out slots.json
  python parking_monitor.py reference --source 0 --out reference.png
  python parking_monitor.py run --source 0 --slots slots.json --reference reference.png \
         --webhook http://192.168.1.10:5000/parkir --show
"""
import argparse
import datetime
import glob
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

try:
    import requests
except ImportError:  # requests hanya dibutuhkan untuk mengirim pesan
    requests = None

WORK_W = 640  # lebar gambar kerja; makin kecil makin cepat dan makin kebal noise
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


PANDUAN_SINGKAT = """
Program ini dijalankan dari TERMINAL / Command Prompt dengan perintah (bukan tombol Run).
Buka terminal di folder ini, lalu jalankan berurutan:

  0) python parking_monitor.py cameras                      (cari nomor kamera Anda)
  1) python parking_monitor.py calibrate --source 1 --per-column 5
  2) python parking_monitor.py reference --source 1
  3) python parking_monitor.py run --source 1 --show

 - Di Windows, kalau 'python' tidak dikenali, ganti dengan 'py'.
 - Angka 1 pada contoh = nomor kamera dari perintah 'cameras' (webcam bawaan laptop biasanya 0,
   kamera eksternal 1 atau 2). Bisa juga alamat video kamera ponsel/IP.
 - Bantuan lengkap : python parking_monitor.py --help
 - Belum terpasang : pip install opencv-python numpy requests
"""


def _need_gui():
    """Pastikan OpenCV bisa membuka jendela (bukan versi 'headless')."""
    try:
        cv2.namedWindow("cek")
        cv2.destroyWindow("cek")
    except cv2.error:
        sys.exit("OpenCV di komputer ini tidak bisa membuka jendela (kemungkinan versi 'headless').\n"
                 "Perbaiki dengan:\n  pip uninstall -y opencv-python-headless\n"
                 "  pip install opencv-python")


# ----------------------------------------------------------------------------
# Geometri slot
# ----------------------------------------------------------------------------
def column_slots(quad, n, prefix):
    """Bagi satu kolom (4 sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah; koordinat
    ternormalisasi 0..1) menjadi n slot sama besar dengan memperhitungkan perspektif kamera."""
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(src, np.float32(quad))
    slots = []
    for i in range(n):
        y0, y1 = i / n, (i + 1) / n
        pts = np.float32([[[0, y0], [1, y0], [1, y1], [0, y1]]])
        poly = cv2.perspectiveTransform(pts, H)[0]
        slots.append({"id": "%s%d" % (prefix, i + 1), "poly": poly.tolist()})
    return slots


def poly_px(poly, w, h):
    return np.array([[x * w, y * h] for x, y in poly], dtype=np.float32)


# ----------------------------------------------------------------------------
# Sumber gambar: webcam / kamera IP / video / foto / folder foto
# ----------------------------------------------------------------------------
RESOLUTION = (1280, 720)  # minta resolusi ini dari kamera; None = pakai bawaan kamera


def set_resolution(text):
    """'1280x720', '1920x1080', atau 'auto' (bawaan kamera, biasanya 640x480)."""
    global RESOLUTION
    t = str(text).lower().strip()
    if t in ("auto", "0", ""):
        RESOLUTION = None
        return
    try:
        w, h = t.split("x")
        RESOLUTION = (int(w), int(h))
    except ValueError:
        sys.exit("--resolution harus seperti 1280x720 atau 'auto'.")


def _apply_resolution(cap):
    if RESOLUTION and cap.isOpened():
        # MJPG membuat kamera USB mampu 720p/1080p dengan lancar
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
    return cap


def open_capture(src):
    """Buka kamera. Di Windows, kamera USB eksternal sering lebih stabil lewat DirectShow."""
    s = int(src) if str(src).isdigit() else src
    if os.name == "nt" and isinstance(s, int):
        cap = cv2.VideoCapture(s, cv2.CAP_DSHOW)
        if cap.isOpened():
            return _apply_resolution(cap)
        cap.release()
    return _apply_resolution(cv2.VideoCapture(s))


class FrameSource:
    def __init__(self, src):
        self.kind, self.cap, self.files, self.i, self.img = None, None, [], 0, None
        src = str(src)
        if os.path.isdir(src):
            self.kind = "dir"
            self.files = sorted(f for f in glob.glob(os.path.join(src, "*"))
                                if f.lower().endswith(IMG_EXT))
            if not self.files:
                sys.exit("Folder tidak berisi gambar: %s" % src)
        elif os.path.isfile(src) and src.lower().endswith(IMG_EXT):
            self.kind = "image"
            self.img = cv2.imread(src)
            if self.img is None:
                sys.exit("Gambar tidak bisa dibaca: %s" % src)
        else:
            self.kind = "cap"
            self.cap = open_capture(src)
            if not self.cap.isOpened():
                sys.exit("Kamera/video tidak bisa dibuka: %s\n"
                         "Cek nomor kamera dengan: python parking_monitor.py cameras" % src)

    def read(self):
        if self.kind == "image":
            return self.img.copy()
        if self.kind == "dir":
            if self.i >= len(self.files):
                return None
            f = cv2.imread(self.files[self.i])
            self.i += 1
            return f
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------------
# Inti deteksi
# ----------------------------------------------------------------------------
class SlotMonitor:
    """Membandingkan frame dengan gambar layout kosong untuk tiap slot.

    on_thr  : bagian slot yang harus berubah agar dianggap terisi (0..1)
    off_thr : bagian slot di bawah ini dianggap kosong lagi (histeresis, mencegah berkedip)
    pix_thr : selisih warna (0..255) agar sebuah piksel dianggap berubah
    confirm : jumlah frame berturut-turut sebelum status berubah (anti-gangguan sesaat)
    shrink  : poligon slot dikecilkan agar garis marka dan tepi tetangga tidak ikut dihitung
    """

    def __init__(self, slots, ref_bgr, on_thr=0.15, off_thr=0.07, pix_thr=25,
                 confirm=5, shrink=0.85, hold_on=0.0, hold_off=0.0):
        self.slots = slots
        self.on_thr, self.off_thr, self.pix_thr = on_thr, off_thr, pix_thr
        self.confirm = confirm
        self.hold_on, self.hold_off = hold_on, hold_off  # jeda minimal (detik), 0 = nonaktif
        rh, rw = ref_bgr.shape[:2]
        self.w, self.h = WORK_W, int(round(WORK_W * rh / rw))
        self.ref = self._prep(ref_bgr)
        self.k3 = np.ones((3, 3), np.uint8)
        self.k5 = np.ones((5, 5), np.uint8)
        self.masks = []
        for s in slots:
            p = poly_px(s["poly"], self.w, self.h)
            c = p.mean(axis=0)
            p = c + (p - c) * shrink
            m = np.zeros((self.h, self.w), np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            area = int(m.sum())
            if area < 200:
                print("PERINGATAN: slot %s hampir di luar gambar / terlalu kecil." % s["id"])
            self.masks.append((s["id"], m, max(area, 1)))
        self.state = {s["id"]: {"occ": False, "count": 0, "since": 0.0} for s in slots}

    def _prep(self, bgr):
        small = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)

    def score_frame(self, frame):
        cur = self._prep(frame)
        # kompensasi perubahan terang global (awan lewat, lampu): median rasio seluruh gambar
        gain = np.clip(np.median((cur + 1.0) / (self.ref + 1.0), axis=(0, 1)), 0.6, 1.6)
        diff = np.abs(cur - self.ref * gain).max(axis=2)
        binary = (diff > self.pix_thr).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.k3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self.k5)
        scores = {}
        for sid, mask, area in self.masks:
            n, _, st, _ = cv2.connectedComponentsWithStats(binary & mask, connectivity=8)
            blob = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0  # objek terbesar saja
            scores[sid] = blob / area
        return scores, binary

    def update(self, frame, now=None):
        scores, binary = self.score_frame(frame)
        now = time.time() if now is None else now
        changes = []
        for sid, sc in scores.items():
            st = self.state[sid]
            raw = (sc >= self.on_thr) if not st["occ"] else (sc > self.off_thr)
            if raw != st["occ"]:
                if st["count"] == 0:
                    st["since"] = now  # mulai berbeda dari status saat ini
                st["count"] += 1
                hold = self.hold_on if raw else self.hold_off
                if st["count"] >= self.confirm and now - st["since"] >= hold:
                    st["occ"], st["count"] = raw, 0
                    changes.append((sid, raw, sc))
            else:
                st["count"] = 0
        return scores, changes, binary

    def status(self):
        occ = {sid: st["occ"] for sid, st in self.state.items()}
        n_occ = sum(occ.values())
        return {"slots": occ, "occupied": n_occ, "free": len(occ) - n_occ, "total": len(occ)}

    def draw(self, frame, scores):
        h, w = frame.shape[:2]
        vis = frame.copy()
        for s in self.slots:
            occ = self.state[s["id"]]["occ"]
            col = (0, 0, 220) if occ else (0, 180, 0)
            p = np.round(poly_px(s["poly"], w, h)).astype(np.int32)
            ov = vis.copy()
            cv2.fillPoly(ov, [p], col)
            vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
            cv2.polylines(vis, [p], True, col, 2)
            cx, cy = p.mean(axis=0).astype(int)
            cv2.putText(vis, s["id"], (cx - 14, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 3)
            cv2.putText(vis, s["id"], (cx - 14, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 1)
            cv2.putText(vis, "%.2f" % scores.get(s["id"], 0), (cx - 16, cy + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        st = self.status()
        cv2.rectangle(vis, (0, 0), (300, 34), (0, 0, 0), -1)
        cv2.putText(vis, "Kosong %d / %d" % (st["free"], st["total"]), (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return vis


# ----------------------------------------------------------------------------
# Pengiriman pesan ke aplikasi (berjalan di thread terpisah agar video tidak tersendat)
# ----------------------------------------------------------------------------
class Notifier:
    def __init__(self, webhook=None, status_url=None, tg_token=None, tg_chat=None,
                 log_path="events.jsonl"):
        self.webhook, self.status_url = webhook, status_url
        self.tg_token, self.tg_chat, self.log_path = tg_token, tg_chat, log_path
        if (webhook or status_url or tg_token) and requests is None:
            sys.exit("Install dulu: pip install requests")
        self.q = queue.Queue()
        self.t = threading.Thread(target=self._worker, daemon=True)
        self.t.start()

    def send(self, event):
        self.q.put(event)

    def close(self, timeout=15):
        self.q.put(None)
        self.t.join(timeout)

    def _try(self, label, fn, tries=3):
        for i in range(tries):
            try:
                r = fn()
                if r.status_code < 400:
                    return
                err = "HTTP %d" % r.status_code
            except Exception as e:  # jaringan putus, server mati, dll.
                err = str(e)
            time.sleep(1.5 * (i + 1))
        print("GAGAL kirim (%s): %s" % (label, err))

    def _worker(self):
        while True:
            ev = self.q.get()
            if ev is None:
                break
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            if self.webhook:
                self._try("webhook", lambda: requests.post(self.webhook, json=ev, timeout=5))
            if self.status_url:  # cocok untuk Firebase Realtime Database (…/parkir.json)
                body = {k: ev[k] for k in ("slots", "occupied", "free", "total", "timestamp")}
                self._try("status", lambda: requests.put(self.status_url, json=body, timeout=5))
            if self.tg_token and self.tg_chat:
                url = "https://api.telegram.org/bot%s/sendMessage" % self.tg_token
                self._try("telegram", lambda: requests.post(
                    url, data={"chat_id": self.tg_chat, "text": ev["message"]}, timeout=5))


def make_event(kind, message, monitor, slot=None):
    ev = {"event": kind, "message": message,
          "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
    if slot:
        ev["slot"] = slot
    ev.update(monitor.status())
    return ev


# ----------------------------------------------------------------------------
# Perintah: calibrate
# ----------------------------------------------------------------------------
_WINDOWS = set()


def show_window(name, img, max_w=1280, max_h=900):
    """Tampilkan gambar di jendela yang bisa diperbesar (maximize) dengan rasio tetap.
    Ukuran awal disesuaikan ke layar; klik mouse tetap tepat pada koordinat gambar."""
    if name not in _WINDOWS:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        h, w = img.shape[:2]
        s = min(max_w / w, max_h / h)
        cv2.resizeWindow(name, int(w * s), int(h * s))
        _WINDOWS.add(name)
    cv2.imshow(name, img)


def warm_frame(src, seconds=2.0):
    """Baca frame selama beberapa detik (kamera USB perlu waktu menyesuaikan cahaya) dan
    kembalikan frame terakhir."""
    t0, frame = time.time(), None
    while time.time() - t0 < seconds:
        f = src.read()
        if f is not None:
            frame = f
        if src.kind != "cap":
            break
        time.sleep(0.03)
    return frame


def brightness(frame):
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def _put_lines(vis, lines):
    w = vis.shape[1]
    cv2.rectangle(vis, (0, 0), (w, 8 + 20 * len(lines)), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def _calibrate_gui(src, per_column):
    """Fase 1: tampilan langsung dari kamera, atur posisi lalu tekan SPASI untuk membekukan.
    Fase 2: klik sudut kolom/slot pada gambar yang dibekukan. Mengembalikan (slot, gambar)."""
    _need_gui()
    win = "Kalibrasi slot"
    pts, groups, mode = [], [], ["c"]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))

    mouse_on = [False]

    def show(img):
        show_window(win, img)
        if not mouse_on[0]:  # callback dipasang setelah jendela ada
            cv2.setMouseCallback(win, on_mouse)
            mouse_on[0] = True

    last, frame, misses = None, None, 0
    while frame is None:
        f = src.read()
        if f is not None:
            last = f
        if last is None:
            misses += 1
            if misses > 200:  # ~6 detik tanpa gambar
                cv2.destroyAllWindows()
                return [], None
            cv2.waitKey(30)
            continue
        vis = last.copy()
        lines = ["LIVE: atur kamera sampai seluruh layout terlihat jelas, lalu tekan SPASI",
                 "(q = batal)"]
        if brightness(last) < 15:
            lines.append("GAMBAR GELAP: cek tutup lensa, nomor kamera (--source), atau aplikasi lain "
                         "yang memakai kamera")
        _put_lines(vis, lines)
        show(vis)
        k = cv2.waitKey(30) & 0xFF
        if k == 32:
            frame = last.copy()
        elif k in (27, ord("q")):
            cv2.destroyAllWindows()
            return [], None

    h, w = frame.shape[:2]
    while True:
        if len(pts) == 4:
            quad = [(x / w, y / h) for x, y in pts]
            if mode[0] == "c":
                prefix = chr(ord("A") + sum(1 for g in groups if g["kind"] == "c"))
                groups.append({"kind": "c", "slots": column_slots(quad, per_column, prefix)})
            else:
                k = sum(1 for g in groups if g["kind"] == "s") + 1
                groups.append({"kind": "s", "slots": [{"id": "S%d" % k,
                                                        "poly": [list(p) for p in quad]}]})
            pts.clear()
        vis = frame.copy()
        for g in groups:
            for s in g["slots"]:
                p = np.round(poly_px(s["poly"], w, h)).astype(np.int32)
                cv2.polylines(vis, [p], True, (0, 200, 255), 2)
                cx, cy = p.mean(axis=0).astype(int)
                cv2.putText(vis, s["id"], (cx - 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 2)
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 5, (0, 0, 255), -1)
            cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        _put_lines(vis, [
            "MODE %s - klik 4 sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah" % (
                "KOLOM (%d slot)" % per_column if mode[0] == "c" else "SATU SLOT"),
            "m=ganti mode  u=undo  r=reset  ENTER=simpan  ESC=batal"])
        show(vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("m"):
            mode[0] = "s" if mode[0] == "c" else "c"
            pts.clear()
        elif k == ord("u"):
            if pts:
                pts.pop()
            elif groups:
                groups.pop()
        elif k == ord("r"):
            groups.clear()
            pts.clear()
        elif k in (13, ord("q")):
            break
        elif k == 27:
            groups.clear()
            break
    cv2.destroyAllWindows()
    return [s for g in groups for s in g["slots"]], frame


def cmd_calibrate(args):
    src = FrameSource(args.source)
    if args.column:  # tanpa jendela: "x1,y1,x2,y2,x3,y3,x4,y4:JUMLAH:AWALAN" (piksel)
        frame = warm_frame(src, 2.0)
        src.release()
        if frame is None:
            sys.exit("Tidak bisa membaca gambar dari sumber.")
        h, w = frame.shape[:2]
        slots = []
        for spec in args.column:
            coords, n, prefix = spec.split(":")
            v = [float(t) for t in coords.split(",")]
            if len(v) != 8:
                sys.exit("--column butuh 8 angka (4 titik x,y).")
            quad = [(v[i] / w, v[i + 1] / h) for i in range(0, 8, 2)]
            slots += column_slots(quad, int(n), prefix)
    else:
        slots, frame = _calibrate_gui(src, args.per_column)
        src.release()
        if frame is None:
            sys.exit("Tidak ada gambar dari kamera.\nCek nomor kamera dengan: py parking_monitor.py "
                     "cameras (lihat kolom kecerahan).")
        h, w = frame.shape[:2]
    if not slots:
        sys.exit("Tidak ada slot yang disimpan.")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"frame_size": [w, h], "slots": slots}, f, indent=1)
    prev = args.out.rsplit(".", 1)[0] + "_preview.png"
    dummy = SlotMonitor(slots, frame)
    cv2.imwrite(prev, dummy.draw(frame, {}))
    print("Tersimpan: %s (%d slot). Pratinjau: %s" % (args.out, len(slots), prev))


# ----------------------------------------------------------------------------
# Perintah: cameras
# ----------------------------------------------------------------------------
def cmd_cameras(args):
    found = False
    for i in range(args.max):
        cap = open_capture(i)
        frame = None
        if cap.isOpened():
            t0 = time.time()
            while time.time() - t0 < 1.5:  # beri waktu kamera menyesuaikan cahaya
                ok, fr = cap.read()
                if ok:
                    frame = fr
                time.sleep(0.05)
        cap.release()
        if frame is not None:
            found = True
            b = brightness(frame)
            note = "" if b >= 15 else "   <-- GELAP (lensa tertutup / bukan kamera utama?)"
            print("Kamera %d: terbaca, ukuran %dx%d, kecerahan %.0f/255%s"
                  % (i, frame.shape[1], frame.shape[0], b, note))
    if found:
        print("Pakai nomor yang kecerahannya wajar pada --source. Kamera eksternal biasanya "
              "1 atau 2 (0 = webcam bawaan laptop).")
    else:
        print("Tidak ada kamera yang terbaca. Cek kabel USB, tutup aplikasi lain yang memakai "
              "kamera (Zoom, Camera), lalu coba lagi.")


# ----------------------------------------------------------------------------
# Perintah: reference
# ----------------------------------------------------------------------------
def cmd_reference(args):
    src = FrameSource(args.source)
    warm_frame(src, 2.0)  # beri waktu kamera menyesuaikan cahaya
    acc, n = None, 0
    for _ in range(args.frames):
        f = src.read()
        if f is None:
            break
        acc = f.astype(np.float32) if acc is None else acc + f
        n += 1
        time.sleep(0.03)
    src.release()
    if not n:
        sys.exit("Tidak ada frame yang terbaca.")
    cv2.imwrite(args.out, (acc / n).astype(np.uint8))
    print("Gambar layout kosong tersimpan: %s (rata-rata %d frame)" % (args.out, n))


# ----------------------------------------------------------------------------
# Perintah: run
# ----------------------------------------------------------------------------
def cmd_run(args):
    if args.show:
        _need_gui()
    if not os.path.isfile(args.slots):
        sys.exit("File slot tidak ditemukan: %s\nJalankan dulu: python parking_monitor.py calibrate"
                 % args.slots)
    data = json.load(open(args.slots, encoding="utf-8"))
    ref = cv2.imread(args.reference)
    if ref is None:
        sys.exit("Gambar referensi tidak ditemukan: %s\nJalankan dulu: python parking_monitor.py "
                 "reference" % args.reference)
    mon = SlotMonitor(data["slots"], ref, args.on, args.off, args.pix, args.confirm,
                      hold_on=args.hold_on, hold_off=args.hold_off)
    dash = None
    if args.dashboard_port or args.status_file:
        import dashboard
        dash = dashboard.Dashboard(args.dashboard_port, args.status_file, args.dashboard_host,
                                   args.name)
        if args.dashboard_port:
            print("Dasbor: http://localhost:%d" % args.dashboard_port)
        dash.update(mon.status(), "Pemantauan dimulai.", force=True)
    last_msg = None
    notifier = Notifier(args.webhook, args.status_url, args.telegram_token,
                        args.telegram_chat, args.log)
    src = FrameSource(args.source)
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
    notifier.send(make_event("monitor_started",
                             "%s: pemantauan dimulai, %d slot." % (args.name, len(mon.slots)),
                             mon))
    full_before, n = False, 0
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            scores, changes, _ = mon.update(frame)
            st = mon.status()
            # bila beberapa slot berubah di frame yang sama, hitung sisa kosong berurutan
            free_run = st["free"] + sum(1 if o else -1 for _, o, _ in changes)
            for sid, occ, sc in changes:
                free_run += -1 if occ else 1
                if occ:
                    msg = "%s: slot %s TERISI (mobil terdeteksi). Sisa kosong %d/%d." % (
                        args.name, sid, free_run, st["total"])
                else:
                    msg = "%s: slot %s KOSONG kembali. Sisa kosong %d/%d." % (
                        args.name, sid, free_run, st["total"])
                print(msg)
                last_msg = msg
                ev = make_event("slot_occupied" if occ else "slot_vacated", msg, mon, sid)
                ev["free"], ev["occupied"] = free_run, st["total"] - free_run
                notifier.send(ev)
            full = mon.status()["free"] == 0
            if full != full_before:
                full_before = full
                msg = ("%s: PARKIR PENUH." if full else "%s: parkir tersedia lagi.") % args.name
                print(msg)
                notifier.send(make_event("parking_full" if full else "parking_available",
                                         msg, mon))
            if dash:
                dash.update(mon.status(), last_msg, force=bool(changes))
            if args.show or args.debug_dir:
                vis = mon.draw(frame, scores)
                if args.debug_dir and changes:
                    cv2.imwrite(os.path.join(args.debug_dir, "frame_%06d.png" % n), vis)
                if args.show:
                    show_window("Parkir", vis)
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
        cv2.destroyAllWindows() if args.show else None


# ----------------------------------------------------------------------------
def main():
    if len(sys.argv) == 1:  # dijalankan tanpa perintah (mis. tombol Run di editor)
        print(PANDUAN_SINGKAT)
        return
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="tandai slot pada gambar")
    c.add_argument("--source", default="0", help="0=webcam, URL kamera IP, file/folder gambar")
    c.add_argument("--per-column", type=int, default=5, help="jumlah slot per kolom (mode jendela)")
    c.add_argument("--column", action="append",
                   help="tanpa jendela: 'x1,y1,x2,y2,x3,y3,x4,y4:JUMLAH:AWALAN' (bisa berulang)")
    c.add_argument("--out", default="slots.json")
    c.add_argument("--resolution", default="1280x720",
        help="resolusi kamera, mis. 1280x720, 1920x1080, atau auto")
    c.set_defaults(fn=cmd_calibrate)

    m = sub.add_parser("cameras", help="cari nomor kamera yang terbaca")
    m.add_argument("--max", type=int, default=5, help="coba nomor 0 sampai max-1")
    m.add_argument("--resolution", default="1280x720",
        help="resolusi kamera, mis. 1280x720, 1920x1080, atau auto")
    m.set_defaults(fn=cmd_cameras)

    r = sub.add_parser("reference", help="ambil gambar layout kosong")
    r.add_argument("--source", default="0")
    r.add_argument("--frames", type=int, default=30)
    r.add_argument("--out", default="reference.png")
    r.add_argument("--resolution", default="1280x720",
        help="resolusi kamera, mis. 1280x720, 1920x1080, atau auto")
    r.set_defaults(fn=cmd_reference)

    u = sub.add_parser("run", help="pantau dan kirim pesan")
    u.add_argument("--source", default="0")
    u.add_argument("--slots", default="slots.json")
    u.add_argument("--reference", default="reference.png")
    u.add_argument("--name", default="Parkir Prototipe", help="nama lokasi pada pesan")
    u.add_argument("--webhook", help="URL aplikasi: menerima POST JSON tiap perubahan")
    u.add_argument("--status-url", help="URL yang menerima PUT status lengkap (mis. Firebase)")
    u.add_argument("--telegram-token")
    u.add_argument("--telegram-chat")
    u.add_argument("--on", type=float, default=0.15, help="ambang terisi (0..1)")
    u.add_argument("--off", type=float, default=0.07, help="ambang kosong lagi (0..1)")
    u.add_argument("--pix", type=int, default=25, help="selisih warna per piksel (0..255)")
    u.add_argument("--confirm", type=int, default=5, help="frame berturut-turut sebelum berubah")
    u.add_argument("--hold-on", type=float, default=2.0,
                   help="jeda (detik) sebelum slot dianggap TERISI")
    u.add_argument("--hold-off", type=float, default=4.0,
                   help="jeda (detik) sebelum slot dianggap KOSONG lagi")
    u.add_argument("--dashboard-port", type=int, default=0,
                   help="buka dasbor web di port ini, mis. 8000 (http://localhost:8000)")
    u.add_argument("--dashboard-host", default="127.0.0.1",
                   help="0.0.0.0 agar bisa dibuka dari HP/laptop lain di jaringan yang sama")
    u.add_argument("--status-file", help="tulis status terbaru ke file JSON ini (untuk aplikasi)")
    u.add_argument("--interval", type=float, default=0.1, help="jeda antarframe (detik)")
    u.add_argument("--max-frames", type=int, default=0)
    u.add_argument("--show", action="store_true", help="tampilkan jendela (tekan q keluar)")
    u.add_argument("--debug-dir", help="simpan gambar bertanda saat ada perubahan")
    u.add_argument("--log", default="events.jsonl")
    u.add_argument("--resolution", default="1280x720",
        help="resolusi kamera, mis. 1280x720, 1920x1080, atau auto")
    u.set_defaults(fn=cmd_run)

    args = ap.parse_args()
    set_resolution(args.resolution)
    args.fn(args)


if __name__ == "__main__":
    main()
