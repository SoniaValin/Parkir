#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_simulasi.py - Uji alur lengkap TANPA mobil asli.

Menempelkan "mobil" buatan (kotak berwarna) pada foto layout kosong, lalu menjalankan
parking_monitor.py terhadap rangkaian frame itu dan memeriksa pesan yang diterima server uji.
Ini menguji logika (perbandingan, hysteresis, anti-gangguan, pengiriman), BUKAN pengganti uji
dengan mobil mainan asli di bawah pencahayaan kamu.

Pakai:
  python test_simulasi.py foto_layout_kosong.jpg slots.json
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 3:
    sys.exit("Cara pakai (jalankan dari terminal):\n"
             "  python test_simulasi.py FOTO_LAYOUT_KOSONG.jpg slots.json\n"
             "FOTO = layout kosong dari kamera Anda; slots.json = hasil perintah 'calibrate'.")
photo, slots_path = sys.argv[1], sys.argv[2]
base = cv2.imread(photo)
if base is None:
    sys.exit("Foto tidak ditemukan / tidak bisa dibaca: %s" % photo)
if not os.path.isfile(slots_path):
    sys.exit("File slots.json tidak ditemukan: %s (buat dengan perintah 'calibrate')" % slots_path)
H, W = base.shape[:2]
slots = {s["id"]: s for s in json.load(open(slots_path))["slots"]}
missing = [x for x in ("A2", "B4", "B1") if x not in slots]
if missing:
    sys.exit("Skrip uji ini memakai slot A2, B4, B1, tetapi tidak ada: %s.\n"
             "Kalibrasi dengan 2 kolom (A dan B) minimal 4 slot per kolom, atau ubah nama slot di "
             "bagian 'seq' dan 'expected' pada file ini." % ", ".join(missing))
rng = np.random.default_rng(1)

RECEIVED = []


class Handler(BaseHTTPRequestHandler):
    def _take(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        RECEIVED.append((self.command, body))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    do_POST = _take
    do_PUT = _take

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()


def car(img, sid, color, scale=0.55):
    p = np.array(slots[sid]["poly"]) * [W, H]
    c = p.mean(axis=0)
    body = np.round(c + (p - c) * scale).astype(np.int32)
    shadow = body + np.array([6, 8])
    sh = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(sh, [shadow.astype(np.int32)], 255)
    sh = cv2.GaussianBlur(sh, (0, 0), 5) / 255.0
    img[:] = (img * (1 - 0.35 * sh[..., None])).astype(np.uint8)
    cv2.fillPoly(img, [body], color)
    win = np.round(c + (p - c) * scale * 0.5).astype(np.int32)
    cv2.fillPoly(img, [win], (60, 60, 60))


def frame(cars=(), gain=1.0):
    f = base.copy()
    for sid, col in cars:
        car(f, sid, col)
    f = np.clip(f.astype(np.float32) * gain + rng.normal(0, 3, f.shape), 0, 255)
    return f.astype(np.uint8)


RED, BLUE, GREEN = (40, 40, 210), (200, 90, 30), (60, 170, 60)
seq = []
seq += [frame(gain=0.92)] * 8                                   # kosong, agak lebih gelap
seq += [frame([("A2", RED)], gain=0.95)] * 8                    # mobil masuk A2
seq += [frame([("A2", RED), ("B4", BLUE)], gain=1.0)] * 8       # + mobil di B4
seq += [frame([("A2", RED), ("B4", BLUE), ("B1", GREEN)])] * 2  # B1 hanya 2 frame (tangan lewat)
seq += [frame([("A2", RED), ("B4", BLUE)])] * 6
seq += [frame([("B4", BLUE)], gain=1.05)] * 8                   # A2 keluar

tmp = tempfile.mkdtemp()
for i, f in enumerate(seq):
    cv2.imwrite(os.path.join(tmp, "f%03d.png" % i), f)

ref = os.path.join(tmp, "ref.png")
cv2.imwrite(ref, base)
dbg = os.path.join(HERE, "hasil_uji")
subprocess.run([sys.executable, os.path.join(HERE, "parking_monitor.py"), "run",
                "--source", tmp, "--slots", slots_path, "--reference", ref,
                "--webhook", "http://127.0.0.1:8765/parkir",
                "--status-url", "http://127.0.0.1:8765/status",
                "--interval", "0", "--hold-on", "0", "--hold-off", "0", "--debug-dir", dbg, "--log", os.path.join(tmp, "ev.jsonl")],
               check=True)
srv.shutdown()

print("\n--- Pesan yang diterima server uji ---")
posts = [b for m, b in RECEIVED if m == "POST"]
for b in posts:
    print("%-17s slot=%-3s kosong=%s/%s | %s" % (b["event"], b.get("slot", "-"), b["free"],
                                                b["total"], b["message"]))
print("PUT status terakhir:", [b for m, b in RECEIVED if m == "PUT"][-1])

expected = [("monitor_started", None), ("slot_occupied", "A2"), ("slot_occupied", "B4"),
            ("slot_vacated", "A2")]
got = [(b["event"], b.get("slot")) for b in posts]
print("\nHASIL UJI:", "LULUS" if got == expected else "GAGAL, diharapkan %s" % expected)
sys.exit(0 if got == expected else 1)
