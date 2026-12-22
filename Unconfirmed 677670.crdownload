"""Menjalankan cloudflared, lalu otomatis mengirim alamat barunya ke GitHub Pages.
Letakkan file ini di folder repo (bersama index.html dan url.json)."""
import http.client
import json
import re
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
PORT = 8000         # port dashboard (yolo_monitor.py)
PORT_PERANTARA = 8001
POLA = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


class Perantara(BaseHTTPRequestHandler):
    """Meneruskan semua permintaan ke dashboard, ditambah /ping untuk halaman QR."""

    def log_message(self, *args):
        pass

    def ping(self):
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=2).close()
            kode = 200
        except OSError:
            kode = 503
        self.send_response(kode)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def teruskan(self):
        if self.path.split("?")[0] == "/ping":
            return self.ping()
        panjang = int(self.headers.get("Content-Length") or 0)
        isi = self.rfile.read(panjang) if panjang else None
        sambungan = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
        try:
            sambungan.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for nama, nilai in self.headers.items():
                if nama.lower() != "connection":
                    sambungan.putheader(nama, nilai)
            sambungan.endheaders(isi)
            jawaban = sambungan.getresponse()
            self.send_response_only(jawaban.status)
            for nama, nilai in jawaban.getheaders():
                if nama.lower() not in ("connection", "transfer-encoding"):
                    self.send_header(nama, nilai)
            self.end_headers()
            while potongan := jawaban.read1(65536):
                self.wfile.write(potongan)
        except (OSError, http.client.HTTPException):
            try:
                self.send_error(502, "Dashboard belum aktif")
            except OSError:
                pass
        finally:
            sambungan.close()

    do_GET = do_POST = do_HEAD = teruskan


def git(*args):
    return subprocess.run(["git", *args], cwd=FOLDER).returncode


def terbitkan(url):
    (FOLDER / "url.json").write_text(json.dumps({"url": url}), encoding="utf-8")
    git("add", "url.json")
    git("commit", "-m", "perbarui alamat")
    if git("push") == 0:
        print("\n>>> Alamat terkirim. QR aktif dalam 1-2 menit:", url or "(dimatikan)", "\n")
    else:
        print("\n>>> GAGAL push ke GitHub. Cek internet atau login git.\n")


def main():
    git("pull", "--ff-only")
    perantara = ThreadingHTTPServer(("127.0.0.1", PORT_PERANTARA), Perantara)
    threading.Thread(target=perantara.serve_forever, daemon=True).start()
    proses = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT_PERANTARA}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    sudah = False
    try:
        for baris in proses.stdout:
            print(baris, end="")
            cocok = POLA.search(baris)
            if cocok and not sudah:
                sudah = True
                terbitkan(cocok.group(0))
    except KeyboardInterrupt:
        pass
    finally:
        proses.terminate()
        if sudah:
            terbitkan("")


if __name__ == "__main__":
    main()
