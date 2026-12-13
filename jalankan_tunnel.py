"""Menjalankan cloudflared, lalu otomatis mengirim alamat barunya ke GitHub Pages.
Letakkan file ini di folder repo (bersama index.html dan url.json)."""
import json
import re
import subprocess
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
PORT = 8000
POLA = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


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
    proses = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://localhost:{PORT}"],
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
