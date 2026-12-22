"""Server web parkir (dapat dibuka dari HP/laptop lain di WiFi yang sama) + file status.

Dipakai otomatis oleh parking_monitor.py (run) dan yolo_monitor.py bila diberi
--dashboard-port dan/atau --status-file.

  --dashboard-port 8000   -> buka http://localhost:8000 di browser (tampilan slot langsung)
  --status-file status.json -> file JSON yang selalu berisi status terbaru (untuk dibaca aplikasi)

Status yang ditampilkan adalah status SETELAH diredam (hold/jeda), jadi tidak berkedip.

Dengan --dashboard-port, alamat utama (/) menampilkan aplikasi Parkir_Kampus.html (harus ada di folder
yang sama). Bawaan: terbuka tanpa login (halaman awal dengan tombol Mulai). Dengan
--login di yolo_monitor.py, API memerlukan login. Akun dibuat di laptop server dengan: py admin_token.py buat NAMA
Tampilan lama tetap ada di http://localhost:PORT/monitor (hanya dari laptop server).
"""
import base64
import hashlib
import hmac
import http.server
import json
import os
import secrets
import socket
import threading
import time

HTML = """<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Status Parkir</title>
<style>
:root{--bg:#f4f6f8;--card:#fff;--tx:#14202b;--mut:#5b6b7a;--ok:#1f9d55;--okbg:#e3f6ea;--no:#d64545;--nobg:#fde8e8}
@media(prefers-color-scheme:dark){:root{--bg:#10171e;--card:#18222c;--tx:#e8eef4;--mut:#8fa1b2;--ok:#4ad07f;--okbg:#14301f;--no:#ff7b7b;--nobg:#3a1c1c}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--tx)}
.wrap{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:1.1rem;margin:0 0 2px}.sub{color:var(--mut);font-size:.85rem}
.sum{display:flex;gap:12px;margin:14px 0}
.box{flex:1;background:var(--card);border-radius:12px;padding:12px 14px}
.box b{display:block;font-size:1.9rem;line-height:1.1}.box span{color:var(--mut);font-size:.8rem}
.free b{color:var(--ok)}.occ b{color:var(--no)}
.cols{display:flex;gap:16px}.col{flex:1;background:var(--card);border-radius:12px;padding:10px}
.col h2{font-size:.8rem;color:var(--mut);margin:2px 4px 8px;font-weight:600}
.slot{display:flex;justify-content:space-between;align-items:center;margin:6px 0;padding:12px;border-radius:10px;font-weight:600;transition:background .3s}
.slot small{font-weight:500;opacity:.85}
.slot.f{background:var(--okbg);color:var(--ok)}.slot.o{background:var(--nobg);color:var(--no)}
.banner{margin:12px 0;padding:10px 14px;border-radius:10px;background:var(--nobg);color:var(--no);font-weight:700;display:none}
.log{margin-top:14px;background:var(--card);border-radius:12px;padding:10px 14px;font-size:.85rem;color:var(--mut)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--no);margin-right:6px}
.dot.on{background:var(--ok)}
</style></head><body><div class="wrap">
<h1 id="nm">Status Parkir</h1>
<div class="sub"><span class="dot" id="dot"></span><span id="upd">menunggu data…</span></div>
<div class="banner" id="full">PARKIR PENUH</div>
<div class="sum"><div class="box free"><b id="free">-</b><span>slot kosong</span></div>
<div class="box occ"><b id="occ">-</b><span>slot terisi</span></div></div>
<div class="cols" id="cols"></div>
<div class="log" id="log">Belum ada kejadian.</div>
</div>
<script>
const $=id=>document.getElementById(id);
function num(s){return parseInt(s.replace(/\\D+/g,''))||0}
async function tick(){
  try{
    const r=await fetch('status.json?'+Date.now(),{cache:'no-store'});
    const d=await r.json();
    $('nm').textContent=d.name||'Status Parkir';
    $('free').textContent=d.free;$('occ').textContent=d.occupied;
    $('full').style.display=d.free===0?'block':'none';
    const g={};
    Object.keys(d.slots).forEach(k=>{const p=k.replace(/\\d+$/,'')||'-';(g[p]=g[p]||[]).push(k)});
    $('cols').innerHTML=Object.keys(g).sort().map(p=>'<div class="col"><h2>Zona '+p+'</h2>'+
      g[p].sort((a,b)=>num(a)-num(b)).map(k=>{const o=d.slots[k];
      return '<div class="slot '+(o?'o':'f')+'"><span>'+k+'</span><small>'+(o?'Terisi':'Kosong')+'</small></div>'}).join('')+'</div>').join('');
    if(d.last_event)$('log').textContent=d.last_event;
    const age=(Date.now()/1000)-d.updated;
    $('dot').className='dot'+(age<5?' on':'');
    $('upd').textContent=age<5?'langsung · diperbarui '+new Date(d.updated*1000).toLocaleTimeString():'tidak ada data baru ('+Math.round(age)+' dtk) - program berhenti?';
  }catch(e){$('dot').className='dot';$('upd').textContent='tidak terhubung ke program'}
}
tick();setInterval(tick,1000);
</script></body></html>"""


HERE = os.path.dirname(os.path.abspath(__file__))
APP_FILE = os.path.join(HERE, "Parkir_Kampus.html")
AKUN_FILE = os.path.join(HERE, "akun.json")
STALE_AFTER = 10.0  # detik tanpa pembaruan kamera -> dianggap usang
PBKDF2_ITER = 120000


# ----------------------------------------------------------------------------
# Akun (dibuat/dihapus lewat admin_token.py di laptop server)
# ----------------------------------------------------------------------------
class AkunStore:
    """akun.json: {"rahasia": "...", "akun": {id: {salt, hash, dibuat, kedaluwarsa|null}}}.
    Password disimpan sebagai hash (PBKDF2), bukan teks biasa. File dibaca ulang otomatis bila
    berubah, jadi akun yang dibuat/dihapus langsung berlaku tanpa menghidupkan ulang server."""

    def __init__(self, path=AKUN_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._mtime, self._data = None, None

    @staticmethod
    def kunci(ident):
        return str(ident).strip().lower()

    @staticmethod
    def _hash(password, salt_hex):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex),
                                   PBKDF2_ITER).hex()

    def _baca(self):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            m = None
        if self._data is not None and m == self._mtime:
            return self._data
        data = None
        if m is not None:
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = None
        if not isinstance(data, dict) or "rahasia" not in data:
            data = {"rahasia": secrets.token_hex(32), "akun": data.get("akun", {}) if isinstance(
                data, dict) else {}}
            self._simpan(data)
            try:
                m = os.path.getmtime(self.path)
            except OSError:
                m = None
        self._data, self._mtime = data, m
        return data

    def _simpan(self, data):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def _ubah(self, fn):
        with self._lock:
            self._data = None  # paksa baca ulang agar tidak menimpa perubahan lain
            data = self._baca()
            hasil = fn(data)
            self._simpan(data)
            self._data = None
            return hasil

    # --- dipakai admin_token.py ---
    def buat(self, ident, password, hari=None):
        k = self.kunci(ident)
        if not k:
            raise ValueError("Nama/NIM tidak boleh kosong.")

        def fn(data):
            salt = secrets.token_hex(16)
            data["akun"][k] = {"salt": salt, "hash": self._hash(password, salt),
                               "dibuat": int(time.time()),
                               "kedaluwarsa": int(time.time() + hari * 86400) if hari else None}
        self._ubah(fn)

    def hapus(self, ident):
        k = self.kunci(ident)
        return self._ubah(lambda data: data["akun"].pop(k, None) is not None)

    def daftar(self):
        with self._lock:
            return dict(self._baca()["akun"])

    # --- dipakai server ---
    def cek(self, ident, password):
        with self._lock:
            data = self._baca()
            acc = data["akun"].get(self.kunci(ident))
        salt = acc["salt"] if acc else "00" * 16
        h = self._hash(password, salt)  # tetap dihitung agar waktu respons tidak membocorkan akun
        if not acc or not hmac.compare_digest(h, acc["hash"]):
            return False
        return not self._kedaluwarsa(acc)

    @staticmethod
    def _kedaluwarsa(acc):
        return bool(acc.get("kedaluwarsa")) and time.time() > acc["kedaluwarsa"]

    def _tanda(self, data, k, acc):
        return hmac.new(data["rahasia"].encode(), ("%s:%s" % (k, acc["hash"])).encode(),
                        hashlib.sha256).hexdigest()[:48]

    def buat_token(self, ident):
        with self._lock:
            data = self._baca()
            k = self.kunci(ident)
            acc = data["akun"][k]
            return base64.urlsafe_b64encode(k.encode()).decode().rstrip("=") + "." + \
                self._tanda(data, k, acc)

    def verifikasi(self, token):
        """Token sesi tetap sah sampai akun dihapus/kedaluwarsa atau password diganti."""
        try:
            b, tanda = token.split(".", 1)
            k = base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).decode()
        except Exception:
            return None
        with self._lock:
            data = self._baca()
            acc = data["akun"].get(k)
            if not acc or self._kedaluwarsa(acc):
                return None
            return k if hmac.compare_digest(tanda, self._tanda(data, k, acc)) else None


def alamat_lan():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


class Dashboard:
    def __init__(self, port=0, status_file=None, host="127.0.0.1", name="Parkir", wajib_login=False):
        self.name, self.status_file = name, status_file
        self.wajib_login = wajib_login  # False (bawaan): terbuka tanpa login
        self._lock = threading.Lock()
        self._data = {"name": name, "slots": {}, "outside": {}, "occupied": 0, "free": 0,
                      "total": 0, "last_event": "", "updated": time.time(), "timestamp": ""}
        self._ready = False
        self._last_write = 0.0
        self.akun = AkunStore()
        self._gagal = {}  # ip -> (jumlah gagal, terkunci sampai)
        self.server = None
        if port:
            outer = self

            class H(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a):  # diamkan log akses
                    pass

                # ---- util ----
                def _kirim(self, kode, body, ctype="application/json; charset=utf-8"):
                    if not isinstance(body, bytes):
                        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    self.send_response(kode)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(body)

                def _lokal(self):
                    return self.client_address[0] in ("127.0.0.1", "::1")

                def _pengguna(self):
                    a = self.headers.get("Authorization", "")
                    return outer.akun.verifikasi(a[7:].strip()) if a.startswith("Bearer ") else None

                # ---- GET ----
                def do_GET(self):
                    path = self.path.split("?")[0]
                    if path in ("/", "/index.html"):
                        if os.path.isfile(APP_FILE):
                            with open(APP_FILE, "rb") as f:
                                self._kirim(200, f.read(), "text/html; charset=utf-8")
                        else:  # aplikasi tidak ada -> tampilan lama (hanya dari laptop server)
                            if self._lokal():
                                self._kirim(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
                            else:
                                self._kirim(503, {"pesan": "Parkir_Kampus.html tidak ada di server."})
                    elif path == "/monitor" and self._lokal():
                        self._kirim(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
                    elif path == "/status.json" and self._lokal():
                        with outer._lock:
                            self._kirim(200, outer._data)
                    elif path == "/api/parkir":
                        if outer.wajib_login and not self._pengguna():
                            self._kirim(401, {"pesan": "Belum masuk."})
                            return
                        self._kirim(200, outer.snapshot())
                    elif path == "/favicon.ico":
                        self._kirim(204, b"", "image/x-icon")
                    else:
                        self._kirim(404, {"pesan": "Tidak ditemukan."})

                # ---- POST ----
                def do_POST(self):
                    if self.path.split("?")[0] != "/api/login":
                        self._kirim(404, {"pesan": "Tidak ditemukan."})
                        return
                    ip = self.client_address[0]
                    n, sampai = outer._gagal.get(ip, (0, 0))
                    if sampai > time.time():
                        self._kirim(429, {"pesan": "Terlalu banyak percobaan. Coba lagi %d detik "
                                                   "lagi." % int(sampai - time.time() + 1)})
                        return
                    try:
                        ln = int(self.headers.get("Content-Length", "0"))
                        if ln > 4096:
                            raise ValueError
                        body = json.loads(self.rfile.read(ln) or b"{}")
                        ident, pw = str(body.get("id", "")), str(body.get("password", ""))
                    except (ValueError, AttributeError):
                        self._kirim(400, {"pesan": "Permintaan tidak valid."})
                        return
                    if ident.strip() and pw and outer.akun.cek(ident, pw):
                        outer._gagal.pop(ip, None)
                        self._kirim(200, {"token": outer.akun.buat_token(ident)})
                        return
                    n += 1
                    outer._gagal[ip] = (n, time.time() + 60 if n >= 8 else 0)
                    if n >= 8:
                        outer._gagal[ip] = (0, time.time() + 60)
                    time.sleep(0.6)
                    self._kirim(401, {"pesan": "Token/NIM atau password salah, atau akun sudah "
                                               "kedaluwarsa."})

            try:
                self.server = http.server.ThreadingHTTPServer((host, port), H)
            except OSError as e:
                raise SystemExit("Dasbor tidak bisa dibuka di port %d (%s). Coba --dashboard-port "
                                 "lain." % (port, e))
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            if not os.path.isfile(APP_FILE):
                print("PERINGATAN: Parkir_Kampus.html tidak ditemukan di %s (aplikasi web tidak "
                      "tampil)." % HERE)
            if host in ("0.0.0.0", "::"):
                for ip in alamat_lan():
                    print("Alamat untuk HP/laptop lain (WiFi yang sama): http://%s:%d" % (ip, port))
            if self.wajib_login and not self.akun.daftar():
                print("Belum ada akun login. Buat dengan: py admin_token.py buat NAMA")

    def snapshot(self):
        """Data untuk aplikasi web (hanya setelah login)."""
        now = time.time()
        with self._lock:
            d = self._data
            slots = {k: (0 if not occ else (2 if d["outside"].get(k) else 1))
                     for k, occ in d["slots"].items()}
            return {"now": now, "updated": d["updated"], "age": now - d["updated"],
                    "stale_after": STALE_AFTER, "ready": self._ready, "slots": slots,
                    "free": d["free"], "occupied": d["occupied"], "total": d["total"]}

    def update(self, status, last_event=None, force=False):
        """status: dict dari monitor.status() (slots, occupied, free, total, [outside])."""
        now = time.time()
        with self._lock:
            self._data.update({k: status[k] for k in ("slots", "occupied", "free", "total")})
            self._data["outside"] = dict(status.get("outside", {}))
            self._ready = True
            self._data["updated"] = now
            self._data["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            if last_event:
                self._data["last_event"] = last_event
            data = dict(self._data)
        if self.status_file and (force or now - self._last_write >= 1.0):
            self._last_write = now
            tmp = self.status_file + ".tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                os.replace(tmp, self.status_file)
            except OSError:
                pass  # file sedang dibaca aplikasi lain; coba lagi pada pembaruan berikutnya

    def close(self):
        if self.server:
            self.server.shutdown()
