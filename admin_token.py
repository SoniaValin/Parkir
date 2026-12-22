#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""admin_token.py - kelola akun login web parkir (dijalankan di LAPTOP SERVER).

  py admin_token.py buat NAMA                    buat akun, password acak ditampilkan SEKALI
  py admin_token.py buat NAMA --hari 30          akun kedaluwarsa 30 hari lagi
  py admin_token.py buat 2111521001 --password RAHASIA   (mis. NIM, dengan password pilihan sendiri)
  py admin_token.py daftar                       lihat semua akun
  py admin_token.py reset NAMA                   password baru (sesi lama otomatis keluar)
  py admin_token.py hapus NAMA                   cabut akses (langsung berlaku)

NAMA = "token" di komputer/landscape, atau NIM di HP (tampilan potret). Berlaku langsung tanpa
menghidupkan ulang server. Password disimpan sebagai hash di akun.json.
"""
import argparse
import os
import secrets
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dashboard import AkunStore, AKUN_FILE  # noqa: E402

ALFABET = "abcdefghjkmnpqrstuvwxyz23456789"  # tanpa huruf yang mirip (l, i, o, 0, 1)


def sandi_acak():
    p = "".join(secrets.choice(ALFABET) for _ in range(10))
    return p[:5] + "-" + p[5:]


def tgl(t):
    return time.strftime("%d-%m-%Y %H:%M", time.localtime(t))


def main():
    if len(sys.argv) == 1:
        print(__doc__)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("buat")
    b.add_argument("nama")
    b.add_argument("--password")
    b.add_argument("--hari", type=float, help="kedaluwarsa setelah sekian hari (bawaan: tidak)")
    sub.add_parser("daftar")
    r = sub.add_parser("reset")
    r.add_argument("nama")
    r.add_argument("--password")
    h = sub.add_parser("hapus")
    h.add_argument("nama")
    a = ap.parse_args()
    st = AkunStore()

    if a.cmd == "buat":
        if st.kunci(a.nama) in st.daftar():
            sys.exit("Akun '%s' sudah ada. Pakai 'reset' untuk password baru atau 'hapus' dulu." % a.nama)
        pw = a.password or sandi_acak()
        st.buat(a.nama, pw, a.hari)
        print("Akun dibuat.\n  Token/NIM : %s\n  Password  : %s\n  Berlaku   : %s" % (
            st.kunci(a.nama), pw, "%g hari" % a.hari if a.hari else "sampai dihapus"))
        print("Catat password sekarang; tidak bisa dilihat lagi (hanya bisa 'reset').")
    elif a.cmd == "reset":
        k = st.kunci(a.nama)
        acc = st.daftar().get(k)
        if not acc:
            sys.exit("Akun '%s' tidak ada." % a.nama)
        pw = a.password or sandi_acak()
        sisa = (acc["kedaluwarsa"] - time.time()) / 86400 if acc.get("kedaluwarsa") else None
        st.buat(k, pw, sisa if sisa and sisa > 0 else None)
        print("Password baru untuk %s: %s" % (k, pw))
    elif a.cmd == "hapus":
        print("Akun dihapus; akses langsung dicabut." if st.hapus(a.nama)
              else "Akun '%s' tidak ada." % a.nama)
    else:
        akun = st.daftar()
        if not akun:
            print("Belum ada akun. Buat dengan: py admin_token.py buat NAMA")
        for k, v in sorted(akun.items()):
            exp = v.get("kedaluwarsa")
            status = "tanpa kedaluwarsa" if not exp else (
                "kedaluwarsa " + tgl(exp) + (" (SUDAH LEWAT)" if exp < time.time() else ""))
            print("%-20s dibuat %s, %s" % (k, tgl(v["dibuat"]), status))
        print("(file: %s)" % AKUN_FILE)


if __name__ == "__main__":
    main()
