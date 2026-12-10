"""
ตรวจ oi_daily.py — OI + volume ปลายวันของทุก expiry ข้างหน้า · ไม่แตะเน็ต

  · เก็บหลาย expiry (ไม่ใช่แค่ 0DTE) · ตัด expiry ที่หมดแล้ว และเกิน max_dte
  · ตัด strike ไกลเกิน band · ตัดสัญญาที่ไม่มีทั้ง OI และ volume
  · ไฟล์อยู่ใต้ zero_dte/<SYM>/oi/ (ไม่ใช่ตรง zero_dte/<SYM>/ ที่ตัวอ่าน chain หยิบทุก .csv)
  · gzip ไบต์เดิมเมื่อเนื้อเดิม (ไม่ commit ซ้ำ)
  · merge_data รวมสองไฟล์ที่ ts เดียวกันแต่ expiry ต่างกันได้โดยไม่ลบแถวกัน
  · fetch พัง = คืน ok False ไม่โยน
"""
import warnings; warnings.filterwarnings("ignore")
import os, sys, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import date, datetime, timezone

import pandas as pd

import merge_data as md
import oi_daily as oi
import zero_dte as z

FAIL = []
def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail and not cond else ""))
    if not cond: FAIL.append(name)

TODAY = date(2026, 12, 10)
TS = datetime(2026, 12, 10, 21, 12, tzinfo=timezone.utc)

def chain():
    rows = []
    for exp in ("261209", "261210", "261211", "261218", "270319"):
        for k in (500, 640, 650, 660, 800):
            for cp in "CP":
                rows.append({"option": f"QQQ{exp}{cp}{k*1000:08d}", "bid": 1.0, "ask": 1.2,
                             "iv": 0.25, "open_interest": 0 if k == 660 and cp == "P" else 100,
                             "volume": 0 if k == 660 and cp == "P" else 5,
                             "delta": 0.5, "gamma": 0.01, "last_trade_price": 1.1})
    return pd.DataFrame(rows), 650.0

df = oi.build_rows(*chain(), ts=TS, today=TODAY, max_dte=45, band_pct=0.12)
check("expiry ที่เก็บ = วันนี้..+45 วัน (ไม่เอา 12-09 ที่หมดแล้ว, ไม่เอา 2027-03)",
      sorted(df.expiry.unique()) == ["2026-12-10", "2026-12-11", "2026-12-18"], sorted(df.expiry.unique()))
check("ตัด strike นอก ±12%", set(df.strike) == {640.0, 650.0, 660.0}, set(df.strike))
check("ตัดสัญญาไม่มี OI และไม่มี volume", not ((df.strike == 660) & (df.cp == "P")).any())
check("dte ถูก", dict(zip(df.expiry, df.dte))["2026-12-18"] == 8)
check("คอลัมน์ตาม COLUMNS", list(df.columns) == oi.COLUMNS)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = z.ZDTE_DIR
tmp = tempfile.mkdtemp()
try:
    z.ZDTE_DIR = os.path.join(tmp, "zero_dte")
    r = oi.record("QQQ", fetch=lambda s: chain(), ts=TS, today=TODAY)
    p = oi.path_for("QQQ", TODAY)
    check("record ok + path ใต้ zero_dte/QQQ/oi/", r["ok"] and p.endswith(os.path.join("QQQ", "oi", "2026-12-10.csv.gz")), r)
    b1 = open(p, "rb").read()
    oi.record("QQQ", fetch=lambda s: chain(), ts=TS, today=TODAY)
    check("เขียนซ้ำเนื้อเดิม = ไบต์เดิม", open(p, "rb").read() == b1)
    check("ไฟล์ oi ไม่อยู่ใน available_days ของ chain", "2026-12-10" not in z.available_days("QQQ"))
    r2 = oi.record("QQQ", fetch=lambda s: (_ for _ in ()).throw(RuntimeError("down")), today=TODAY)
    check("fetch พัง = ok False ไม่โยน", r2["ok"] is False)

    # merge: ฝั่ง remote มีแค่ expiry 12-10 · ของเรามีครบ → ต้องได้ครบไม่ลบกัน
    full = pd.read_csv(p)
    mine = os.path.join(tmp, "mine.csv"); repo = os.path.join(tmp, "repo.csv")
    full.to_csv(mine, index=False); full[full.expiry == "2026-12-10"].to_csv(repo, index=False)
    md._merge_csv(mine, repo)
    check("merge เก็บทุก expiry ที่ ts เดียวกัน", len(pd.read_csv(repo)) == len(full),
          f"{len(pd.read_csv(repo))} vs {len(full)}")
finally:
    z.ZDTE_DIR = REAL
    shutil.rmtree(tmp, ignore_errors=True)
check("คืน ZDTE_DIR ของจริง", z.ZDTE_DIR == REAL)

print("=" * 60)
print(f"ไม่ผ่าน {len(FAIL)} เคส" if FAIL else "ผ่านทั้งหมด")
sys.exit(1 if FAIL else 0)
