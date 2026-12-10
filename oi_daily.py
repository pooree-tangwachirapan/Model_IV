"""
oi_daily.py — เก็บ OI + volume ปลายวันของ **ทุก expiry ข้างหน้า** (ไม่ใช่แค่ 0DTE)

ทำไม: zero_dte/ เก็บเฉพาะ expiry วันนี้ ซึ่งหมดอายุก่อน OCC ประกาศ OI รอบถัดไป
จึงเทียบ OI ข้ามวันไม่ได้ ไฟล์นี้เก็บ expiry ถัดไปทั้งหมดภายใน MAX_DTE วัน
เพื่อให้ทำ ΔOI รายวัน (OI_พรุ่งนี้ − OI_วันนี้) เทียบกับ volume วันนี้ / tick ที่มีฝั่ง (MAP GEX แบบมีเครื่องหมาย)

เวลาอ่านตัวเลข: CBOE delayed ให้ open_interest = OI ณ ต้นวัน (OCC ประกาศคืนก่อน)
และ volume = ทั้งวันถึงตอนดึง → บันทึกหลังปิดตลาด (รอบ 16:10+ ET) แถวของวัน D จึงเป็น
(OI ต้นวัน D, volume ทั้งวัน D) · ΔOI ของวัน D = OI ในไฟล์วัน D+1 − OI ในไฟล์วัน D

ที่เก็บ: zero_dte/<SYM>/oi/<วัน ET>.csv.gz (อยู่ใต้ pathspec commit ของ zero-dte-record อยู่แล้ว)
"""
from __future__ import annotations

import os
from datetime import date, datetime, timezone

import pandas as pd

import market_clock as mc
import zero_dte as z

MAX_DTE = int(os.environ.get("OI_MAX_DTE", "45"))
BAND_PCT = float(os.environ.get("OI_BAND_PCT", "12")) / 100

COLUMNS = ["ts_utc", "sym", "expiry", "dte", "spot", "strike", "cp",
           "open_interest", "volume", "iv", "delta", "gamma", "bid", "ask", "last"]


def path_for(sym: str, day: date | str) -> str:
    day = day if isinstance(day, str) else day.isoformat()
    return os.path.join(z.ZDTE_DIR, sym.upper(), "oi", f"{day}.csv.gz")


def build_rows(df_raw: pd.DataFrame, spot: float, *, sym: str = "QQQ",
               ts: datetime | None = None, today: date | None = None,
               max_dte: int | None = None, band_pct: float | None = None) -> pd.DataFrame:
    """raw chain จาก CBOE → ทุก expiry วันนี้..+max_dte · strike ±band หรือมี OI/volume"""
    max_dte = MAX_DTE if max_dte is None else max_dte
    band = BAND_PCT if band_pct is None else band_pct
    ts = ts or datetime.now(timezone.utc)
    today = today or mc.today_et()
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    d = df_raw.copy()
    parsed = [z.parse_occ(o) for o in d.get("option", pd.Series(dtype=str))]
    d["expiry"] = [p[0] for p in parsed]
    d["cp"] = [p[1] for p in parsed]
    d["strike"] = [p[2] for p in parsed]
    d = d[d["expiry"].notna() & d["strike"].notna()].copy()
    if d.empty:
        return pd.DataFrame(columns=COLUMNS)
    d["dte"] = [(date.fromisoformat(e) - today).days for e in d["expiry"]]
    for c in ("bid", "ask", "iv", "open_interest", "volume", "delta", "gamma",
              "last_trade_price"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.NA

    near = (d["strike"] - spot).abs() <= spot * band
    active = (d["open_interest"].fillna(0) > 0) | (d["volume"].fillna(0) > 0)
    d = d[(d["dte"] >= 0) & (d["dte"] <= max_dte) & near & active]
    if d.empty:
        return pd.DataFrame(columns=COLUMNS)

    out = pd.DataFrame({
        "ts_utc": ts.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
        "sym": sym,
        "expiry": d["expiry"],
        "dte": d["dte"].astype("int64"),
        "spot": round(float(spot), 4),
        "strike": d["strike"].astype(float),
        "cp": d["cp"],
        "open_interest": d["open_interest"].fillna(0).astype("int64"),
        "volume": d["volume"].fillna(0).astype("int64"),
        "iv": d["iv"].round(4), "delta": d["delta"].round(4), "gamma": d["gamma"].round(5),
        "bid": d["bid"], "ask": d["ask"], "last": d["last_trade_price"],
    })
    if len(out) != len(d):
        raise AssertionError(f"oi_daily.build_rows: ได้ {len(out)} แถวจาก {len(d)}")
    return out.sort_values(["expiry", "cp", "strike"])[COLUMNS].reset_index(drop=True)


def record(sym: str = "QQQ", *, fetch=None, ts: datetime | None = None,
           today: date | None = None) -> dict:
    """ดึง chain แล้วเขียนทับไฟล์ของวันนี้ (รอบหลังสุดของวันชนะ) · ไม่โยน exception"""
    if fetch is None:
        import snapshot
        fetch = snapshot.fetch_chain
    try:
        df_raw, spot = fetch(sym)
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    today = today or mc.today_et()
    rows = build_rows(df_raw, spot, sym=sym, ts=ts, today=today)
    if rows.empty:
        return {"ok": False, "error": "ไม่มีแถวหลังกรอง"}
    p = path_for(sym, today)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    # mtime=0 ให้ gzip ไบต์เดิมเมื่อเนื้อหาเดิม (ไม่ commit ไฟล์ซ้ำ)
    import gzip
    with gzip.GzipFile(p, "wb", mtime=0) as f:
        f.write(rows.to_csv(index=False, lineterminator="\n").encode())
    return {"ok": True, "path": p, "rows": len(rows),
            "expiries": int(rows["expiry"].nunique()), "spot": spot}
