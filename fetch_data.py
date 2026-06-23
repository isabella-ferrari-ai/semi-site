#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拉取半导体网站所需数据，输出 data.json：
- 中证全指半导体 H30184（含滚动市盈率 PE）
- 沪深300 000300
- 费城半导体 SOX (.SOX)
- 标普500 S&P500 (.INX)
全部对齐到周频（W-FRI 收盘），并各自归一化到锚点日=100。
锚点：2018-03-23（美国对华 301 关税/科技封锁起点附近）。
"""
import json
import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import pandas as pd

START = "2016-01-01"
END = "2026-06-23"
ANCHOR = "2018-03-23"  # 中美贸易战/封锁起点附近


def _csindex(symbol):
    df = ak.stock_zh_index_hist_csindex(
        symbol=symbol, start_date="20160101", end_date="20260623")
    df = df.rename(columns={"日期": "date", "收盘": "close", "滚动市盈率": "pe"})
    df["date"] = pd.to_datetime(df["date"])
    cols = ["date", "close"] + (["pe"] if "pe" in df.columns else [])
    return df[cols].set_index("date").sort_index()


def _us(symbol):
    df = ak.index_us_stock_sina(symbol=symbol)
    df = df.rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "close"]].set_index("date").sort_index()


def weekly(s):
    return s.resample("W-FRI").last().dropna()


print("fetch 半导体 H30184 ...")
semi = _csindex("H30184")
print("fetch 沪深300 000300 ...")
hs300 = _csindex("000300")[["close"]]
print("fetch SOX ...")
sox = _us(".SOX")
print("fetch S&P500 ...")
spx = _us(".INX")

# 周频
semi_w = semi.resample("W-FRI").last().dropna(subset=["close"])
hs300_w = weekly(hs300["close"])
sox_w = weekly(sox["close"])
spx_w = weekly(spx["close"])

# 统一周轴（取并集，再前向填充对齐到各自有效区间）
idx = semi_w.index.union(hs300_w.index).union(sox_w.index).union(spx_w.index)
idx = idx[(idx >= START) & (idx <= END)]


def align(s):
    return s.reindex(idx).ffill()


close = pd.DataFrame({
    "semi": align(semi_w["close"]),
    "hs300": align(hs300_w),
    "sox": align(sox_w),
    "spx": align(spx_w),
})
pe = align(semi_w["pe"]) if "pe" in semi_w.columns else None

# 归一化到锚点=100
anchor_ts = pd.Timestamp(ANCHOR)
# 锚点取 >= ANCHOR 的第一根周线
apos = close.index[close.index >= anchor_ts][0]
base = close.loc[apos]
norm = close.divide(base).multiply(100)

# 只输出锚点及之后（聚焦 2018 封锁至今），但保留 2017 起的原始绝对值供 PE/绝对值视图
out_idx = close.index
records = []
for ts in out_idx:
    row = {
        "d": ts.strftime("%Y-%m-%d"),
        "semi": round(float(close.loc[ts, "semi"]), 2) if pd.notna(close.loc[ts, "semi"]) else None,
        "hs300": round(float(close.loc[ts, "hs300"]), 2) if pd.notna(close.loc[ts, "hs300"]) else None,
        "sox": round(float(close.loc[ts, "sox"]), 2) if pd.notna(close.loc[ts, "sox"]) else None,
        "spx": round(float(close.loc[ts, "spx"]), 2) if pd.notna(close.loc[ts, "spx"]) else None,
        "semi_n": round(float(norm.loc[ts, "semi"]), 2) if pd.notna(norm.loc[ts, "semi"]) else None,
        "hs300_n": round(float(norm.loc[ts, "hs300"]), 2) if pd.notna(norm.loc[ts, "hs300"]) else None,
        "sox_n": round(float(norm.loc[ts, "sox"]), 2) if pd.notna(norm.loc[ts, "sox"]) else None,
        "spx_n": round(float(norm.loc[ts, "spx"]), 2) if pd.notna(norm.loc[ts, "spx"]) else None,
        "pe": round(float(pe.loc[ts]), 1) if pe is not None and pd.notna(pe.loc[ts]) else None,
    }
    # 相对强弱 RS = 半导体/沪深300（归一化后比值×100）
    if row["semi_n"] and row["hs300_n"]:
        row["rs"] = round(row["semi_n"] / row["hs300_n"] * 100, 1)
    else:
        row["rs"] = None
    records.append(row)

# 大级别顶底标注（来自 semi-rs-analysis 已核对的真实点位/事件）
annotations = [
    {"d": "2018-03-23", "type": "event", "title": "中美贸易战开打",
     "desc": "美国对华 301 调查/关税，科技封锁序幕；4月中兴事件。锚点起算=100。"},
    {"d": "2018-10-19", "type": "bottom", "title": "底①：贸易战恐慌底",
     "desc": "半导体指数约2217点，PE≈35（分位0%）。RS相对沪深300双底76。中兴制裁+全球费城半导体回调，市场极度悲观。"},
    {"d": "2019-05-16", "type": "event", "title": "华为列入实体清单",
     "desc": "国产替代主线正式启动，自主可控逻辑发酵，板块走出独立行情。"},
    {"d": "2019-07-22", "type": "event", "title": "科创板开市",
     "desc": "半导体公司密集上市，估值锚抬升，资金涌入硬科技。"},
    {"d": "2020-07-13", "type": "top", "title": "顶①：科创狂热顶",
     "desc": "MA60乖离+36%、RSI95、放量2.1倍、PE≈112（分位100%）。中芯国际回A、大基金减持。技术信号：高位放量滞涨+超买。"},
    {"d": "2021-07-30", "type": "top", "title": "顶②：缺芯涨价顶（最隐蔽）",
     "desc": "绝对价创新高≈9611点 PE116（分位100%），但 RS相对线仅220→相对强弱提前半年钝化（领先警告）；MACD周线顶背离。"},
    {"d": "2022-10-11", "type": "bottom", "title": "底②：去库存+加息底",
     "desc": "半导体约4632点 PE≈33（分位0%）。美国芯片法案(2022/8)+美联储加息+行业去库存。RS137，相对底高于2018（地板抬高）。"},
    {"d": "2023-08-29", "type": "event", "title": "华为Mate60回归",
     "desc": "麒麟9000S 国产先进制程突破，自主可控信心重燃，设备/材料链领涨。"},
    {"d": "2024-02-05", "type": "bottom", "title": "底③：黄金底",
     "desc": "半导体约3600点 PE≈40（分位6%）。大基金三期预期(2024/5成立,3440亿)+AI算力(英伟达)共振，开启这轮上行。"},
    {"d": "2026-06-23", "type": "top", "title": "当前：繁荣顶部画像",
     "desc": "半导体约15859点，PE≈108（TTM，分位100%）；RS355相对历史新高；beta1.57、corr0.73。高位强势但风险积累，未确认见顶。"},
]

payload = {
    "meta": {
        "anchor": ANCHOR,
        "anchor_used": apos.strftime("%Y-%m-%d"),
        "generated_to": END,
        "semi_index": "中证全指半导体产品与设备指数 (H30184) · 对应 512480ETF",
        "hs300_index": "沪深300 (000300)",
        "sox_index": "费城半导体指数 (SOX)",
        "spx_index": "标普500 (S&P 500)",
        "source": "akshare: stock_zh_index_hist_csindex + index_us_stock_sina；周频(W-FRI)收盘；归一化锚点=100",
        "pe_caliber": "滚动市盈率 TTM（中证指数官方口径）",
    },
    "series": records,
    "annotations": annotations,
}

with open("/Users/visionclaw/semi-site/data.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

print(f"OK rows={len(records)} anchor_used={apos.date()} "
      f"last={records[-1]['d']} semi_n={records[-1]['semi_n']} rs={records[-1]['rs']} pe={records[-1]['pe']}")
