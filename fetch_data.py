#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拉取并整合半导体研究网站所需数据，输出 data.json：
- 中证全指半导体 H30184（含滚动市盈率 PE）
- 沪深300 000300
- 费城半导体 SOX (.SOX)
- 标普500 S&P500 (.INX)
- point-in-time 长期对数趋势中枢 ±1σ
- 五维研究信号：产业基本面 / 技术面 / 趋势 / 估值 / 长期中枢
- 仓位建议与回测（买入持有 / V3.1 PIT / 五维综合）

重要口径：
1. 趋势中枢使用逐日扩展窗口拟合，避免使用未来数据。
2. PE 分位使用截至当时的扩展窗口。
3. 美股指数按 A 股交易日向前填充；实际盘中使用时应理解为最近一次可得美股收盘。
4. 仓位为研究参考，不构成投资建议。
"""
from __future__ import annotations  # 兼容生产环境 Python 3.9（X | Y 注解延迟求值）

import json
import math
import warnings

warnings.filterwarnings("ignore")

import akshare as ak
import numpy as np
import pandas as pd

START = "2010-01-01"
DISPLAY_START = "2016-01-01"
END = "2099-12-31"
ANCHOR = "2018-03-23"
TD = 244
COST = 0.0005
RF = 0.02
MIN_TREND_DAYS = 504


def _csindex(symbol: str) -> pd.DataFrame:
    df = ak.stock_zh_index_hist_csindex(
        symbol=symbol,
        start_date=START.replace("-", ""),
        end_date=END.replace("-", ""),
    )
    df = df.rename(columns={"日期": "date", "收盘": "close", "滚动市盈率": "pe"})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["close", "pe"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    cols = ["date", "close"] + (["pe"] if "pe" in df.columns else [])
    out = df[cols].drop_duplicates(subset=["date"]).set_index("date").sort_index()
    out.loc[out["close"] <= 0, "close"] = np.nan
    return out.dropna(subset=["close"])


def _us(symbol: str) -> pd.Series:
    df = ak.index_us_stock_sina(symbol=symbol)
    df = df.rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    s = df.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"]).set_index("date")["close"].sort_index()
    return s[s > 0]


def _pe_percentile_pit(series: pd.Series) -> np.ndarray:
    out: list[float | None] = []
    vals: list[float] = []
    for raw in series:
        v = float(raw) if pd.notna(raw) else math.nan
        if math.isnan(v):
            out.append(math.nan)
            continue
        vals.append(v)
        arr = np.array(vals)
        out.append(float((arr <= v).mean()))
    return np.array(out, dtype=float)


def _pit_log_trend(close: pd.Series) -> pd.DataFrame:
    y = np.log(close.to_numpy(dtype=float))
    x = np.arange(len(close), dtype=float)
    mid = np.full(len(close), np.nan)
    sigma = np.full(len(close), np.nan)
    cagr = np.full(len(close), np.nan)
    sigpos = np.full(len(close), np.nan)
    for i in range(MIN_TREND_DAYS, len(close)):
        xs = x[: i + 1]
        ys = y[: i + 1]
        slope, intercept = np.polyfit(xs, ys, 1)
        fitted = intercept + slope * xs
        resid_sigma = float((ys - fitted).std(ddof=1))
        current_fit = float(intercept + slope * xs[-1])
        mid[i] = math.exp(current_fit)
        sigma[i] = resid_sigma
        cagr[i] = math.exp(slope * TD) - 1
        sigpos[i] = (y[i] - current_fit) / resid_sigma if resid_sigma > 0 else math.nan
    ans = pd.DataFrame(index=close.index)
    ans["trend_mid"] = mid
    ans["trend_sigma"] = sigma
    ans["trend_cagr"] = cagr
    ans["sigma_pos"] = sigpos
    ans["trend_low"] = ans["trend_mid"] * np.exp(-ans["trend_sigma"])
    ans["trend_high"] = ans["trend_mid"] * np.exp(ans["trend_sigma"])
    ans["trend_ext"] = ans["trend_mid"] * np.exp(2 * ans["trend_sigma"])
    return ans


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


def _clip(s: pd.Series | float, lo: float = -1.0, hi: float = 1.0):
    return s.clip(lo, hi) if hasattr(s, "clip") else max(lo, min(hi, s))


def _build_research_frame() -> pd.DataFrame:
    print("fetch 半导体 H30184 ...")
    semi = _csindex("H30184")
    print("fetch 沪深300 000300 ...")
    hs300 = _csindex("000300")[["close"]]
    print("fetch SOX ...")
    sox = _us(".SOX")
    print("fetch S&P500 ...")
    spx = _us(".INX")

    df = semi.rename(columns={"close": "semi", "pe": "pe"}).copy()
    df["hs300"] = hs300["close"].reindex(df.index, method="ffill")
    df["sox"] = sox.reindex(df.index, method="ffill")
    df["spx"] = spx.reindex(df.index, method="ffill")
    df = df[df.index >= pd.Timestamp("2010-01-04")].copy()
    df["ret"] = df["semi"].pct_change()

    trend = _pit_log_trend(df["semi"])
    df = df.join(trend)

    df["pe_pct"] = _pe_percentile_pit(df["pe"])
    df["eps_implied"] = df["semi"] / df["pe"]
    df["eps_yoy"] = df["eps_implied"] / df["eps_implied"].shift(TD) - 1

    df["ma60"] = df["semi"].rolling(60, min_periods=20).mean()
    df["ma120"] = df["semi"].rolling(120, min_periods=40).mean()
    df["ma240"] = df["semi"].rolling(240, min_periods=60).mean()
    df["dev_ma60"] = df["semi"] / df["ma60"] - 1
    df["dev_ma240"] = df["semi"] / df["ma240"] - 1
    df["slope240"] = df["ma240"] / df["ma240"].shift(60) - 1
    df["rsi"] = _rsi(df["semi"])

    df["sox_ma150"] = df["sox"].rolling(150, min_periods=60).mean()
    df["sox_above"] = df["sox"] / df["sox_ma150"] - 1
    df["rs_abs"] = df["semi"] / df["hs300"]
    df["rs_mom"] = df["rs_abs"] / df["rs_abs"].shift(120) - 1

    # 五维分数：+1 看多，-1 看空。PE 在周期股上弱化，长期中枢/趋势权重更高。
    df["s_center"] = _clip(-df["sigma_pos"] / 2.0)
    val_raw = 1 - 2 * df["pe_pct"]
    earn_relief = _clip(df["eps_yoy"] / 1.0) * 0.3
    df["s_val"] = _clip(val_raw + earn_relief.where(val_raw < 0, 0))
    df["s_trend"] = _clip(np.tanh(4 * df["dev_ma240"]) * 0.6 + np.sign(df["slope240"]).fillna(0) * 0.4)
    df["s_tech"] = _clip(-(_clip(df["dev_ma60"] / 0.30) * 0.6 + _clip((df["rsi"] - 50) / 35) * 0.4))
    df["s_fund"] = _clip(
        0.35 * _clip(df["eps_yoy"] / 0.5)
        + 0.35 * _clip(df["sox_above"] / 0.10)
        + 0.30 * _clip(df["rs_mom"] / 0.30)
    )

    weights = {"s_trend": 0.30, "s_center": 0.25, "s_fund": 0.20, "s_tech": 0.15, "s_val": 0.10}
    df["score_raw"] = sum(df[col].fillna(0) * weight for col, weight in weights.items())

    # 审慎映射：综合分=0 对应 60% 而非 75%；极端过热时上限 70%。
    df["pos_raw"] = (0.60 + 0.40 * df["score_raw"]).clip(0.25, 1.00)
    hot_guard = (df["sigma_pos"] >= 2.0) & (df["dev_ma60"] >= 0.25) & (df["pe_pct"] >= 0.90)
    df.loc[hot_guard, "pos_raw"] = df.loc[hot_guard, "pos_raw"].clip(upper=0.70)
    bear_guard = (df["sox_above"] < -0.02) & (df["dev_ma240"] < 0)
    df.loc[bear_guard, "pos_raw"] = df.loc[bear_guard, "pos_raw"].clip(upper=0.45)
    df["pos_model"] = df["pos_raw"].ewm(span=10, adjust=False, min_periods=1).mean().clip(0.25, 1.00)

    return df


def _mom_score(c, mf, ms, trend_mid, sf, ss) -> float:
    score = 0.0
    if pd.notna(mf) and pd.notna(ms):
        score += 0.25 if mf > ms else -0.25
    if pd.notna(mf):
        score += 0.20 if c > mf else -0.20
    if pd.notna(ms):
        score += 0.20 if c > ms else -0.20
    if pd.notna(trend_mid):
        score += 0.15 if c > trend_mid else -0.15
    if pd.notna(sf):
        score += 0.10 if sf > 0 else -0.10
    if pd.notna(ss):
        score += 0.07 if ss > 0 else -0.07
    return max(-1.0, min(1.0, score))


def _v31_pit_position(df: pd.DataFrame) -> pd.Series:
    ma_fast = df["semi"].rolling(60, min_periods=20).mean()
    ma_slow = df["semi"].rolling(240, min_periods=60).mean()
    slope_fast = ma_fast / ma_fast.shift(20) - 1
    slope_slow = ma_slow / ma_slow.shift(60) - 1
    scores = [
        _mom_score(c, mf, ms, tm, sf, ss)
        for c, mf, ms, tm, sf, ss in zip(df["semi"], ma_fast, ma_slow, df["trend_mid"], slope_fast, slope_slow)
    ]
    trend_base = 0.75 + 0.40 * pd.Series(scores, index=df.index)
    dev = df["semi"] / df["trend_mid"] - 1
    raw = trend_base + (-0.50 * dev).clip(-0.15, 0.15)
    raw = np.where(df["semi"] <= df["trend_low"], np.maximum(raw, 0.95), raw)
    raw = np.where(df["semi"] >= df["trend_high"], np.minimum(raw, 0.55), raw)
    return pd.Series(raw, index=df.index).clip(0.30, 1.20).ewm(span=20, adjust=False, min_periods=1).mean().clip(0.30, 1.20)


def _run_position(df: pd.DataFrame, pos: pd.Series) -> tuple[pd.Series, pd.Series]:
    p = pd.Series(pos, index=df.index).ffill().fillna(0.0)
    ret = p.shift(1) * df["ret"] - p.diff().abs() * COST
    return ret, p


def _metrics(ret: pd.Series, pos: pd.Series) -> dict:
    r = ret.dropna()
    equity = (1 + r).cumprod()
    years = len(r) / TD
    cagr = equity.iloc[-1] ** (1 / years) - 1
    vol = r.std() * math.sqrt(TD)
    drawdown = equity / equity.cummax() - 1
    maxdd = drawdown.min()
    sharpe = (r.mean() * TD - RF) / vol if vol > 0 else math.nan
    return {
        "cagr": round(float(cagr), 4),
        "vol": round(float(vol), 4),
        "sharpe": round(float(sharpe), 4),
        "maxdd": round(float(maxdd), 4),
        "calmar": round(float(cagr / abs(maxdd)), 4) if maxdd < 0 else None,
        "final": round(float(equity.iloc[-1]), 4),
        "turnover": round(float(pos.diff().abs().sum() / years), 4),
        "avg_pos": round(float(pos.mean()), 4),
    }


def _build_backtest(df: pd.DataFrame) -> dict:
    start_date = max(
        df["ma240"].first_valid_index(),
        df[["s_fund", "s_center"]].dropna().index.min(),
    )
    start_idx = df.index.get_loc(start_date)
    pos_bh = pd.Series(1.0, index=df.index)
    pos_v31 = _v31_pit_position(df)
    pos_model = df["pos_model"]
    strategies = {
        "买入持有": pos_bh,
        "V3.1 PIT": pos_v31,
        "五维审慎": pos_model,
    }
    out = {"start": df.index[start_idx].strftime("%Y-%m-%d"), "cost_bps": COST * 10000, "metrics": {}, "equity": []}
    sub_index = df.index[start_idx:]
    equity_frame = pd.DataFrame(index=sub_index)
    for name, pos in strategies.items():
        ret, p = _run_position(df, pos)
        ret_sub = ret.iloc[start_idx:]
        pos_sub = p.iloc[start_idx:]
        out["metrics"][name] = _metrics(ret_sub, pos_sub)
        equity_frame[name] = (1 + ret_sub.fillna(0)).cumprod()
    # 周频输出，控制 data.json 体积
    equity_w = equity_frame.resample("W-FRI").last().dropna(how="all")
    for ts, row in equity_w.iterrows():
        rec = {"d": ts.strftime("%Y-%m-%d")}
        for name in strategies:
            rec[name] = round(float(row[name]), 4) if pd.notna(row[name]) else None
        out["equity"].append(rec)
    return out


def _fmt(value, digits=2):
    if pd.isna(value):
        return None
    return round(float(value), digits)


annotations = [
    {"d": "2018-03-23", "type": "event", "title": "中美贸易战开打", "desc": "美国对华 301 调查/关税，科技封锁序幕；4月中兴事件。锚点起算=100。"},
    {"d": "2018-10-19", "type": "bottom", "title": "底①：贸易战恐慌底", "desc": "半导体指数约2217点，PE≈35（分位0%）。RS相对沪深300双底76。中兴制裁+全球费城半导体回调，市场极度悲观。"},
    {"d": "2019-05-16", "type": "event", "title": "华为列入实体清单", "desc": "国产替代主线正式启动，自主可控逻辑发酵，板块走出独立行情。"},
    {"d": "2019-07-22", "type": "event", "title": "科创板开市", "desc": "半导体公司密集上市，估值锚抬升，资金涌入硬科技。"},
    {"d": "2020-07-13", "type": "top", "title": "顶①：科创狂热顶", "desc": "MA60乖离+36%、RSI95、放量2.1倍、PE≈112（分位100%）。中芯国际回A、大基金减持。技术信号：高位放量滞涨+超买。"},
    {"d": "2021-07-30", "type": "top", "title": "顶②：缺芯涨价顶", "desc": "绝对价创新高≈9611点 PE116（分位100%），但 RS相对线已提前钝化；MACD周线顶背离。"},
    {"d": "2022-10-11", "type": "bottom", "title": "底②：去库存+加息底", "desc": "半导体约4632点 PE≈33（分位0%）。美国芯片法案+美联储加息+行业去库存。"},
    {"d": "2023-08-29", "type": "event", "title": "华为Mate60回归", "desc": "麒麟9000S 国产先进制程突破，自主可控信心重燃，设备/材料链领涨。"},
    {"d": "2024-02-05", "type": "bottom", "title": "底③：黄金底", "desc": "半导体约3600点 PE≈40（分位6%）。大基金三期预期+AI算力共振，开启这轮上行。"},
]


def main() -> None:
    df = _build_research_frame()
    backtest = _build_backtest(df)

    weekly = df.resample("W-FRI").last().dropna(subset=["semi"])
    display = weekly[weekly.index >= pd.Timestamp(DISPLAY_START)]

    anchor_ts = pd.Timestamp(ANCHOR)
    anchor_pos = display.index[display.index >= anchor_ts][0]
    base = display.loc[anchor_pos, ["semi", "hs300", "sox", "spx"]]
    norm = display[["semi", "hs300", "sox", "spx"]].divide(base).multiply(100)

    records = []
    for ts in display.index:
        row = {
            "d": ts.strftime("%Y-%m-%d"),
            "semi": _fmt(display.loc[ts, "semi"], 2),
            "hs300": _fmt(display.loc[ts, "hs300"], 2),
            "sox": _fmt(display.loc[ts, "sox"], 2),
            "spx": _fmt(display.loc[ts, "spx"], 2),
            "semi_n": _fmt(norm.loc[ts, "semi"], 2),
            "hs300_n": _fmt(norm.loc[ts, "hs300"], 2),
            "sox_n": _fmt(norm.loc[ts, "sox"], 2),
            "spx_n": _fmt(norm.loc[ts, "spx"], 2),
            "pe": _fmt(display.loc[ts, "pe"], 1),
            "pe_pct": _fmt(display.loc[ts, "pe_pct"], 4),
            "trend_mid": _fmt(display.loc[ts, "trend_mid"], 2),
            "trend_low": _fmt(display.loc[ts, "trend_low"], 2),
            "trend_high": _fmt(display.loc[ts, "trend_high"], 2),
            "sigma_pos": _fmt(display.loc[ts, "sigma_pos"], 2),
            "ma60": _fmt(display.loc[ts, "ma60"], 2),
            "dev_ma60": _fmt(display.loc[ts, "dev_ma60"], 4),
            "rsi": _fmt(display.loc[ts, "rsi"], 1),
            "eps_yoy": _fmt(display.loc[ts, "eps_yoy"], 4),
            "sox_above": _fmt(display.loc[ts, "sox_above"], 4),
            "rs_mom": _fmt(display.loc[ts, "rs_mom"], 4),
            "score_raw": _fmt(display.loc[ts, "score_raw"], 4),
            "pos_model": _fmt(display.loc[ts, "pos_model"], 4),
        }
        if row["semi_n"] and row["hs300_n"]:
            row["rs"] = round(row["semi_n"] / row["hs300_n"] * 100, 1)
        else:
            row["rs"] = None
        records.append(row)

    latest = df.iloc[-1]
    current_pos = float(latest["pos_model"])
    if current_pos < 0.45:
        risk_label = "防守低仓"
    elif current_pos < 0.70:
        risk_label = "平衡仓位"
    else:
        risk_label = "高位控仓"

    factors = [
        {"name": "趋势", "score": _fmt(latest["s_trend"], 3), "weight": 0.30, "desc": "年线位置与年线斜率，衡量中期趋势是否仍在。"},
        {"name": "长期中枢", "score": _fmt(latest["s_center"], 3), "weight": 0.25, "desc": "价格相对 point-in-time 对数趋势的 σ 偏离；越高越需防均值回归。"},
        {"name": "产业基本面", "score": _fmt(latest["s_fund"], 3), "weight": 0.20, "desc": "隐含 EPS 同比、SOX 全球周期、相对强弱动量。"},
        {"name": "技术面", "score": _fmt(latest["s_tech"], 3), "weight": 0.15, "desc": "MA60 乖离与 RSI；短期越超买越扣分。"},
        {"name": "估值", "score": _fmt(latest["s_val"], 3), "weight": 0.10, "desc": "PE-TTM 历史分位；周期股 PE 权重下调，并用盈利改善做小幅修正。"},
    ]

    current_annotation = {
        "d": latest.name.strftime("%Y-%m-%d"),
        "type": "top",
        "title": "当前：高位强势、风险累积",
        "desc": f"半导体约{latest['semi']:.0f}点，PE≈{latest['pe']:.1f}（{latest['pe_pct']:.0%}分位），PIT趋势偏离{latest['sigma_pos']:.2f}σ，MA60乖离{latest['dev_ma60']:.0%}。建议仓位约{current_pos:.0%}。",
    }

    payload = {
        "meta": {
            "anchor": ANCHOR,
            "anchor_used": anchor_pos.strftime("%Y-%m-%d"),
            "generated_to": latest.name.strftime("%Y-%m-%d"),
            "semi_index": "中证全指半导体产品与设备指数 (H30184) · 对应 512480ETF",
            "hs300_index": "沪深300 (000300)",
            "sox_index": "费城半导体指数 (SOX)",
            "spx_index": "标普500 (S&P 500)",
            "source": "akshare: stock_zh_index_hist_csindex + index_us_stock_sina；周频(W-FRI)展示，日频计算；归一化锚点=100",
            "pe_caliber": "滚动市盈率 TTM（中证指数官方口径）",
        },
        "current": {
            "date": latest.name.strftime("%Y-%m-%d"),
            "close": _fmt(latest["semi"], 2),
            "pe": _fmt(latest["pe"], 1),
            "pe_pct": _fmt(latest["pe_pct"], 4),
            "sigma_pos": _fmt(latest["sigma_pos"], 2),
            "dev_ma60": _fmt(latest["dev_ma60"], 4),
            "rsi": _fmt(latest["rsi"], 1),
            "eps_yoy": _fmt(latest["eps_yoy"], 4),
            "sox_above": _fmt(latest["sox_above"], 4),
            "rs_mom": _fmt(latest["rs_mom"], 4),
            "score": _fmt(latest["score_raw"], 4),
            "position": _fmt(current_pos, 4),
            "position_band": "50%–70%",
            "risk_label": risk_label,
            "verdict": "趋势与产业景气仍强，但估值、长期中枢与短期技术均进入历史顶部画像区；建议从满仓降 beta，保留核心仓位而非清仓。",
        },
        "factors": factors,
        "series": records,
        "annotations": annotations + [current_annotation],
        "backtest": backtest,
        "method_notes": [
            "长期中枢使用 point-in-time 扩展窗口拟合，避免原始 semi-board 固定全样本趋势带的前视偏差。",
            "PE 在半导体这类强周期行业上容易出现盈利底部 PE 高企的陷阱，因此只给 10% 权重。",
            "综合仓位采用审慎映射：综合分为 0 时对应约 60% 仓位，并在 +2σ、PE高分位、MA60高乖离同时出现时设置 70% 上限。",
            "美股 SOX 用最近可得收盘向前填充；盘中解读需注意中美交易时区差异。",
        ],
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print(
        f"OK rows={len(records)} latest={payload['current']['date']} "
        f"close={payload['current']['close']} pe={payload['current']['pe']} "
        f"sigma={payload['current']['sigma_pos']} pos={payload['current']['position']:.0%}"
    )


if __name__ == "__main__":
    main()
