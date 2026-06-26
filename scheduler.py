#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""semi-site 每日自动更新调度器。

每个自然日在收盘后（默认 16:30）触发一次 fetch_data.py 重算 data.json，
让 https://semi.* 站点自动刷新到最新交易日。

设计要点：
- 用 pm2 长驻，每 60s 检查一次是否到达当日触发时刻；当天只跑一次。
- 周末/节假日也会触发，但 akshare 返回的最新交易日数据不变，重算结果幂等、无害。
- 全程 socket 超时保护，避免数据源无响应时卡死（参考调度器 socket 卡死教训）。
"""
import os
import socket
import subprocess
import sys
import time
from datetime import datetime

socket.setdefaulttimeout(60)  # 防止 akshare/数据源无响应时永久阻塞

HERE = os.path.dirname(os.path.abspath(__file__))
TRIGGER_HHMM = os.environ.get("SEMI_TRIGGER", "16:30")  # 收盘后触发（HH:MM, 本地时区）
CHECK_INTERVAL = 60  # 每分钟检查一次


def _log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _run_fetch() -> bool:
    """运行 fetch_data.py 重算 data.json，返回是否成功。"""
    _log("开始重算 data.json ...")
    try:
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "fetch_data.py")],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=20 * 60,  # 单次最多 20 分钟
        )
        if proc.returncode == 0:
            tail = (proc.stdout or "").strip().splitlines()
            _log(f"重算成功：{tail[-1] if tail else 'OK'}")
            return True
        _log(f"重算失败 rc={proc.returncode}: {(proc.stderr or '')[-400:]}")
        return False
    except subprocess.TimeoutExpired:
        _log("重算超时（>20min），已放弃本次")
        return False
    except Exception as e:  # noqa: BLE001
        _log(f"重算异常：{e!r}")
        return False


def main() -> None:
    trig_h, trig_m = (int(x) for x in TRIGGER_HHMM.split(":"))
    _log(f"semi-site 调度器启动，每日 {TRIGGER_HHMM} 收盘后自动更新 data.json")
    last_run_date = None  # 记录最近一次成功触发的自然日，确保当天只跑一次
    while True:
        now = datetime.now()
        today = now.date()
        due = (now.hour, now.minute) >= (trig_h, trig_m)
        if due and last_run_date != today:
            ok = _run_fetch()
            # 无论成功与否都标记当天已触发，失败等次日；成功才算真正完成
            if ok:
                last_run_date = today
            else:
                # 失败则 10 分钟后重试（不更新 last_run_date）
                _log("将在 10 分钟后重试本次更新")
                time.sleep(10 * 60)
                continue
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
