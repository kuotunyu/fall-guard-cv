"""Discord webhook 跌倒通報。

LOCAL_ONLY 或停用附圖時只送文字。每則通報至多重送一次。
只記錄錯誤類型或 HTTP 狀態碼，避免網址、憑證與回應內容進入日誌。
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import settings

EMBED_COLOR_ALERT = 0xE74C3C  # 紅
TIMEOUT_S = 10
MAX_RETRY_DELAY_S = 10


def _build_payload(description: str, escalation: bool, attach_image: bool) -> dict:
    embed = {
        "title": "偵測到跌倒(升級再告警)" if escalation else "偵測到跌倒",
        "description": description,
        "color": EMBED_COLOR_ALERT,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if attach_image:
        embed["image"] = {"url": "attachment://snapshot.jpg"}
    return {"embeds": [embed]}


def send_fall_alert(
    description: str,
    image_path: Path | None = None,
    escalation: bool = False,
    webhook_url: str | None = None,
) -> bool:
    """送出跌倒通報。本機模式、關閉附圖或沒有影像時只送文字。"""
    url = settings.discord_webhook_url if webhook_url is None else webhook_url
    url = (url or "").strip()
    if not url:
        print("[notify] DISCORD_WEBHOOK_URL 未設定,略過送出(請至 .env 補上)")
        return False

    image = None
    if not settings.local_only and settings.send_image and image_path is not None:
        try:
            path = Path(image_path)
            if path.is_file():
                image = path.read_bytes() or None
        except (OSError, ValueError) as exc:
            print(f"[notify] 附圖無法讀取，改送文字 ({type(exc).__name__})")
    return _post_with_retry(url, description, escalation, image)


def _retry_delay(response: requests.Response) -> float:
    try:
        delay = float(response.json().get("retry_after", 1.0))
    except (AttributeError, ValueError, TypeError, OverflowError):
        return 1.0
    return delay if math.isfinite(delay) and delay >= 0 else 1.0


def _post_with_retry(url: str, description: str, escalation: bool, image: bytes | None) -> bool:
    for attempt in range(2):
        payload = _build_payload(description, escalation, image is not None)
        data = {"payload_json": json.dumps(payload)}
        try:
            if image is not None:
                files = {"files[0]": ("snapshot.jpg", image, "image/jpeg")}
                resp = requests.post(url, data=data, files=files, timeout=TIMEOUT_S)
            else:
                resp = requests.post(url, data=data, timeout=TIMEOUT_S)
        except requests.exceptions.RequestException as exc:
            # 無法判斷是否已送達，避免重複通報。
            print(f"[notify] Discord 送出失敗:{type(exc).__name__}")
            return False

        if resp.status_code in (200, 204):
            return True

        if attempt == 0 and image is not None and resp.status_code in (400, 413):
            print(f"[notify] 附圖通報遭拒 (HTTP {resp.status_code})，改送文字")
            image = None
            continue

        if attempt == 0 and resp.status_code == 429:
            retry_after = _retry_delay(resp)
            if retry_after > MAX_RETRY_DELAY_S:
                # 不提早重送，也不讓單一 worker 長時間擋住後續告警。
                print("[notify] HTTP 429 等待時間過長，未重送")
                return False
            print(f"[notify] 429 rate limited,{retry_after:.1f}s 後重送")
            time.sleep(retry_after)
            continue

        print(f"[notify] Discord 送出失敗:HTTP {resp.status_code}")
        return False

    return False
