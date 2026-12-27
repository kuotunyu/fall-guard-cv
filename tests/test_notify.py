"""Mock Discord webhook，涵蓋成功送出、附圖、429 重送與未設定 webhook。"""

from __future__ import annotations

import json
import types

import pytest
import requests

import fallguard.notify as notify


class _FakeResponse:
    def __init__(self, status_code, json_body=None, text=""):
        self.status_code = status_code
        self._json_body = json_body or {}
        self.text = text

    def json(self):
        return self._json_body


def _fake_settings(discord_webhook_url=None, send_image=True, local_only=False):
    return types.SimpleNamespace(
        discord_webhook_url=discord_webhook_url, send_image=send_image, local_only=local_only
    )


def test_send_fall_alert_no_webhook_url_returns_false(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings())
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="")
    assert ok is False


def test_send_fall_alert_success_text_only(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings())
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        return _FakeResponse(204)

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="https://example.invalid/webhook")
    assert ok is True
    assert len(calls) == 1
    assert "files" not in calls[0]


def test_send_fall_alert_with_image_attaches_file(tmp_path, monkeypatch):
    img = tmp_path / "snap.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes")

    monkeypatch.setattr(notify, "settings", _fake_settings(send_image=True))
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        return _FakeResponse(200)

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=img, webhook_url="https://example.invalid/webhook")
    assert ok is True
    assert "files" in calls[0]


def test_send_fall_alert_send_image_false_sends_text_only(tmp_path, monkeypatch):
    img = tmp_path / "snap.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes")

    monkeypatch.setattr(notify, "settings", _fake_settings(send_image=False))
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        return _FakeResponse(200)

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=img, webhook_url="https://example.invalid/webhook")
    assert ok is True
    assert "files" not in calls[0]


def test_send_fall_alert_429_then_success_retries_once(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings())
    responses = [
        _FakeResponse(429, json_body={"retry_after": 0.01}),
        _FakeResponse(204),
    ]
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="https://example.invalid/webhook")
    assert ok is True
    assert len(calls) == 2


def test_send_fall_alert_429_exhausts_retry_returns_false(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings())

    def fake_post(url, **kwargs):
        return _FakeResponse(429, json_body={"retry_after": 0.01})

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="https://example.invalid/webhook")
    assert ok is False


def test_send_fall_alert_network_timeout_returns_false(monkeypatch):
    """_post_with_retry() 對 requests.post 本身拋出的傳輸層例外(連線逾時/DNS 失敗等)
    要印出原因、回傳 False,不能讓例外往外冒(檔頭 docstring 的承諾),也不該重試。"""
    monkeypatch.setattr(notify, "settings", _fake_settings())
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        raise requests.exceptions.Timeout("simulated network timeout")

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="https://example.invalid/webhook")
    assert ok is False
    assert len(calls) == 1  # 傳輸層錯誤不重試,只呼叫一次


def test_send_fall_alert_connection_error_returns_false(monkeypatch, capsys):
    monkeypatch.setattr(notify, "settings", _fake_settings())

    def fake_post(url, **kwargs):
        raise requests.exceptions.ConnectionError("simulated DNS failure /api/webhooks/1/PRIVATE_TOKEN")

    monkeypatch.setattr(notify.requests, "post", fake_post)
    ok = notify.send_fall_alert("測試描述", image_path=None, webhook_url="https://example.invalid/webhook")
    assert ok is False
    out = capsys.readouterr().out
    assert "ConnectionError" in out
    assert "PRIVATE_TOKEN" not in out


@pytest.mark.parametrize("local_only", [True, False])
@pytest.mark.parametrize("send_image", [True, False])
@pytest.mark.parametrize("webhook", [None, "https://example.invalid/hook"])
@pytest.mark.parametrize("escalation", [False, True])
def test_alert_image_policy(tmp_path, monkeypatch, local_only, send_image, webhook, escalation):
    from fallguard import detect, vlm

    image = tmp_path / "fixture.jpg"
    image.write_bytes(b"synthetic")
    settings = _fake_settings(webhook, send_image, local_only)
    monkeypatch.setattr(detect, "settings", settings)
    monkeypatch.setattr(notify, "settings", settings)
    described, sent = [], []

    def describe(path):
        described.append(path)
        return "mock"

    def post(url, **kwargs):
        assert url == webhook
        sent.append(kwargs)
        return _FakeResponse(204)

    monkeypatch.setattr(vlm, "describe_scene", describe)
    monkeypatch.setattr(notify.requests, "post", post)
    detect.run_alert(image, escalation)
    assert described == ([] if local_only else [image])
    assert len(sent) == int(bool(webhook))
    for kwargs in sent:
        embed = json.loads(kwargs["data"]["payload_json"])["embeds"][0]
        assert ("升級" in embed["title"]) is escalation
        assert ("image" in embed) is (send_image and not local_only)
        assert ("files" in kwargs) is (send_image and not local_only)


@pytest.mark.parametrize("second", [204, 429])
def test_local_only_direct_call_and_retry_never_open_image(tmp_path, monkeypatch, second):
    image = tmp_path / "fixture.jpg"
    image.write_bytes(b"synthetic")
    monkeypatch.setattr(notify, "settings", _fake_settings(local_only=True))
    monkeypatch.setattr(notify.time, "sleep", lambda _: None)
    monkeypatch.setattr(type(image), "open", lambda *_: pytest.fail("opened image in LOCAL_ONLY"))
    responses = [_FakeResponse(429), _FakeResponse(second)]

    def post(url, **kwargs):
        assert "files" not in kwargs
        assert "attachment://" not in kwargs["data"]["payload_json"]
        return responses.pop(0)

    monkeypatch.setattr(notify.requests, "post", post)
    assert notify.send_fall_alert("mock", image, webhook_url="https://example.invalid/hook") is (second == 204)
    assert not responses


def test_local_only_blocks_direct_vlm_and_comparison(tmp_path, monkeypatch):
    import compare_vlm

    from fallguard import config, vlm

    settings = _fake_settings(local_only=True)
    monkeypatch.setattr(config, "settings", settings)
    monkeypatch.setattr(compare_vlm, "settings", settings)
    monkeypatch.setattr(vlm, "_build_model", lambda *_: pytest.fail("built VLM in LOCAL_ONLY"))
    monkeypatch.setattr(type(tmp_path), "read_bytes", lambda *_: pytest.fail("read image in LOCAL_ONLY"))
    with pytest.raises(RuntimeError, match="LOCAL_ONLY"):
        vlm._describe_scene_raw(tmp_path / "unused.jpg")
    assert vlm.describe_scene(tmp_path / "unused.jpg", "fixture", "mock") == vlm.FALLBACK_TEXT
    monkeypatch.setattr("sys.argv", ["compare_vlm.py", "--yes"])
    with pytest.raises(SystemExit, match="LOCAL_ONLY"):
        compare_vlm.main()


def test_empty_webhook_override_never_uses_config(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings("https://example.invalid/hook"))
    monkeypatch.setattr(notify.requests, "post", lambda *a, **kw: pytest.fail("sent to configured URL"))
    for value in ("", "  "):
        assert not notify.send_fall_alert("mock", webhook_url=value)


def test_privacy_flags_reject_typos(monkeypatch):
    from fallguard.config import _bool

    for name in ("LOCAL_ONLY", "SEND_IMAGE"):
        for value in (" TRUE ", "1", "yes", "on"):
            monkeypatch.setenv(name, value)
            assert _bool(name, False)
        for value in (" false ", "0", "no", "off"):
            monkeypatch.setenv(name, value)
            assert not _bool(name, True)
        for value in ("", "ture"):
            monkeypatch.setenv(name, value)
            with pytest.raises(ValueError, match=name):
                _bool(name, False)


@pytest.fixture
def webhook(monkeypatch):
    monkeypatch.setattr(notify, "settings", _fake_settings("https://example.invalid/hook"))
    calls, waits = [], []
    monkeypatch.setattr(notify.time, "sleep", waits.append)

    def setup(*responses):
        replies = iter(responses)

        def post(url, **kwargs):
            calls.append(kwargs)
            return next(replies)

        monkeypatch.setattr(notify.requests, "post", post)
        return calls, waits

    return setup


def _assert_text_only(call):
    assert "files" not in call
    assert "image" not in json.loads(call["data"]["payload_json"])["embeds"][0]


@pytest.mark.parametrize("cause", ["missing", "empty", "denied"])
def test_unreadable_image_sends_text_only(tmp_path, monkeypatch, webhook, cause):
    img = tmp_path / "synthetic.jpg"
    if cause != "missing":
        img.write_bytes(b"")
    if cause == "denied":
        def deny(_):
            raise PermissionError

        monkeypatch.setattr(type(img), "read_bytes", deny)
    calls, _ = webhook(_FakeResponse(204))
    assert notify.send_fall_alert("mock", img)
    assert len(calls) == 1
    _assert_text_only(calls[0])


@pytest.mark.parametrize("status", [400, 413, 401, 404, 500])
def test_attachment_fallback_only_on_rejection(tmp_path, webhook, status, capsys):
    img = tmp_path / "synthetic.jpg"
    img.write_bytes(b"fixture")
    calls, _ = webhook(_FakeResponse(status, text="PRIVATE_TOKEN"), _FakeResponse(204))
    retry = status in {400, 413}
    assert notify.send_fall_alert("mock", img, escalation=True) is retry
    assert len(calls) == (2 if retry else 1)
    assert "files" in calls[0]
    if retry:
        _assert_text_only(calls[1])
        assert "升級" in json.loads(calls[1]["data"]["payload_json"])["embeds"][0]["title"]
    assert "PRIVATE_TOKEN" not in capsys.readouterr().out


@pytest.mark.parametrize("delay", [-1, float("nan"), float("inf"), None, "bad", 0, 10, 10**8])
def test_retry_after_is_bounded_and_reuses_image(tmp_path, webhook, delay):
    img = tmp_path / "synthetic.jpg"
    img.write_bytes(b"fixture")
    calls, waits = webhook(_FakeResponse(429, {"retry_after": delay}), _FakeResponse(204))
    if delay == 10**8:
        assert not notify.send_fall_alert("mock", img)
        assert len(calls) == 1
        assert not waits
    else:
        assert notify.send_fall_alert("mock", img)
        assert waits == [delay if delay in (0, 10) else 1]
        assert [call["files"]["files[0]"][1] for call in calls] == [b"fixture", b"fixture"]


@pytest.mark.parametrize("cause", ["false", "permission"])
def test_failed_snapshot_still_notifies(tmp_path, monkeypatch, webhook, cause):
    from fallguard import detect, vlm

    def fail_write(*_):
        if cause == "permission":
            raise PermissionError
        return False

    calls, _ = webhook(_FakeResponse(204))
    monkeypatch.setattr(detect, "settings", notify.settings)
    monkeypatch.setattr(detect, "EVENTS_DIR", tmp_path)
    monkeypatch.setattr(detect.cv2, "imwrite", fail_write)
    monkeypatch.setattr(vlm, "describe_scene", lambda _: pytest.fail("VLM called without a snapshot"))
    path = detect.save_snapshot(object(), "confirm")
    assert path is None
    detect.run_alert(path, escalation=False)
    assert len(calls) == 1
    _assert_text_only(calls[0])


def test_alert_worker_reports_unexpected_failure_without_secrets(monkeypatch, capsys):
    from fallguard import detect

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_TOKEN")

    monkeypatch.setattr(notify, "send_fall_alert", fail)
    detect.run_alert(None, False)
    out = capsys.readouterr().out
    assert "RuntimeError" in out
    assert "PRIVATE_TOKEN" not in out
