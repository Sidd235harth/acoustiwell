"""Live ESP32 Wi-Fi Access Point HTTP binary stream client."""
from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

from .live_serial import BasePacketStream, DEFAULT_SKIP_S, PacketParser

DEFAULT_WIFI_SSID = "AcoustiWell-AP"
DEFAULT_WIFI_PASS = "acoustiwell123"
DEFAULT_WIFI_HOST = "192.168.4.1"
DEFAULT_WIFI_PORT = 80
DEFAULT_STREAM_URL = f"http://{DEFAULT_WIFI_HOST}/stream"


def parse_stream_url(url: str) -> tuple[str, int, str]:
    """Parse an ESP32 stream URL or host[:port] into (host, port, path)."""
    text = url.strip()
    if not text:
        raise ValueError("ESP32 Wi-Fi stream URL cannot be empty.")
    if "://" not in text:
        text = f"http://{text}"
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "tcp"}:
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'; expected http://")
    host = parsed.hostname
    if not host:
        raise ValueError(f"Invalid ESP32 stream URL: {url}")
    port = parsed.port or DEFAULT_WIFI_PORT
    path = parsed.path or "/stream"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return host, int(port), path


def _read_http_response(
    sock: Any,
    host: str,
    path: str,
    max_header_bytes: int = 8192,
) -> bytes:
    """Send an HTTP/1.1 GET request, verify a 200 status line, and return trailing body bytes."""
    request = f"GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode("ascii")
    sock.sendall(request)

    header_buf = bytearray()
    while b"\r\n\r\n" not in header_buf:
        if len(header_buf) >= max_header_bytes:
            raise ConnectionError("ESP32 HTTP response headers exceeded limit.")
        chunk = sock.recv(1024)
        if not chunk:
            raise ConnectionError("ESP32 closed connection before sending HTTP headers.")
        header_buf.extend(chunk)

    sep = header_buf.find(b"\r\n\r\n")
    head = bytes(header_buf[:sep]).decode("latin-1", errors="replace")
    status_line = head.splitlines()[0] if head else ""
    parts = status_line.split(" ", 2)
    if len(parts) < 2 or parts[1] != "200":
        raise ConnectionError(f"Unexpected ESP32 HTTP response: {status_line or 'empty'}")
    return bytes(header_buf[sep + 4 :])


def probe_wifi_status(
    stream_url: str = DEFAULT_STREAM_URL,
    timeout_s: float = 2.0,
    socket_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Query GET /status on the ESP32 AP and return its parsed JSON payload."""
    host, port, _ = parse_stream_url(stream_url)
    factory = socket_factory or socket.create_connection
    sock = factory((host, port), timeout=timeout_s)
    try:
        if hasattr(sock, "settimeout"):
            sock.settimeout(timeout_s)
        body_chunks = [_read_http_response(sock, host, "/status")]
        while True:
            chunk = sock.recv(1024)
            if not chunk:
                break
            body_chunks.append(chunk)
        return json.loads(b"".join(body_chunks).decode("utf-8"))
    finally:
        try:
            sock.close()
        except Exception:
            pass


class LiveWiFiStream(BasePacketStream):
    """Background HTTP/TCP binary packet client for wireless ESP32 audio & temperature."""

    def __init__(
        self,
        stream_url: str = DEFAULT_STREAM_URL,
        buffer_s: float = 15.0,
        skip_s: float = DEFAULT_SKIP_S,
        connect_timeout_s: float = 4.0,
        read_timeout_s: float = 0.5,
        stall_timeout_s: float = 4.0,
        auto_reconnect: bool = True,
        max_reconnect_attempts: int = 20,
        reconnect_delay_s: float = 0.5,
        socket_factory: Callable[..., Any] | None = None,
    ) -> None:
        host, port, path = parse_stream_url(stream_url)
        super().__init__(endpoint=f"{host}:{port}{path}", transport="wifi", buffer_s=buffer_s, skip_s=skip_s)
        self.stream_url = stream_url
        self.host = host
        self.port_num = port
        self.path = path
        self.auto_reconnect = auto_reconnect
        self._connect_timeout_s = connect_timeout_s
        self._read_timeout_s = read_timeout_s
        self._stall_timeout_s = stall_timeout_s
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_delay_s = reconnect_delay_s
        self._socket_factory = socket_factory or socket.create_connection
        self._sock: Any | None = None

    def _open_stream_socket(self) -> tuple[Any, bytes]:
        sock = self._socket_factory((self.host, self.port_num), timeout=self._connect_timeout_s)
        try:
            if hasattr(sock, "setsockopt"):
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            if hasattr(sock, "settimeout"):
                sock.settimeout(self._connect_timeout_s)
            leftover = _read_http_response(sock, self.host, self.path)
            if hasattr(sock, "settimeout"):
                sock.settimeout(self._read_timeout_s)
            return sock, leftover
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise

    def start(self) -> None:
        """Connect to the ESP32 Wi-Fi HTTP stream and start the background reader."""
        with self._lock:
            if self._running:
                return
            self._error = None
            self._reconnecting = False
        sock, leftover = self._open_stream_socket()
        with self._lock:
            self._sock = sock
            self._running = True
        self._thread = threading.Thread(
            target=self._read_loop,
            args=(leftover,),
            name=f"esp32-wifi-{self.host}",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Stop the reader thread and close the Wi-Fi socket."""
        with self._lock:
            self._running = False
            self._reconnecting = False
            sock = self._sock
            self._sock = None
            thread = self._thread
            self._thread = None
        if sock is not None:
            try:
                if hasattr(sock, "shutdown"):
                    sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def _try_reconnect(self) -> tuple[Any, bytes] | None:
        with self._lock:
            if not self._running:
                return None
            self._reconnecting = True
            old_sock = self._sock
            self._sock = None
            self._parser = PacketParser()
        if old_sock is not None:
            try:
                old_sock.close()
            except Exception:
                pass

        for _ in range(max(1, self._max_reconnect_attempts)):
            if not self.is_running:
                return None
            try:
                sock, leftover = self._open_stream_socket()
                with self._lock:
                    if not self._running:
                        sock.close()
                        return None
                    self._sock = sock
                    self._reconnecting = False
                    self._error = None
                return sock, leftover
            except OSError:
                time.sleep(self._reconnect_delay_s)
        return None

    def _read_loop(self, initial_leftover: bytes = b"") -> None:
        leftover = initial_leftover
        last_rx = time.monotonic()
        try:
            while True:
                with self._lock:
                    if not self._running or self._sock is None:
                        break
                    sock = self._sock

                if leftover:
                    self._feed_bytes(leftover, time.monotonic())
                    leftover = b""
                    last_rx = time.monotonic()
                    continue

                try:
                    data = sock.recv(4096)
                except (TimeoutError, socket.timeout):
                    if not self.is_running:
                        break
                    if time.monotonic() - last_rx <= self._stall_timeout_s:
                        continue
                    data = b""
                except OSError as exc:
                    if not self.is_running:
                        break
                    if not self.auto_reconnect:
                        raise ConnectionError(str(exc)) from exc
                    data = b""

                if not data:
                    if not self.is_running:
                        break
                    if not self.auto_reconnect:
                        raise ConnectionError("ESP32 Wi-Fi stream disconnected.")
                    reconnected = self._try_reconnect()
                    if reconnected is None:
                        raise ConnectionError(
                            f"Lost Wi-Fi stream from {self.host}:{self.port_num} and could not reconnect."
                        )
                    sock, leftover = reconnected
                    last_rx = time.monotonic()
                    continue

                last_rx = time.monotonic()
                self._feed_bytes(data, last_rx)
        except Exception as exc:
            with self._lock:
                if self._running:
                    self._error = str(exc)
        finally:
            with self._lock:
                self._running = False
                self._reconnecting = False
                sock = self._sock
                self._sock = None
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
