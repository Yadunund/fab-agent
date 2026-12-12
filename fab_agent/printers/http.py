"""One way to talk HTTP to a printer, so that every driver tells "refused" from "unknown" and no error shows a secret."""

from __future__ import annotations

import httpx

from fab_agent.printers.base import PrinterRefused


class Http:
    """`service` names the other side in messages; `says` maps status codes to what they mean there."""

    def __init__(self, url: str, service: str, headers: dict[str, str] | None = None, auth: httpx.Auth | None = None,
                 says: dict[int, str] | None = None, timeout_s: float = 30):
        if "@" in url.split("//", 1)[-1].split("/", 1)[0]:
            raise RuntimeError("`url` must not hold a user name or password")
        for value in (headers or {}).values():
            if not (value.isascii() and value.isprintable()) or " " in value:
                raise RuntimeError(f"the key for {service} has characters no key has; copy it again")
        self.url, self.service, self.headers, self.auth = url.rstrip("/"), service, headers or {}, auth
        self.says, self.timeout_s = says or {}, timeout_s

    def call(self, method: str, path: str, **kw) -> httpx.Response:
        """Raises PrinterRefused when the answer is a clear no, RuntimeError when nobody knows what became of the request."""
        try:
            r = httpx.request(method, self.url + path, headers=self.headers | kw.pop("headers", {}), auth=self.auth,
                              timeout=self.timeout_s, **kw)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, OverflowError) as err:
            why = str(err) if isinstance(err, httpx.TransportError) and not isinstance(err, httpx.ProtocolError) else type(err).__name__
            raise RuntimeError(f"cannot reach {self.url}: {why}") from None
        if r.is_client_error:
            raise PrinterRefused(self.says.get(r.status_code) or f"{self.service} refused {method} {path.split('?')[0]}: {r.status_code}")
        if not r.is_success:            # a redirect, or a server or proxy in trouble: the request may still have been carried out
            raise RuntimeError(f"unexpected answer from {self.service} to {method} {path.split('?')[0]}: {r.status_code}")
        return r

    def json(self, path: str) -> dict:
        r = self.call("GET", path)
        if r.status_code == 204:
            return {}
        try:
            return dict(r.json())
        except (TypeError, ValueError):
            raise self.stranger() from None

    def stranger(self) -> RuntimeError:
        return RuntimeError(f"{self.url} did not answer like {self.service}; check the address")

    def read_back(self, path: str) -> bytes:
        """A file the printer holds, before a start. Failing here means that nothing was started."""
        try:
            return self.call("GET", path).content
        except PrinterRefused:
            raise
        except RuntimeError as err:
            raise PrinterRefused(f"cannot read the file back, so it was not started: {err}") from None
