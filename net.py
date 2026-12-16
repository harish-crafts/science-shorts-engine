"""One shared HTTP session for the whole pipeline (retries + connection pool)."""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import HTTP_HEADERS

session = requests.Session()
session.headers.update(HTTP_HEADERS)
_retries = Retry(total=3, backoff_factor=0.7,
                 status_forcelist=[429, 500, 502, 503, 504],
                 allowed_methods=["GET", "POST"])
_adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=_retries)
session.mount("https://", _adapter)
session.mount("http://", _adapter)


def download(url, path, timeout=60, max_bytes=250 * 1024 * 1024, headers=None):
    """Stream a URL to disk. Returns True on success."""
    try:
        with session.get(url, stream=True, timeout=timeout, headers=headers) as res:
            if res.status_code != 200:
                print(f"   ⚠️ download {res.status_code}: {url[:90]}")
                return False
            total = 0
            with open(path, "wb") as f:
                for chunk in res.iter_content(1024 * 256):
                    total += len(chunk)
                    if total > max_bytes:
                        print(f"   ⚠️ download too large, skipped: {url[:90]}")
                        return False
                    f.write(chunk)
        return total > 1024
    except Exception as exc:
        print(f"   ⚠️ download failed ({exc.__class__.__name__}): {url[:90]}")
        return False
