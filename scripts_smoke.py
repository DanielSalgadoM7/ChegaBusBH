import sys
import requests
base = sys.argv[1].rstrip("/")
for path in ("/health", "/paradas?q=a", "/sobre"):
    r = requests.get(base + path, timeout=5)
    assert r.status_code == 200, (path, r.status_code)
    print("ok", path)
