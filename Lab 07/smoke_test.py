"""Check a running server (local or your deployed URL) - standard library only.

    python smoke_test.py http://127.0.0.1:8000
    python smoke_test.py https://your-app.onrender.com
"""
import json
import sys
import urllib.error
import urllib.request

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
failures = 0


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, extra=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name, extra)
    failures += 0 if ok else 1


s, t = call("GET", "/api/health");           check("health is ok", s == 200 and '"ok"' in t, t[:80])
s, t = call("GET", "/api/options");          check("options lists 6 car models", s == 200 and len(json.loads(t)["car_models"]) == 6)
good = {"car_model": "Civic", "year": 2016, "km": 60000, "fuel": "Petrol"}
s, t = call("POST", "/api/predict", good);   check("valid prediction returns 200 + price", s == 200 and json.loads(t)["price_lakh"] > 0, t[:120])
s, t = call("POST", "/api/predict", {**good, "year": 1999}); check("year 1999 rejected with 422", s == 422, t[:100])
s, t = call("POST", "/api/predict", {**good, "km": 5});      check("km 5 rejected with 422", s == 422, t[:100])
s, t = call("POST", "/api/predict", {**good, "fuel": "Diesel"}); check("fuel Diesel rejected with 422", s == 422, t[:100])
s, t = call("POST", "/api/predict", {**good, "car_model": "Ferrari"}); check("unknown model rejected with 422", s == 422, t[:100])
s, t = call("GET", "/");                     check("front end page loads", s == 200 and "Estimate price" in t)
print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
