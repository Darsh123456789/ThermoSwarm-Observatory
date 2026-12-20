"""Which external resources can the Observatory actually reach from GitHub Actions?

Reads the repository's secrets as a JSON object (env SECRETS_JSON = toJSON(secrets)), finds the
credentials for each known service by name, and makes one small authenticated request per service.
Writes store/resources/status.json with secret NAMES and pass/fail results only: no secret value,
token or downloaded data is ever printed or written.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "store" / "resources" / "status.json"
UA = {"User-Agent": "ThermoSwarm-Observatory resource probe (research)"}

S = {k: v for k, v in json.loads(os.environ.get("SECRETS_JSON") or "{}").items()
     if k.lower() != "github_token" and v}
VALUES = [v for v in S.values() if len(v) >= 4]


def scrub(msg):
    """Never let a credential appear in a recorded message."""
    msg = str(msg)
    for v in VALUES:
        msg = msg.replace(v, "***")
    return msg[:300]


def find(*patterns, exclude=()):
    """First secret whose name matches all regex patterns (case-insensitive)."""
    for k in sorted(S):
        if all(re.search(p, k, re.I) for p in patterns) and not any(re.search(e, k, re.I) for e in exclude):
            return k
    return None


def pair(service_pat):
    u = find(service_pat, r"user|login|name|email|id$")
    p = find(service_pat, r"pass|pwd|secret", exclude=(r"user",))
    return u, p


def probe(name, fn):
    t0 = time.time()
    try:
        ok, detail = fn()
    except Exception as ex:                      # noqa: BLE001
        ok, detail = False, f"{type(ex).__name__}: {ex}"
    return dict(service=name, ok=None if ok is None else bool(ok), detail=scrub(detail), seconds=round(time.time() - t0, 1))


def spacetrack():
    u, p = pair(r"space.?track")
    if not (u and p):
        return None, "no credentials found"
    s = requests.Session()
    r = s.post("https://www.space-track.org/ajaxauth/login", data=dict(identity=S[u], password=S[p]), headers=UA, timeout=60)
    ok = r.ok and "Failed" not in r.text
    if ok:
        r2 = s.get("https://www.space-track.org/basicspacedata/query/class/gp/NORAD_CAT_ID/25544/format/json", timeout=60)
        ok = r2.ok and r2.text.startswith("[")
        s.get("https://www.space-track.org/ajaxauth/logout", timeout=30)
    return ok, f"secrets {u}/{p}; login and one GP query {'worked' if ok else 'failed'} (HTTP {r.status_code})"


def discos():
    k = find(r"discos")
    if not k:
        return None, "no token found"
    r = requests.get("https://discosweb.esoc.esa.int/api/objects", params={"filter": "eq(satno,25544)"},
                     headers=dict(UA, Authorization=f"Bearer {S[k]}", **{"DiscosWeb-Api-Version": "2"}), timeout=60)
    ok = r.ok and "data" in r.json()
    return ok, f"secret {k}; ISS object record HTTP {r.status_code}"


def earthdata():
    u, p = pair(r"earth.?data|urs|nasa")
    tok = find(r"earth.?data|nasa", r"token")
    if tok:
        r = requests.get("https://cmr.earthdata.nasa.gov/search/collections.json", params={"short_name": "GRACEFO_L1B_ASCII_GRAV_JPL_RL04"},
                         headers=dict(UA, Authorization=f"Bearer {S[tok]}"), timeout=60)
        r2 = requests.get("https://urs.earthdata.nasa.gov/api/users/tokens", headers=dict(UA, Authorization=f"Bearer {S[tok]}"), timeout=60)
        return r2.status_code != 401, f"secret {tok}; token check HTTP {r2.status_code}; CMR HTTP {r.status_code}"
    if not (u and p):
        return None, "no credentials found"
    r = requests.get("https://urs.earthdata.nasa.gov/api/users/tokens", auth=(S[u], S[p]), headers=UA, timeout=60)
    return r.ok, f"secrets {u}/{p}; Earthdata login HTTP {r.status_code}"


def copernicus():
    u, p = pair(r"copernicus|cdse|dataspace")
    if not (u and p):
        return None, "no credentials found"
    r = requests.post("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
                      data=dict(grant_type="password", username=S[u], password=S[p], client_id="cdse-public"), headers=UA, timeout=60)
    return r.ok and "access_token" in r.text, f"secrets {u}/{p}; token request HTTP {r.status_code}"


def vires():
    k = find(r"vires|swarm", r"token|key") or find(r"vires")
    if not k:
        return None, "no VirES token found"
    from viresclient import SwarmRequest
    req = SwarmRequest(url="https://vires.services/ows", token=S[k])
    cols = req.available_collections(details=False)
    names = [c for v in (cols.values() if isinstance(cols, dict) else [cols]) for c in v]
    dns = [c for c in names if "DNS" in c]
    return bool(dns), f"secret {k}; {len(names)} collections, density collections: {', '.join(sorted(dns)[:8]) or 'none'}"


def swarm_diss():
    u, p = pair(r"swarm|esa.?eo|eo.?sign")
    if not (u and p):
        return None, "no credentials found"
    r = requests.get("https://swarm-diss.eo.esa.int/", auth=(S[u], S[p]), headers=UA, timeout=60)
    return r.ok, f"secrets {u}/{p}; dissemination server HTTP {r.status_code}"


def hasdm():
    k = [n for n in S if re.search(r"hasdm|spacewx|set_", n, re.I)]
    if not k:
        return None, "no HASDM credential found"
    return None, f"secrets present: {', '.join(sorted(k))}; access method depends on what SET sent (SQL portal or API)"


def celestrak():
    r = requests.get("https://celestrak.org/NORAD/elements/supplemental/sup-gp.php", params=dict(FILE="starlink", FORMAT="json"), headers=UA, timeout=120)
    n = len(r.json()) if r.ok else 0
    return r.ok and n > 0, f"public; Starlink supplemental (operator-based) element sets: {n}"


def socrates():
    for url in ("https://celestrak.org/SOCRATES/sort-minRange.csv", "https://celestrak.org/SOCRATES/socrates.csv"):
        r = requests.get(url, headers=UA, timeout=120)
        if r.ok and "NORAD_CAT_ID_1" in r.text[:500]:
            return True, f"public; {url} ({r.text.count(chr(10))} lines)"
    return False, f"public; no SOCRATES CSV at the known addresses (last HTTP {r.status_code})"


def tracss():
    r = requests.get("https://api.tracss.gov/todd/omm/v1/stream", params=dict(correlationId="most_recent"), headers=UA, timeout=60)
    return r.ok and len(r.text) > 100, f"public; HTTP {r.status_code}, {len(r.text)} bytes"


def main():
    checks = [("Space-Track", spacetrack), ("ESA DISCOSweb", discos), ("NASA Earthdata", earthdata),
              ("Copernicus Data Space", copernicus), ("ESA Swarm via VirES", vires), ("ESA Swarm dissemination server", swarm_diss),
              ("SET HASDM", hasdm), ("CelesTrak supplemental GP", celestrak), ("CelesTrak SOCRATES", socrates), ("TraCSS public OMM stream", tracss)]
    res = [probe(n, f) for n, f in checks]
    known = set()
    for r in res:
        known |= set(re.findall(r"[A-Z][A-Z0-9_]{2,}", r["detail"]))
    out = dict(checked_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
               secret_names=sorted(S), unused_secret_names=sorted(set(S) - known), results=res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for r in res:
        print(f"{'OK  ' if r['ok'] else ('--  ' if r['ok'] is False else '??  ')}{r['service']}: {r['detail']}")
    print("secret names:", ", ".join(sorted(S)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
