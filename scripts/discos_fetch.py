"""Physical properties of every catalogued object from ESA DISCOSweb (DISCOS_TOKEN).

Mass, dimensions, cross-sections and object class give each object's area-to-mass ratio (drag
sensitivity), a better hard-body radius than radar cross-section, and the mass needed to turn an
observed velocity change into an impactor momentum. DISCOS terms do not allow redistribution, so the
table is written only to $DISCOS_OUT and stored in the private repository.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://discosweb.esoc.esa.int/api/objects"
FIELDS = ["satno", "cosparId", "name", "objectClass", "mass", "shape", "width", "height", "depth", "diameter",
          "span", "xSectMax", "xSectMin", "xSectAvg", "firstEpoch", "predDecayDate"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch_all(token, page_size=100):
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "DiscosWeb-Api-Version": "2",
                      "User-Agent": "ThermoSwarm-Observatory (research)"})
    rows, page, pages = [], 1, None
    while pages is None or page <= pages:
        r = s.get(API, params={"page[size]": page_size, "page[number]": page, "sort": "satno",
                               "fields[object]": ",".join(FIELDS)}, timeout=120)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "60"))
            time.sleep(wait + 1)
            continue
        r.raise_for_status()
        j = r.json()
        pages = j.get("meta", {}).get("pagination", {}).get("totalPages", page)
        for o in j.get("data", []):
            a = o.get("attributes", {})
            rows.append({f: a.get(f) for f in FIELDS})
        if page % 50 == 0:
            log(f"page {page}/{pages}, {len(rows)} objects")
        page += 1
    return pd.DataFrame(rows)


def main():
    out = Path(os.environ.get("DISCOS_OUT", "store/discos"))
    out.mkdir(parents=True, exist_ok=True)
    d = fetch_all(os.environ["DISCOS_TOKEN"])
    d = d[d.satno.notna()].copy()
    d["satno"] = d.satno.astype(int)
    for c in ("mass", "width", "height", "depth", "diameter", "span", "xSectMax", "xSectMin", "xSectAvg"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["area_to_mass"] = d.xSectAvg / d.mass                      # m^2/kg, drag sensitivity
    d["hbr_m"] = (d.xSectMax / 3.141592653589793) ** 0.5           # radius of a disk with the largest cross-section
    d["span_m"] = d[["span", "width", "height", "depth", "diameter"]].max(axis=1)
    d.to_parquet(out / "discos_objects.parquet", index=False)
    log("objects", len(d), "with mass", int(d.mass.notna().sum()), "with mean cross-section", int(d.xSectAvg.notna().sum()))
    print(d.objectClass.value_counts().head(12).to_string())
    import json
    (out / "summary.json").write_text(json.dumps(dict(
        objects=int(len(d)), with_mass=int(d.mass.notna().sum()), with_cross_section=int(d.xSectAvg.notna().sum()),
        with_area_to_mass=int(d.area_to_mass.notna().sum()),
        classes={str(k): int(v) for k, v in d.objectClass.value_counts().items()},
        area_to_mass_quantiles={str(q): float(d.area_to_mass.quantile(q)) for q in (0.1, 0.5, 0.9)}), indent=1))


if __name__ == "__main__":
    sys.exit(main())
