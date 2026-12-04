#!/usr/bin/env python3
"""Fetch building footprints for the high-detail region from OpenStreetMap (Overpass API) into worldcache/osm/.
(c) OpenStreetMap contributors, ODbL. One small query per ~10 km tile, sequential, cached."""
import json
import os
import sys
import time

import requests
from pyproj import Transformer

import config as C

ENDPOINTS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter",
             "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


def main():
    out_dir = os.path.join(C.CACHE, "osm"); os.makedirs(out_dir, exist_ok=True)
    min_e, max_n, size = C.level_extent("C")
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    n = 4
    step = size / n
    s = requests.Session(); s.headers["User-Agent"] = C.UA
    for j in range(n):
        for i in range(n):
            path = os.path.join(out_dir, f"buildings_{i}_{j}.json")
            if os.path.exists(path):
                continue
            w, sth = tr.transform(min_e + i * step, max_n - (j + 1) * step)
            e, nth = tr.transform(min_e + (i + 1) * step, max_n - j * step)
            pad = 0.004
            q = f'[out:json][timeout:120];(way["building"]({sth - pad:.5f},{w - pad:.5f},{nth + pad:.5f},{e + pad:.5f}););out tags geom;'
            ok = False
            for attempt in range(8):
                ep = ENDPOINTS[attempt % len(ENDPOINTS)]
                try:
                    r = s.post(ep, data={"data": q}, timeout=180)
                    if r.status_code == 200 and r.text.lstrip().startswith("{"):
                        d = r.json()
                        json.dump(d, open(path, "w"))
                        print(f"tile {i},{j}: {len(d['elements'])} buildings via {ep.split('/')[2]}", flush=True)
                        ok = True
                        break
                except requests.RequestException:
                    pass
                time.sleep(4 + attempt * 3)
            if not ok:
                print(f"tile {i},{j}: FAILED", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
