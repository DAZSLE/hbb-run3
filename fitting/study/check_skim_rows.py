"""Rows of every shifted skim file against the nominal file of the same job: rows.py <period dir> [prefix]. Region signal-ggf-BDT. Prints files off by >15 %."""
import sys, os, re, collections, time
from concurrent.futures import ThreadPoolExecutor
from XRootD import client
from XRootD.client.flags import DirListFlags
import pyarrow.parquet as pq
B = sys.argv[1].rstrip("/") + "/"; pre = sys.argv[2] if len(sys.argv) > 2 else ""; R = "signal-ggf-BDT"
fs = client.FileSystem("root://cmseos.fnal.gov/")
def ls(p):
    for i in range(3):
        s, l = fs.dirlist(p)
        if s.ok: return [x.name for x in l]
        if "not" in s.message.lower() and "exist" in s.message.lower() or "unable to open" in s.message.lower(): return []
        time.sleep(1)
    return []
def rows(p):
    for i in range(4):
        try: return pq.read_metadata("/eos/uscms" + p).num_rows
        except Exception as e: time.sleep(1 + i)
    return None
ds = [d for d in ls(B) if d.startswith(pre) and not re.match("JetMET|Muon|EGamma", d)]
with ThreadPoolExecutor(12) as ex:
    V = list(ex.map(lambda d: (d, [v for v in ls(B + d + "/parquet") if re.match("nominal|JES|JER|UES", v)]), ds))
    fold = [(d, v) for d, l in V for v in l if "nominal" in l]
    F = [(d, v, f) for (d, v), l in zip(fold, ex.map(lambda a: ls(f"{B}{a[0]}/parquet/{a[1]}/{R}"), fold)) for f in l if f.endswith(".parquet")]
    nom = {(d, f) for d, v, f in F if v == "nominal"}; F = [x for x in F if (x[0], x[2]) in nom]; print(len(ds), "datasets,", len(F), "files", flush=True)
    N = dict(zip(F, ex.map(lambda x: rows(f"{B}{x[0]}/parquet/{x[1]}/{R}/{x[2]}"), F)))
bad = collections.defaultdict(list); n = 0
for (d, v, f), k in N.items():
    if v == "nominal": continue
    k0 = N[d, "nominal", f]
    if k is None or k0 is None: bad[d, v].append((f, "unreadable")); continue
    if k0 < 300: continue
    n += 1
    if abs(k / k0 - 1) > .15: bad[d, v].append((f, round(k / k0, 2)))
print(n, "shifted files compared,", sum(map(len, bad.values())), "off")
for (d, v), l in sorted(bad.items()): print("  ", d, v, " ".join(f"{f.replace('.parquet','')}:{r}" for f, r in l[:12]))
