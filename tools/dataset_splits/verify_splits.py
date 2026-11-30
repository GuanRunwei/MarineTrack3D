# -*- coding: utf-8 -*-
"""Independent verification of the generated splits. Reads ONLY the files on disk
(plus the untouched source export) and re-asserts every hard constraint.
Exits non-zero on any violation."""
import json, os, sys, io
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPL = os.path.join(ROOT, "splits")
TB = os.path.join(SPL, "tables")
CATS_ALL = ["boat", "sailboat", "ship", "buoy", "yacht"]
TABLE_NAMES = ["attribute", "category", "instance", "sample", "sample_annotation",
               "sample_data", "scene", "sensor"]

ERRORS = []
def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        ERRORS.append(msg)

def load(d):
    t = {}
    for name in TABLE_NAMES:
        with open(os.path.join(d, name + ".json"), "r", encoding="utf-8") as f:
            t[name] = json.load(f)
    return t

def structural(dirpath, tag):
    """Assert internal consistency; return a compact dict of counts."""
    bad = []
    t = load(dirpath)
    cat_name = {c["token"]: c["name"] for c in t["category"]}
    inst = {i["token"]: i for i in t["instance"]}
    samples = {s["token"]: s for s in t["sample"]}
    anns = {a["token"]: a for a in t["sample_annotation"]}
    sds = {x["token"]: x for x in t["sample_data"]}

    seen = set()
    for sc in t["scene"]:
        n, cur, last = 0, sc["first_sample_token"], None
        while cur:
            n += 1
            last = cur
            seen.add(cur)
            nxt = samples[cur]["next"]
            if nxt:
                if samples[nxt]["prev"] != cur or samples[nxt]["scene_token"] != sc["token"]:
                    bad.append(f"sample-chain {sc['name']}")
            cur = nxt
        if n != sc["nbr_samples"] or last != sc["last_sample_token"]:
            bad.append(f"scene-tree {sc['name']}")
        if samples[sc["first_sample_token"]]["prev"] != "":
            bad.append(f"scene-head {sc['name']}")
    if len(seen) != len(samples):
        bad.append("samples not covered by exactly one scene")

    for a in t["sample_annotation"]:
        if a["sample_token"] not in samples or a["instance_token"] not in inst:
            bad.append("ann ref")
        if a["prev"] and (anns[a["prev"]]["next"] != a["token"]
                          or anns[a["prev"]]["instance_token"] != a["instance_token"]):
            bad.append("ann chain")
        if a["next"] and anns[a["next"]]["prev"] != a["token"]:
            bad.append("ann chain")
    for i in t["instance"]:
        if i["category_token"] not in cat_name:
            bad.append("inst cat ref")
        if i["first_annotation_token"] not in anns or i["last_annotation_token"] not in anns:
            bad.append("inst first/last")
        elif (anns[i["first_annotation_token"]]["instance_token"] != i["token"]
              or anns[i["last_annotation_token"]]["instance_token"] != i["token"]):
            bad.append("inst ownership")
    per_sample = defaultdict(int)
    for x in t["sample_data"]:
        if x["sample_token"] not in samples:
            bad.append("sd ref")
        per_sample[x["sample_token"]] += 1
        if x["prev"] and sds[x["prev"]]["next"] != x["token"]:
            bad.append("sd chain")
        if x["next"] and sds[x["next"]]["prev"] != x["token"]:
            bad.append("sd chain")
    if set(per_sample.values()) != {3}:
        bad.append("not exactly 3 sensor records per sample")

    check(not bad, f"[{tag}] {dirpath.replace(TB + os.sep, '')}: "
                   f"scenes={len(t['scene'])} samples={len(samples)} anns={len(anns)} "
                   f"sd={len(sds)} inst={len(inst)} — {'consistent' if not bad else 'BROKEN: ' + sorted(set(bad))[0] + ' x' + str(len(bad))}")
    return t

def tokens(dirpath):
    t = load(dirpath)
    return ({s["token"] for s in t["sample"]},
            {a["token"] for a in t["sample_annotation"]},
            {x["token"] for x in t["sample_data"]})

# source universes (untouched original export); output ann tokens are occurrence-
# indexed re-mints, so losslessness is asserted by per-sequence counts + uniqueness
SRC = {}
SRC_ANN_N = 0
SRC_SD_N = 0
for seq in ["00", "01", "02", "03"]:
    t = load(os.path.join(ROOT, seq, "nuscenes", "v1.0-trainval", "v1.0-trainval"))
    SRC[seq] = {s["token"] for s in t["sample"]}
    SRC_ANN_N += len(t["sample_annotation"])
    SRC_SD_N += len(t["sample_data"])
SRC_ALL = set().union(*SRC.values())

def src_seq_of(st):
    for seq in SRC:
        if st in SRC[seq]:
            return seq
    return None

print("== structural integrity (chains, refs, scene trees) ==")
structural(os.path.join(TB, "v1.0-full"), "full")
structural(os.path.join(TB, "detection", "v1.0-train"), "det-train")
structural(os.path.join(TB, "detection", "v1.0-val"), "det-val")
structural(os.path.join(TB, "detection", "v1.0-test"), "det-test")
structural(os.path.join(TB, "tracking", "v1.0-trainval"), "trk-trainval")
structural(os.path.join(TB, "tracking", "v1.0-test"), "trk-test")
structural(os.path.join(TB, "ood_nightshift", "detection", "v1.0-train"), "ood-train")
structural(os.path.join(TB, "ood_nightshift", "detection", "v1.0-val"), "ood-val")
structural(os.path.join(TB, "ood_nightshift", "detection", "v1.0-test"), "ood-test")

print("== no data loss / disjointness (detection) ==")
fs, fa, fd = tokens(os.path.join(TB, "v1.0-full"))
check(fs == SRC_ALL, f"master covers all {len(SRC_ALL)} source keyframes ({len(fs)})")
check(len(fa) == SRC_ANN_N == 313996 and len(set(fa)) == len(fa),
      f"master holds all {SRC_ANN_N} source annotations, all tokens unique ({len(fa)})")
check(len(fd) == SRC_SD_N == 240831 and len(set(fd)) == len(fd),
      f"master holds all {SRC_SD_N} source sensor records, all tokens unique ({len(fd)})")
# per-sequence annotation counts preserved exactly
ft = load(os.path.join(TB, "v1.0-full"))
for seq, stoks in SRC.items():
    n = sum(1 for a in ft["sample_annotation"] if a["sample_token"] in stoks)
    check(n == sum(1 for a in load(os.path.join(ROOT, seq, "nuscenes", "v1.0-trainval", "v1.0-trainval"))["sample_annotation"]),
          f"seq {seq}: annotation count preserved ({n})")
tr_s, tr_a, _ = tokens(os.path.join(TB, "detection", "v1.0-train"))
va_s, va_a, _ = tokens(os.path.join(TB, "detection", "v1.0-val"))
te_s, te_a, _ = tokens(os.path.join(TB, "detection", "v1.0-test"))
check(tr_s | va_s | te_s == SRC_ALL and len(tr_s) + len(va_s) + len(te_s) == len(SRC_ALL),
      f"detection train|val|test partition all keyframes ({len(tr_s)}+{len(va_s)}+{len(te_s)} = {len(SRC_ALL)})")
check(not (tr_s & va_s) and not (tr_s & te_s) and not (va_s & te_s), "detection splits pairwise disjoint")
check(tr_a | va_a | te_a == fa and len(tr_a) + len(va_a) + len(te_a) == len(fa),
      f"detection splits partition all annotations ({len(tr_a)}+{len(va_a)}+{len(te_a)} = {len(fa)})")

print("== tracking ==")
tv_s, tv_a, _ = tokens(os.path.join(TB, "tracking", "v1.0-trainval"))
tt_s, tt_a, _ = tokens(os.path.join(TB, "tracking", "v1.0-test"))
check(tv_s | tt_s == SRC_ALL and not (tv_s & tt_s),
      f"tracking trainval|test partition all keyframes ({len(tv_s)}+{len(tt_s)})")
check(tv_s == tr_s | va_s, "tracking trainval == detection train+val")
check(tt_s == te_s and tt_a == te_a, "tracking test == detection test (frames & boxes)")

print("== category coverage per detection split ==")
for tag, dirp in [("train", os.path.join(TB, "detection", "v1.0-train")),
                  ("val", os.path.join(TB, "detection", "v1.0-val")),
                  ("test", os.path.join(TB, "detection", "v1.0-test"))]:
    t = load(dirp)
    cat_name = {c["token"]: c["name"] for c in t["category"]}
    inst_cat = {i["token"]: cat_name[i["category_token"]] for i in t["instance"]}
    boxes, insts = defaultdict(int), defaultdict(set)
    for a in t["sample_annotation"]:
        c = inst_cat[a["instance_token"]]
        boxes[c] += 1
        insts[c].add(a["instance_token"])
    check(all(boxes[c] > 0 for c in CATS_ALL),
          f"{tag}: all 5 categories — " + ", ".join(f"{c}:{boxes[c]}box/{len(insts[c])}inst" for c in CATS_ALL))

print("== domain coverage (source sequence x split, detection) ==")
for tag, tset in [("train", tr_s), ("val", va_s), ("test", te_s)]:
    per = defaultdict(int)
    for st in tset:
        per[src_seq_of(st)] += 1
    check(all(per[s] > 0 for s in SRC), f"{tag}: all 4 sequences present {dict(sorted(per.items()))}")

print("== ood_nightshift protocol ==")
os_, _, _ = tokens(os.path.join(TB, "ood_nightshift", "detection", "v1.0-test"))
ot = load(os.path.join(TB, "ood_nightshift", "detection", "v1.0-test"))
cat_name = {c["token"]: c["name"] for c in ot["category"]}
inst_cat = {i["token"]: cat_name[i["category_token"]] for i in ot["instance"]}
boxes = defaultdict(int)
for a in ot["sample_annotation"]:
    boxes[inst_cat[a["instance_token"]]] += 1
check(all(boxes[c] > 0 for c in CATS_ALL), f"ood test: all 5 categories {dict(boxes)}")
night = sum(1 for st in os_ if src_seq_of(st) == "01")
check(night / len(os_) > 0.5, f"ood test night-majority ({night}/{len(os_)} frames from night seq)")

print("== cross-split instance recurrence (inherent AV caveat, reported only) ==")
def inst_set(dirp):
    return {i["token"] for i in load(dirp)["instance"]}
i_tr = inst_set(os.path.join(TB, "detection", "v1.0-train"))
i_va = inst_set(os.path.join(TB, "detection", "v1.0-val"))
i_te = inst_set(os.path.join(TB, "detection", "v1.0-test"))
print(f"  INFO instance recurrence: train∩val={len(i_tr & i_va)}, train∩test={len(i_tr & i_te)}, "
      f"val∩test={len(i_va & i_te)}  (|train|={len(i_tr)}, |val|={len(i_va)}, |test|={len(i_te)})")

print()
if ERRORS:
    print(f"RESULT: {len(ERRORS)} FAILURES")
    for e in ERRORS:
        print("  -", e)
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
