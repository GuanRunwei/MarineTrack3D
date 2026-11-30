# -*- coding: utf-8 -*-
"""Profile the 4 exported sequences: category x time distribution, track lengths,
sample chain integrity, annotation schema. Read-only analysis feeding the split design."""
import json, os, sys, io
from collections import Counter, defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQS = ["00", "01", "02", "03"]

def load(d):
    base = os.path.join(ROOT, d, "nuscenes", "v1.0-trainval", "v1.0-trainval")
    t = {}
    for name in ["scene", "sample", "sample_annotation", "sample_data", "instance", "category", "sensor", "attribute"]:
        with open(os.path.join(base, name + ".json"), "r", encoding="utf-8") as f:
            t[name] = json.load(f)
    return base, t

cat_name = {}          # category_token -> name, global
for d in SEQS:
    _, t = load(d)
    for c in t["category"]:
        cat_name[c["token"]] = c["name"]

for d in SEQS:
    base, t = load(d)
    sample = {s["token"]: s for s in t["sample"]}
    # walk chain from scene first_sample_token
    scene = t["scene"][0]
    chain, cur = [], scene["first_sample_token"]
    while cur:
        chain.append(cur)
        cur = sample[cur]["next"]
    ordered_ok = len(chain) == len(t["sample"])
    ts = [sample[k]["timestamp"] / 1e9 for k in chain]
    dur = ts[-1] - ts[0]
    rate = (len(ts) - 1) / dur

    # instance -> category; annotations per instance
    inst_cat = {i["token"]: cat_name[i["category_token"]] for i in t["instance"]}
    ann_per_inst = Counter(i["nbr_annotations"] for i in t["instance"])
    inst_tokens = {i["token"]: i for i in t["instance"]}

    # category x 1-minute bin over sequence time
    bins = 12
    binw = dur / bins
    cat_bin = defaultdict(Counter)   # cat -> bin -> box count
    cat_inst_seq = defaultdict(set)  # cat -> set of instance tokens (per seq)
    for a in t["sample_annotation"]:
        s = sample[a["sample_token"]]
        b = min(bins - 1, int((s["timestamp"] / 1e9 - ts[0]) / binw))
        c = inst_cat[a["instance_token"]]
        cat_bin[c][b] += 1
        cat_inst_seq[c].add(a["instance_token"])

    print(f"== {d} == {scene['name']}: chain_ok={ordered_ok}, {len(ts)} kf, {dur/60:.1f} min, {rate:.2f} Hz")
    for c in sorted(cat_bin):
        row = "".join(f"{cat_bin[c][b]:>6}" for b in range(bins))
        print(f"   {c:<9} boxes/bin(min): {row}   inst={len(cat_inst_seq[c])}")
    trk = [i["nbr_annotations"] for i in t["instance"]]
    trk_sorted = sorted(trk)
    print(f"   track len: median={trk_sorted[len(trk)//2]}, p10={trk_sorted[len(trk)//10]}, p90={trk_sorted[9*len(trk)//10]}, nbr_ann hist(top)={ann_per_inst.most_common(5)}")
    # annotation schema keys
    if d == "00":
        print("   ann keys:", sorted(t["sample_annotation"][0].keys()))
        print("   sample keys:", sorted(t["sample_annotation"][0].keys()))
        print("   scene keys:", sorted(scene.keys()), "| desc:", scene.get("description", "")[:120])
        print("   attribute table size:", len(t["attribute"]))
