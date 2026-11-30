# -*- coding: utf-8 -*-
"""Re-cut the 4 exported Pohang sequences into ~20 s clips and produce
CVPR-benchmark-grade splits.

Protocol (see report/split_report.md):
  * Detection : train / val / test   (~70 / 15 / 15 % of keyframes, nuScenes-style)
  * Tracking  : trainval (= train+val) / test
  * Auxiliary : ood_nightshift (night-heavy test) for the domain-gap study
Hard constraints, all machine-verified afterwards:
  * every keyframe / box preserved exactly once (no data loss)
  * splits are disjoint at CLIP level (20 s) -- no frame-level randomness
  * all 5 categories present in EVERY detection split
  * every split draws clips from all 4 source sequences (domain coverage)
Deterministic: fixed RNG seed + uuid5 clip tokens -> identical outputs on re-run.
"""
import json, os, sys, io, csv, uuid, random
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # nuscenes_output/
OUT = os.path.join(ROOT, "splits")
TABLES = os.path.join(OUT, "tables")
SEQS = ["00", "01", "02", "03"]
SEED = 20260924
CLIP_SECONDS = 20.0
KF_HZ = 10.0                       # all exported frames are 10 Hz keyframes
CLIP_FRAMES = int(CLIP_SECONDS * KF_HZ)
KST = timezone(timedelta(hours=9))
RARE = ["yacht", "ship", "buoy", "sailboat"]          # long-tail cats needing stratification
CATS_ALL = ["boat", "sailboat", "ship", "buoy", "yacht"]
DAYNIGHT = {"00": "day", "01": "night", "02": "day", "03": "day"}   # seq 01 = dusk/night run
TABLE_NAMES = ["attribute", "category", "instance", "sample", "sample_annotation",
               "sample_data", "scene", "sensor"]

def seq_base(seq):
    return os.path.join(ROOT, seq, "nuscenes", "v1.0-trainval", "v1.0-trainval")

def load_tables(seq):
    """Load one sequence's tables and re-mint ann/sd/instance tokens.

    Two defects in the source export force this:
      1. annotation / sample_data / instance token values are reused ACROSS
         sequence dirs (806 instances share only 332 unique tokens);
      2. some token values even recur WITHIN one sequence: same-token annotation
         records = 2-3 boxes for one (frame, instance) pair with different
         translations (172 extra records; kept, flagged for QA); same-token
         sample_data records sit on different frames (1478 extra records; all
         kept -- every frame legitimately has its 3 sensor records).
    Remap is deterministic: uuid5(seq|table|orig_token|occurrence_index), and
    prev/next references pick the occurrence with the reciprocal link.
    Sample, scene, category and sensor tokens are globally unique and kept."""
    t = {}
    for name in TABLE_NAMES:
        with open(os.path.join(seq_base(seq), name + ".json"), "r", encoding="utf-8") as f:
            t[name] = json.load(f)

    def remap_table(records, table, link_field_pair):
        occ, cands, recs_by_orig = Counter(), defaultdict(list), defaultdict(list)
        for r in records:
            k = r["token"]
            i = occ[k]
            occ[k] += 1
            nt = uuid5_tok(f"{seq}|{table}|{k}|{i}")
            cands[k].append(nt)
            r["_orig"], r["_new"] = k, nt
            r["token"] = nt
            recs_by_orig[k].append(r)
        back, fwd = link_field_pair              # e.g. ("next", "prev")
        for r in records:
            for ref_field, back_field in (("prev", fwd), ("next", back)):
                orig = r[ref_field]
                if not orig:
                    continue
                pool = recs_by_orig[orig]
                if len(pool) == 1:
                    r[ref_field] = pool[0]["_new"]
                    continue
                pick = next((c for c in pool if c[back_field] == r["_orig"]), pool[0])
                r[ref_field] = pick["_new"]
        for r in records:
            del r["_orig"], r["_new"]

    remap_table(t["sample_annotation"], "ann", ("next", "prev"))
    remap_table(t["sample_data"], "sd", ("next", "prev"))

    i_tok = {}
    for r in t["instance"]:                      # unique within a sequence
        i_tok[r["token"]] = uuid5_tok(f"{seq}|inst|{r['token']}")
        r["token"] = i_tok[r["token"]]
        # first/last are recomputed per output dir; placeholder mapping is enough
        r["first_annotation_token"] = ""
        r["last_annotation_token"] = ""
    for r in t["sample_annotation"]:
        r["instance_token"] = i_tok[r["instance_token"]]
    return t

def uuid5_tok(s):
    return uuid.uuid5(uuid.NAMESPACE_URL, "poc-maritime-v1|" + s).hex

def js(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))

def largest_remainder(total, fractions):
    raw = [total * f for f in fractions]
    base = [int(x) for x in raw]
    order = sorted(range(3), key=lambda i: raw[i] - base[i], reverse=True)
    for i in range(total - sum(base)):
        base[order[i % 3]] += 1
    return base                                             # [train, val, test]

# ================================================================ 1. load & cut
print("[1/5] loading tables & cutting clips ...")
data = {s: load_tables(s) for s in SEQS}

clips = []
for seq in SEQS:
    t = data[seq]
    scene = t["scene"][0]
    samples = {s["token"]: s for s in t["sample"]}
    chain, cur = [], scene["first_sample_token"]
    while cur:
        chain.append(cur)
        cur = samples[cur]["next"]
    assert len(chain) == len(t["sample"]) and chain[-1] == scene["last_sample_token"]

    n = len(chain)
    nclips = max(1, round(n / CLIP_FRAMES))
    per, extra = divmod(n, nclips)
    idx = 0
    for c in range(nclips):
        length = per + (1 if c < extra else 0)
        clips.append({
            "seq": seq, "token": uuid5_tok(f"{seq}|clip{c:04d}"),
            "sample_tokens": chain[idx: idx + length],
            "frame_lo": idx, "frame_hi": idx + length - 1,
            "t_start": samples[chain[idx]]["timestamp"],
            "t_end": samples[chain[idx + length - 1]]["timestamp"],
            "log_token": scene["log_token"],
        })
        idx += length
    assert idx == n
for i, c in enumerate(clips):
    c["name"] = f"scene-{i:04d}"
print(f"    {len(clips)} clips x ~{CLIP_SECONDS:.0f}s, "
      f"{sum(len(c['sample_tokens']) for c in clips)} keyframes total")

# ============================================ 2. per-clip category content profiles
print("[2/5] per-clip category profiles ...")
ts_of = {}
for seq in SEQS:
    for s in data[seq]["sample"]:
        ts_of[s["token"]] = s["timestamp"]
for seq in SEQS:
    t = data[seq]
    cat_by_inst = {i["token"]: i["category_token"] for i in t["instance"]}
    name_by_cat = {c["token"]: c["name"] for c in t["category"]}
    st2clip = {st: c for c in clips if c["seq"] == seq for st in c["sample_tokens"]}
    for a in t["sample_annotation"]:
        cat = name_by_cat[cat_by_inst[a["instance_token"]]]
        c = st2clip[a["sample_token"]]
        c.setdefault("boxes", defaultdict(int))
        c["boxes"][cat] += 1
for c in clips:
    c.setdefault("boxes", {})
    c["rare"] = [r for r in RARE if c["boxes"].get(r, 0) > 0]
    c["n_boxes"] = sum(c["boxes"].values())

global_boxes = defaultdict(int)
for c in clips:
    for k, v in c["boxes"].items():
        global_boxes[k] += v
print("    global boxes:", {k: global_boxes[k] for k in CATS_ALL})
print("    clips containing rare cats:", {r: sum(1 for c in clips if r in c["rare"]) for r in RARE})

# ================================================ 3. split assignment + repair
def assign(fracs):
    rng = random.Random(SEED)
    clip_split = {}
    for seq in SEQS:
        cl = sorted([c for c in clips if c["seq"] == seq], key=lambda c: c["frame_lo"])
        rng.shuffle(cl)
        n_tr, n_va, n_te = largest_remainder(len(cl), fracs[seq])
        for s, lst in [("train", cl[:n_tr]), ("val", cl[n_tr:n_tr + n_va]), ("test", cl[n_tr + n_va:])]:
            for c in lst:
                clip_split[c["name"]] = s
    return clip_split

def repair(cs):
    """Force every rare category into every split; swaps keep per-seq split sizes."""
    log = []
    for _ in range(100):
        changed = False
        for split in ["train", "val", "test"]:
            missing = [r for r in RARE
                       if not any(r in c["rare"] and cs[c["name"]] == split for c in clips)]
            for r in missing:
                donor, pool = None, None
                for p in ["train", "val", "test"]:
                    if p == split:
                        continue
                    cand = sorted([c for c in clips if r in c["rare"] and cs[c["name"]] == p],
                                  key=lambda c: len(c["rare"]))
                    if cand:
                        donor, pool = cand[0], p
                        break
                assert donor, f"no donor clip for {split}/{r}"
                victims = [c for c in clips if cs[c["name"]] == split
                           and c["seq"] == donor["seq"] and not c["rare"]]
                assert victims, f"no rare-free victim clip in {split}/{donor['seq']}"
                victim = victims[-1]
                cs[donor["name"]] = split
                cs[victim["name"]] = pool
                log.append(f"{r}: {donor['name']} {pool}->{split} (swap {victim['name']})")
                changed = True
        if not changed:
            return log
    raise RuntimeError("repair did not converge")

def coverage_report(tag, cs):
    all_ok = True
    for split in ["train", "val", "test"]:
        got = defaultdict(int)
        seqs = defaultdict(int)
        for c in clips:
            if cs[c["name"]] == split:
                seqs[c["seq"]] += 1
                for k, v in c["boxes"].items():
                    got[k] += v
        missing = [k for k in CATS_ALL if got[k] == 0]
        all_ok &= not missing
        print(f"    [{tag}] {split:5s}: per-seq clips={dict(sorted(seqs.items()))}")
        print(f"            boxes: " + "  ".join(f"{k}={got[k]}" for k in CATS_ALL)
              + ("   MISSING " + str(missing) if missing else "  [all 5 ok]"))
    return all_ok

def balance(cs, min_train_share=0.50):
    """Density-aware greedy rebalancing: val/test below 50% of their 15% target for a
    rare class trade a same-sequence dense train clip for a rare-free victim clip.
    Train always keeps >= min_train_share of each rare class's boxes."""
    moved = []
    for _ in range(60):
        did = False
        for r in RARE:                                    # rarest / most clustered first
            gb = global_boxes[r]
            per = {s: 0 for s in ("train", "val", "test")}
            for c in clips:
                per[cs[c["name"]]] += c["boxes"].get(r, 0)
            for s in ("test", "val"):
                target = {"train": 0.70, "val": 0.15, "test": 0.15}[s] * gb
                if per[s] >= 0.5 * target:
                    continue
                best = None
                for c in clips:
                    if cs[c["name"]] != "train" or r not in c["rare"]:
                        continue
                    if per["train"] - c["boxes"].get(r, 0) < min_train_share * gb:
                        continue
                    victims = [v for v in clips if cs[v["name"]] == s
                               and v["seq"] == c["seq"] and not v["rare"]]
                    if not victims:
                        continue
                    new = per[s] + c["boxes"].get(r, 0)
                    score = abs(new - target)
                    if new > per[s] and (best is None or score < best[0]):
                        best = (score, c, victims[-1])
                if best:
                    _, c, v = best
                    cs[c["name"]] = s
                    cs[v["name"]] = "train"
                    moved.append(f"{r}: {c['name']} train->{s} (+{c['boxes'].get(r, 0)} boxes, "
                                 f"swap {v['name']})")
                    did = True
                    break                                  # recompute counts
        if not did:
            break
    return moved

print("[3/5] assigning splits ...")
splits = {}
splits["main"] = assign({s: (0.70, 0.15, 0.15) for s in SEQS})
for line in repair(splits["main"]):
    print("    repair:", line)
for line in balance(splits["main"]):
    print("    balance:", line)
assert coverage_report("main", splits["main"]), "main split violates category coverage"

# auxiliary night-shift protocol: night-heavy test (seq 01 = night), all cats kept
splits["ood_nightshift"] = assign({"00": (0.70, 0.15, 0.15), "01": (0.45, 0.15, 0.40),
                                   "02": (0.70, 0.15, 0.15), "03": (0.70, 0.15, 0.15)})
for line in repair(splits["ood_nightshift"]):
    print("    repair(ood):", line)
balance(splits["ood_nightshift"])
assert coverage_report("ood_nightshift", splits["ood_nightshift"])

# ==================================================== 4. write re-cut table dirs
print("[4/5] writing re-cut table dirs ...")

# merged vocab tables (00/01 miss 'yacht' in their category.json)
def merged_vocab(name):
    out, seen = [], set()
    for seq in SEQS:
        for rec in data[seq][name]:
            if rec["token"] not in seen:
                seen.add(rec["token"])
                out.append(rec)
    return out

VOCAB = {n: merged_vocab(n) for n in ["category", "sensor", "attribute"]}

SAMPLE_OF = {seq: {s["token"]: s for s in data[seq]["sample"]} for seq in SEQS}

def channel_of(filename):
    parts = filename.replace("\\", "/").split("/")
    return parts[2] if len(parts) > 3 else filename

def write_table_dir(dirpath, subset, cs):
    """Write one self-consistent nuScenes table dir for the clips in `subset`.
    Sample / annotation / sample_data chains are REBUILT within each clip from
    timestamps (deterministic, reciprocal, immune to source chain defects)."""
    os.makedirs(dirpath, exist_ok=True)
    clip_of_st, scenes, samples = {}, [], []
    for c in subset:
        scenes.append({
            "token": c["token"], "name": c["name"],
            "description": (f"Pohang maritime clip, source scene-{c['seq']} "
                            f"frames {c['frame_lo']}-{c['frame_hi']} "
                            f"({DAYNIGHT[c['seq']]}), split="
                            f"{cs[c['name']] if cs else 'full'}"),
            "log_token": c["log_token"],
            "nbr_samples": len(c["sample_tokens"]),
            "first_sample_token": c["sample_tokens"][0],
            "last_sample_token": c["sample_tokens"][-1],
        })
        toks = c["sample_tokens"]
        for i, st in enumerate(toks):
            clip_of_st[st] = c
            s = dict(SAMPLE_OF[c["seq"]][st])
            s["scene_token"] = c["token"]
            s["prev"] = toks[i - 1] if i > 0 else ""
            s["next"] = toks[i + 1] if i + 1 < len(toks) else ""
            samples.append(s)
    js(scenes, os.path.join(dirpath, "scene.json"))
    js(samples, os.path.join(dirpath, "sample.json"))

    anns_out, sd_out = [], []
    for seq in SEQS:
        t = data[seq]
        sub = [c for c in subset if c["seq"] == seq]
        if not sub:
            continue
        clip_of_st_s = {st: c for c in sub for st in c["sample_tokens"]}
        for sd in t["sample_data"]:
            c = clip_of_st_s.get(sd["sample_token"])
            if c is None:
                continue
            sd_out.append((c, dict(sd)))
        for a in t["sample_annotation"]:
            c = clip_of_st_s.get(a["sample_token"])
            if c is None:
                continue
            anns_out.append((c, dict(a)))

    # rebuild sample_data chains: per (clip, channel), ordered by timestamp
    by_channel = defaultdict(list)
    for c, sd in sd_out:
        by_channel[(c["token"], channel_of(sd["filename"]))].append(sd)
    for lst in by_channel.values():
        lst.sort(key=lambda x: x["timestamp"])
        for i in range(len(lst)):
            lst[i]["prev"] = lst[i - 1]["token"] if i > 0 else ""
            lst[i]["next"] = lst[i + 1]["token"] if i + 1 < len(lst) else ""
    sd_out = [sd for _, sd in sd_out]              # keep original order in file

    # rebuild annotation chains: per (instance, clip), ordered by (timestamp, file order)
    key_ts = {x["token"]: x["timestamp"] for x in samples}
    by_trk = defaultdict(list)
    for c, a in anns_out:
        by_trk[(a["instance_token"], c["token"])].append(a)
    for lst in by_trk.values():
        lst.sort(key=lambda x: (key_ts[x["sample_token"]],))
        for i in range(len(lst)):
            lst[i]["prev"] = lst[i - 1]["token"] if i > 0 else ""
            lst[i]["next"] = lst[i + 1]["token"] if i + 1 < len(lst) else ""

    anns_out = [a for _, a in anns_out]

    # instance records local to this dir (first/last/nbr recomputed from present anns)
    inst_out = []
    for (inst, _clip), lst in by_trk.items():
        inst_out.append({"token": inst,
                         "category_token": cat_token_of(inst),
                         "nbr_annotations": len(lst),
                         "first_annotation_token": lst[0]["token"],
                         "last_annotation_token": lst[-1]["token"]})
    js(anns_out, os.path.join(dirpath, "sample_annotation.json"))
    js(sd_out, os.path.join(dirpath, "sample_data.json"))
    js(inst_out, os.path.join(dirpath, "instance.json"))
    for name in ["attribute", "category", "sensor"]:
        js(VOCAB[name], os.path.join(dirpath, name + ".json"))
    return len(samples), len(anns_out), len(sd_out)

CAT_OF_INST = {}
for seq in SEQS:
    for i in data[seq]["instance"]:
        CAT_OF_INST[i["token"]] = i["category_token"]

def cat_token_of(inst_token):
    return CAT_OF_INST[inst_token]

ns, na, nsd = write_table_dir(os.path.join(TABLES, "v1.0-full"), clips, None)
print(f"    v1.0-full : clips={len(clips)} samples={ns} anns={na} sample_data={nsd}")

JOBS = [
    ("detection", "v1.0-train",   "main", {"train"}),
    ("detection", "v1.0-val",     "main", {"val"}),
    ("detection", "v1.0-test",    "main", {"test"}),
    ("tracking",  "v1.0-trainval", "main", {"train", "val"}),
    ("tracking",  "v1.0-test",    "main", {"test"}),
    ("ood_nightshift/detection", "v1.0-train", "ood_nightshift", {"train"}),
    ("ood_nightshift/detection", "v1.0-val",   "ood_nightshift", {"val"}),
    ("ood_nightshift/detection", "v1.0-test",  "ood_nightshift", {"test"}),
]
for task, ver, key, keep in JOBS:
    subset = [c for c in clips if splits[key][c["name"]] in keep]
    ns, na, nsd = write_table_dir(os.path.join(TABLES, task, ver), subset, splits[key])
    print(f"    {task}/{ver:13s}: clips={len(subset):3d} samples={ns} anns={na} sample_data={nsd}")

# ============================================== 5. split lists + manifest + config
print("[5/5] writing lists & manifest ...")
LISTS = [
    ("detection", "train.txt", "main", {"train"}),
    ("detection", "val.txt",   "main", {"val"}),
    ("detection", "test.txt",  "main", {"test"}),
    ("tracking",  "trainval.txt", "main", {"train", "val"}),
    ("tracking",  "test.txt",  "main", {"test"}),
    ("ood_nightshift/detection", "train.txt", "ood_nightshift", {"train"}),
    ("ood_nightshift/detection", "val.txt",   "ood_nightshift", {"val"}),
    ("ood_nightshift/detection", "test.txt",  "ood_nightshift", {"test"}),
]
for task, fname, key, keep in LISTS:
    d = os.path.join(OUT, task)
    os.makedirs(d, exist_ok=True)
    names = sorted(c["name"] for c in clips if splits[key][c["name"]] in keep)
    with open(os.path.join(d, fname), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(names) + "\n")

os.makedirs(os.path.join(OUT, "manifests"), exist_ok=True)
with open(os.path.join(OUT, "manifests", "clips_manifest.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scene_name", "source_seq", "day_night", "frame_lo", "frame_hi", "n_frames",
                "t_start_kst", "t_end_kst", "n_boxes"] + [f"boxes_{c}" for c in CATS_ALL] +
               ["split_detection", "split_tracking", "split_ood_nightshift"])
    for c in clips:
        s = datetime.fromtimestamp(c["t_start"] / 1e9, KST).isoformat()
        e = datetime.fromtimestamp(c["t_end"] / 1e9, KST).isoformat()
        w.writerow([c["name"], c["seq"], DAYNIGHT[c["seq"]], c["frame_lo"], c["frame_hi"],
                    len(c["sample_tokens"]), s, e, c["n_boxes"]] +
                   [c["boxes"].get(k, 0) for k in CATS_ALL] +
                   [splits["main"][c["name"]],
                    "trainval" if splits["main"][c["name"]] in ("train", "val") else "test",
                    splits["ood_nightshift"][c["name"]]])

json.dump({"seed": SEED, "clip_seconds": CLIP_SECONDS, "keyframe_hz": KF_HZ,
           "assignment": splits, "global_boxes": {k: global_boxes[k] for k in CATS_ALL},
           "protocol": {"detection": "train/val/test ~70/15/15 of keyframes (clip-level)",
                        "tracking": "trainval=train+val, test=detection test",
                        "domain_axis": "source_seq + day/night (seq 01 night)",
                        "aux": "ood_nightshift: seq01 45/15/40 (night-heavy test)"}},
          open(os.path.join(OUT, "manifests", "split_config.json"), "w"), indent=1)
print("done.")
