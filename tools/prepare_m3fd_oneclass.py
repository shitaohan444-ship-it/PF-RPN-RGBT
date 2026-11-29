#!/usr/bin/env python3
"""M3FD -> single-class (object) COCO annotation + leakage-safe 8:2 split.

Source of truth:
  - COCO-style labels:   data/rgbt/M3FD/annotations/instances_default.json
    (6 classes, 4200 images, 34,408 boxes, file_name '00000.png')
  - Scene frame ranges:  data/rgbt/_meta_src/scenario.json
    (official scene metadata: scenario -> scene -> [min,max] frame ranges)

Split rule:
  - No official train/val mode field available; fall back to 8:2 with seed=42.
  - Split at SCENE granularity (contiguous frame ranges), so frames of the
    same scene/sequence never leak across train/val.
  - Greedy closest-to-840 assignment over seed-42-shuffled scenes.
  - This script is the recorded split definition (reproducible).

Outputs written under data/rgbt/M3FD/annotations/:
  m3fd_train_rgb_oneclass.json   file_name 'vi/00000.png', category_id=1 'object'
  m3fd_val_rgb_oneclass.json     same, val split
  m3fd_train_tir_oneclass.json   file_name 'ir/00000.png', same boxes
  m3fd_val_tir_oneclass.json     same, val split
  m3fd_val_6class_orig.json      original 6-class annotations for the val split
                                 (file_name '00000.png', untouched categories)
"""
import argparse
import copy
import json
import random
from pathlib import Path

TARGET_VAL = 840  # 4200 * 0.2
SEED = 42


def load_scene_ranges(scenario_path: Path):
    scenarios = json.loads(scenario_path.read_text(encoding='utf-8'))
    scenes = []  # (scenario_name, scene_name, [(min, max), ...])
    for sc in scenarios:
        for scene in sc['scene']:
            scenes.append((sc['name'], scene['name'],
                           [(r['min'], r['max']) for r in scene['range']]))
    return scenes


def validate_coverage(scenes, n_images=4200):
    covered = []
    for _, _, ranges in scenes:
        for lo, hi in ranges:
            covered.extend(range(lo, hi + 1))
    cnt = len(covered)
    uniq = len(set(covered))
    missing = [i for i in range(n_images) if i not in set(covered)]
    dup = cnt - uniq
    print(f'[coverage] frames spanned={cnt} unique={uniq} missing={len(missing)} dup={dup}')
    if missing:
        print(f'[coverage] WARNING missing indices (first 20): {missing[:20]}')
    if dup:
        print(f'[coverage] WARNING {dup} duplicated indices -> overlap in scene ranges')
    return uniq, missing, dup


def split_scenes(scenes, target=TARGET_VAL, seed=SEED):
    """Seed-42 greedy scene split.

    Scene sizes are counted on UNIQUE frame indices (scenario.json has a few
    overlapping ranges). Returns per-scene unique index sets for val scenes.
    """
    rng = random.Random(seed)
    items = sorted(scenes, key=lambda s: (s[0], s[1]))
    uidx = []
    for i in range(len(items)):
        s = set()
        for lo, hi in items[i][2]:
            s.update(range(lo, hi + 1))
        uidx.append(s)
    order = list(range(len(items)))
    rng.shuffle(order)
    val_idx = []
    val_u = set()
    for i in order:
        size = len(uidx[i])
        cur = len(val_u)
        cand = len(val_u | uidx[i])
        if cur == 0 or cand <= target or abs(cand - target) < abs(cur - target):
            val_idx.append(i)
            val_u |= uidx[i]
    train_idx = sorted(set(range(len(items))) - set(val_idx))
    return train_idx, sorted(val_idx), val_u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/rgbt/M3FD')
    ap.add_argument('--scenario-json', default='data/rgbt/_meta_src/scenario.json')
    args = ap.parse_args()
    root = Path(args.data_root)
    ann_dir = root / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    src = json.loads((ann_dir / 'instances_default.json').read_text(encoding='utf-8'))
    images = src['images']
    anns = src['annotations']
    cats = src['categories']
    print(f'[src] images={len(images)} anns={len(anns)} cats={[c["name"] for c in cats]}')
    assert len(images) == 4200

    id2img = {im['id']: im for im in images}
    # bbox legality check
    bad = 0
    per_cls = {}
    for a in anns:
        x, y, w, h = a['bbox']
        img = id2img[a['image_id']]
        W, H = img['width'], img['height']
        if x < -1 or y < -1 or w <= 0 or h <= 0 or x + w > W + 1 or y + h > H + 1:
            bad += 1
        per_cls[a['category_id']] = per_cls.get(a['category_id'], 0) + 1
    print(f'[bbox check] out-of-bounds boxes={bad}  per-class={per_cls}')

    # scene split (missing/overlapped indices resolved: not-listed -> train,
    # overlap -> val wins, recorded in split record)
    scenes = sorted(load_scene_ranges(Path(args.scenario_json)), key=lambda s: (s[0], s[1]))
    validate_coverage(scenes)
    train_sc, val_sc, val_u = split_scenes(scenes)
    val_cnt = len(val_u)
    print(f'[split] scenes total={len(scenes)} train_scenes={len(train_sc)} val_scenes={len(val_sc)} val_images={val_cnt}')

    val_ids = val_u
    train_ids = set(range(4200)) - val_ids
    print(f'[split] train_images={len(train_ids)} val_images={len(val_ids)}')
    assert len(val_ids) == val_cnt

    img_by_name = {im['file_name']: im for im in images}

    def build(ids, prefix):
        out_imgs, out_anns = [], []
        id_map = {}
        for i, fid in enumerate(sorted(ids)):
            name = f'{fid:05d}.png'
            im = img_by_name[name]
            new_id = i + 1
            id_map[im['id']] = new_id
            out_imgs.append({
                'id': new_id, 'file_name': f'{prefix}{name}',
                'width': im['width'], 'height': im['height'],
            })
        ann_id = 1
        for a in anns:
            if a['image_id'] not in id_map:
                continue
            out_anns.append({
                'id': ann_id, 'image_id': id_map[a['image_id']],
                'category_id': 1, 'bbox': a['bbox'],
                'area': float(a['bbox'][2] * a['bbox'][3]),
                'iscrowd': 0, 'ignore': 0, 'segmentation': [],
            })
            ann_id += 1
        return {
            'info': src.get('info', {}),
            'licenses': src.get('licenses', []),
            'categories': [{'id': 1, 'name': 'object', 'supercategory': ''}],
            'images': out_imgs,
            'annotations': out_anns,
        }

    def build_6class(ids):
        out = copy.deepcopy(src)
        id_set = {img_by_name[f'{i:05d}.png']['id'] for i in ids}
        out['images'] = [im for im in out['images'] if im['id'] in id_set]
        out['annotations'] = [a for a in out['annotations'] if a['image_id'] in id_set]
        return out

    for split_name, ids in [('train', train_ids), ('val', val_ids)]:
        (ann_dir / f'm3fd_{split_name}_rgb_oneclass.json').write_text(
            json.dumps(build(ids, 'vi/'), ensure_ascii=False), encoding='utf-8')
        (ann_dir / f'm3fd_{split_name}_tir_oneclass.json').write_text(
            json.dumps(build(ids, 'ir/'), ensure_ascii=False), encoding='utf-8')
        print(f'[out] m3fd_{split_name}_rgb/tir_oneclass.json  images={len(ids)}')

    (ann_dir / 'm3fd_val_6class_orig.json').write_text(
        json.dumps(build_6class(val_ids), ensure_ascii=False), encoding='utf-8')
    print('[out] m3fd_val_6class_orig.json (original 6-class, val split only)')

    # record split for reproducibility
    rec = {'seed': SEED, 'target_val': TARGET_VAL, 'val_count': val_cnt,
           'train_scenes': [scenes[i][:2] for i in train_sc],
           'val_scenes': [scenes[i][:2] for i in val_sc],
           'resolution_rules': {'indices_not_listed_in_scenario_json': 'train',
                                'overlapping_ranges': 'val wins'}}
    (ann_dir / 'm3fd_split_record.json').write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[out] m3fd_split_record.json')


if __name__ == '__main__':
    main()
