"""Run baseline (plain, p1, p2) and A2-A7 ablations on the public confirmatory benchmark."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import baseline.detector_tracker as det_mod
import dataset as ds_mod
import improved.run_improved as imp_mod
from baseline.detector_tracker import DetectorCache
from baseline.frame_sampling import paper_images
from baseline.parse_output import alias_map, parse_output
from baseline.prompts import build_prompt
from config import CONFIGS, DOCS, RESULTS, read_json, settings, write_json
from eval.evaluate import evaluate
from eval.make_visuals import render_grid, select_cases, write_selection_doc
from eval.run_ablations import fmt_num, fmt_pct
from improved.bioclip_classifier import Classifier
from improved.speciesnet_classifier import MODEL_DIR as SPECIESNET_DIR, SpeciesNet
from improved.viewpoint_router import ViewpointRouter
from models import Detector, VLM
from scripts.fetch_public_confirmatory import PUBLIC_CLIPS, PUBLIC_MANIFEST, PUBLIC_NAMES


OUT_DIR = RESULTS / 'public_confirmatory'
SUMMARY_DIR = RESULTS / 'summary'


def _patch_clips_dir():
    det_mod.CLIPS = PUBLIC_CLIPS
    imp_mod.CLIPS = PUBLIC_CLIPS
    ds_mod.CLIPS = PUBLIC_CLIPS


def _run_det_cache(rows):
    cache = DetectorCache()
    cache.path = OUT_DIR / 'det_cache.json'
    cache.rows = read_json(cache.path) if cache.path.is_file() else {}
    for idx, row in enumerate(rows, 1):
        cache.get(row['clip_id'])
        if idx % 20 == 0 or idx == len(rows):
            print(f'Detector cached {idx}/{len(rows)} clips', flush=True)
    return cache


def _run_qwen_prompt(rows, labels, aliases, prompt_name, det_cache, params):
    cues = read_json(CONFIGS / 'p2_cues.json') if (CONFIGS / 'p2_cues.json').is_file() else []
    prompt = build_prompt(prompt_name, labels, cues if prompt_name == 'p2' else ())
    sig = hashlib.sha256(repr((prompt, aliases, params['vlm_frames'], params['vlm_long_side'])).encode()).hexdigest()
    path = OUT_DIR / f'baseline_qwen_{prompt_name}.json'
    run = read_json(path) if path.is_file() else None
    if not run or run.get('signature') != sig:
        run = {'signature': sig, 'prompt': prompt_name, 'predictions': {}}
    preds = run['predictions']
    pending = [r for r in rows if r['clip_id'] not in preds]
    if not pending:
        return preds
    vlm = VLM('qwen')
    try:
        for idx, row in enumerate(pending, 1):
            cid = row['clip_id']
            det = det_cache.get(cid)
            t0 = perf_counter()
            imgs = paper_images(PUBLIC_CLIPS / cid, params['vlm_frames'], params['vlm_long_side'])
            raw, mem = vlm.predict(prompt, imgs)
            vtime = perf_counter() - t0
            parsed = parse_output(raw, aliases, prompt_name != 'baseline')
            parsed.update(
                raw_output=raw,
                animal_count=det['det_track_count'],
                det_is_empty=det['det_is_empty'],
                det_max_per_frame=det['det_max_per_frame'],
                peak_memory_gb=mem,
                vlm_latency_seconds=vtime,
                latency_seconds=vtime + det['detection_latency_seconds'] + det['tracking_latency_seconds'],
            )
            preds[cid] = parsed
            write_json(path, run)
            print(f'[Qwen {prompt_name}] {idx}/{len(pending)} {cid} -> {parsed["species"]} ({vtime:.2f}s)', flush=True)
    finally:
        vlm.close()
    return preds


def _run_improved_variant(name, rows, det_cache, classifier, params, cfg, *,
                          padding=None, use_temporal_gate=False, use_sahi=False,
                          use_ir_enhance=False, use_track_merge=False,
                          detector_model=None, hybrid_router=None, aerial_classifier=None):
    run_params = {**params, 'padding': padding if padding is not None else params['padding']}
    sig = hashlib.sha256(repr((name, run_params, use_temporal_gate, use_sahi, use_ir_enhance, use_track_merge)).encode()).hexdigest()
    path = OUT_DIR / f'{name}.json'
    run = read_json(path) if path.is_file() else None
    if not run or run.get('signature') != sig:
        run = {'signature': sig, 'predictions': {}}
    preds = run['predictions']
    pending = [r for r in rows if r['clip_id'] not in preds]
    for idx, row in enumerate(pending, 1):
        cid = row['clip_id']
        ev = det_cache.get(cid)
        res = imp_mod.predict(
            cid, ev, classifier, run_params, det_cache.count,
            full_cfg=cfg,
            use_temporal_gate=use_temporal_gate,
            use_sahi=use_sahi,
            use_ir_enhance=use_ir_enhance,
            use_track_merge=use_track_merge,
            detector_model=detector_model,
            hybrid_router=hybrid_router,
            aerial_classifier=aerial_classifier,
        )
        preds[cid] = res
        write_json(path, run)
        if idx % 15 == 0 or idx == len(pending):
            print(f'[{name}] {idx}/{len(pending)} {cid} -> {res["species"]}', flush=True)
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--skip-qwen', action='store_true')
    args = parser.parse_args()

    if not PUBLIC_MANIFEST.is_file():
        raise FileNotFoundError(f'Run python -m scripts.fetch_public_confirmatory first ({PUBLIC_MANIFEST} missing)')
    _patch_clips_dir()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_json(PUBLIC_MANIFEST)
    if args.limit is not None:
        rows = rows[:args.limit]
    names = read_json(PUBLIC_NAMES)
    labels = sorted(names.keys())
    aliases = alias_map(labels, names_path=PUBLIC_NAMES)
    cfg = settings()
    params = cfg['tuned']

    det_cache = _run_det_cache(rows)
    runs = []

    if not args.skip_qwen:
        for p_name, desc in [
            ('baseline', 'Qwen 7B plain prompt (full frames)'),
            ('p1', 'Qwen 7B p1 rejection prompt (full frames)'),
            ('p2', 'Qwen 7B p2 morphology prompt (full frames)'),
        ]:
            preds = _run_qwen_prompt(rows, labels, aliases, p_name, det_cache, params)
            runs.append((f'A0_qwen_{p_name}', desc, preds))

    bioclip = Classifier(labels, [params['template']], names=names)
    runs.append(('A2_bioclip', 'MegaDetector + sharp crops + BioCLIP',
                 _run_improved_variant('A2_bioclip', rows, det_cache, bioclip, params, cfg)))

    has_snet = SPECIESNET_DIR.is_dir()
    if has_snet:
        snet = SpeciesNet(labels, names_path=PUBLIC_NAMES)
        runs.append(('A3_speciesnet', 'MegaDetector + tight crops + SpeciesNet',
                     _run_improved_variant('A3_speciesnet', rows, det_cache, snet, params, cfg, padding=0.0)))
        router = ViewpointRouter(bioclip.model)
        base_clf, base_pad, aerial_clf = snet, 0.0, bioclip
    else:
        print('SpeciesNet cache not found; using BioCLIP for A4-A7 ablation rows.', flush=True)
        router, base_clf, base_pad, aerial_clf = None, bioclip, params['padding'], None

    runs.append(('A4_hybrid_router', 'A3 + label-free ViewpointRouter (SpeciesNet/BioCLIP)',
                 _run_improved_variant('A4_hybrid_router', rows, det_cache, base_clf, params, cfg,
                                       padding=base_pad, hybrid_router=router, aerial_classifier=aerial_clf)))
    runs.append(('A5_temporal_gate', 'A4 + temporal & static-box empty gate',
                 _run_improved_variant('A5_temporal_gate', rows, det_cache, base_clf, params, cfg,
                                       padding=base_pad, use_temporal_gate=True,
                                       hybrid_router=router, aerial_classifier=aerial_clf)))

    det_model = Detector()
    runs.append(('A6_sahi_ir', 'A5 + adaptive SAHI + IR CLAHE',
                 _run_improved_variant('A6_sahi_ir', rows, det_cache, base_clf, params, cfg,
                                       padding=base_pad, use_temporal_gate=True, use_sahi=True,
                                       use_ir_enhance=True, detector_model=det_model,
                                       hybrid_router=router, aerial_classifier=aerial_clf)))
    runs.append(('A7_full_system', 'A6 + track merging (full system)',
                 _run_improved_variant('A7_full_system', rows, det_cache, base_clf, params, cfg,
                                       padding=base_pad, use_temporal_gate=True, use_sahi=True,
                                       use_ir_enhance=True, use_track_merge=True, detector_model=det_model,
                                       hybrid_router=router, aerial_classifier=aerial_clf)))

    ref_preds = runs[0][2] if runs[0][0] == 'A0_qwen_baseline' else None
    summary = []
    per_cat_reports = {}
    for run_id, desc, preds in runs:
        rep = evaluate(rows, preds, ref_preds)
        ov = rep['overall']
        per_cat_reports[run_id] = rep
        summary.append({
            'id': run_id,
            'configuration': desc,
            'coverage': ov['coverage'],
            'n': ov['n'],
            'accuracy': ov['accuracy'],
            'macro_accuracy': ov['macro_accuracy'],
            'empty_f1': ov['empty_f1'],
            'counting_mae': ov['counting_mae'],
            'latency_mean': ov['latency_mean'],
            'delta_accuracy_ci95': ov['ci95'].get('delta_accuracy'),
        })

    csv_path = SUMMARY_DIR / 'public_confirmatory_summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    write_json(SUMMARY_DIR / 'public_confirmatory_summary.json', {'summary': summary, 'per_category': per_cat_reports})

    md_lines = [
        f'# Public Confirmatory & Ablation Summary (n={len(rows)} Clips)',
        '',
        '| ID | Configuration | Species Acc | Macro Acc | Empty F1 | Count MAE | Latency (s) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for rec in summary:
        md_lines.append(
            f"| `{rec['id']}` | {rec['configuration']} | {fmt_pct(rec['accuracy'])} | "
            f"{fmt_pct(rec['macro_accuracy'])} | {fmt_pct(rec['empty_f1'])} | "
            f"{fmt_num(rec['counting_mae'])} | {fmt_num(rec['latency_mean'])} |"
        )
    md_path = DOCS / 'report_assets' / 'public_confirmatory_ablation.md'
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')

    if ref_preds is not None:
        vis_dir = DOCS / 'report_assets' / 'public_comparisons'
        groups = select_cases(rows, ref_preds, runs[-1][2], seed=cfg['seed'])
        for gname, items in groups.items():
            render_grid(f'Public Confirmatory — {gname.title()} (Qwen Baseline vs Full System)',
                        items, vis_dir / f'{gname}.png', clip_dir=PUBLIC_CLIPS)
        write_selection_doc(groups, vis_dir, cfg['seed'])
    print(f'Completed public confirmatory benchmark -> {csv_path}')


if __name__ == '__main__':
    main()
