import cv2
import numpy as np
import pytest

from eval.evaluate import evaluate
from eval.make_visuals import render_grid, select_cases
from eval.metrics import confidence_intervals, measure


def test_metrics_and_evaluate():
    rows = [
        {'clip_id': 'c1.mp4', 'category': 'standard_day', 'is_empty': False, 'species': 'ocelot', 'animal_count': 1},
        {'clip_id': 'c2.mp4', 'category': 'empty', 'is_empty': True, 'species': 'none', 'animal_count': 0},
    ]
    preds = {
        'c1.mp4': {'is_empty': False, 'species': 'ocelot', 'animal_count': 1, 'confidence': 'high', 'latency_seconds': 2.0, 'parse_error': False},
        'c2.mp4': {'is_empty': True, 'species': 'none', 'animal_count': 0, 'confidence': 'high', 'latency_seconds': 1.0, 'parse_error': False},
    }
    ref = {
        'c1.mp4': {'is_empty': False, 'species': 'puma', 'animal_count': 2, 'confidence': 'low', 'latency_seconds': 20.0, 'parse_error': False},
        'c2.mp4': {'is_empty': False, 'species': 'squirrel', 'animal_count': 1, 'confidence': 'low', 'latency_seconds': 20.0, 'parse_error': False},
    }
    report = evaluate(rows, preds, ref)
    assert report['overall']['accuracy'] == 1.0
    assert report['overall']['empty_f1'] == 1.0
    assert report['overall']['paired_delta']['accuracy'] == 1.0

    with pytest.raises(ValueError):
        evaluate(rows, {'c1.mp4': preds['c1.mp4']}, ref, allow_partial=False)

    ci = confidence_intervals([(rows[0], preds['c1.mp4'], ref['c1.mp4']), (rows[1], preds['c2.mp4'], ref['c2.mp4'])],
                              {}, samples=50, seed=42)
    assert 'delta_accuracy' in ci
    assert measure([(rows[0], preds['c1.mp4'])])['counting_mae'] == 0.0


def test_make_visuals_selection_and_render(tmp_path):
    for name in ('c1.mp4', 'c2.mp4'):
        writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 120))
        for _ in range(10):
            writer.write(np.full((120, 160, 3), 120, dtype=np.uint8))
        writer.release()
    rows = [
        {'clip_id': 'c1.mp4', 'category': 'standard_day', 'is_empty': False, 'species': 'ocelot', 'animal_count': 1},
        {'clip_id': 'c2.mp4', 'category': 'empty', 'is_empty': True, 'species': 'none', 'animal_count': 0},
    ]
    base = {
        'c1.mp4': {'is_empty': False, 'species': 'puma', 'animal_count': 1},
        'c2.mp4': {'is_empty': True, 'species': 'none', 'animal_count': 0},
    }
    imp = {
        'c1.mp4': {'is_empty': False, 'species': 'ocelot', 'animal_count': 1},
        'c2.mp4': {'is_empty': False, 'species': 'squirrel', 'animal_count': 1},
    }
    groups = select_cases(rows, base, imp, seed=42)
    assert len(groups['improvements']) == 1 and len(groups['regressions']) == 1
    out = render_grid('Test', groups['improvements'], tmp_path / 'imp.png', clip_dir=tmp_path)
    assert out is not None and out.is_file()
