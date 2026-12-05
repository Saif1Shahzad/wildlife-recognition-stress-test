import cv2
import numpy as np

from baseline.frame_sampling import paper_images, sample_frames
from baseline.parse_output import alias_map, parse_output
from baseline.prompts import build_prompt
from dataset import vocabulary


def _write_synth_video(path, n_frames=30, size=(640, 480)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * 5 % 255, 100, 180), dtype=np.uint8)
        cv2.rectangle(frame, (80 + i * 4, 90), (200 + i * 4, 210), (0, 220, 0), -1)
        writer.write(frame)
    writer.release()


def test_prompts_and_parser():
    labels = vocabulary()
    aliases = alias_map(labels)
    p0 = build_prompt('baseline', labels)
    p1 = build_prompt('p1', labels)
    p2 = build_prompt('p2', labels, ['Cue A'])
    assert 'EMPTY RULE' not in p0
    assert 'EMPTY RULE' in p1
    assert 'DISAMBIGUATION' in p2 and '- Cue A' in p2

    assert parse_output('Ocelot|High', aliases, allow_empty=False)['species'] == 'ocelot'
    assert parse_output('EMPTY|High', aliases, allow_empty=False)['parse_error'] is True
    assert parse_output('EMPTY|High', aliases, allow_empty=True)['is_empty'] is True
    assert parse_output('EMPTY|Low', aliases, allow_empty=True)['parse_error'] is True
    assert parse_output('saddleback tamarin|High', aliases, allow_empty=True)['species'] == 'saddleback tamarin '
    assert parse_output('Panthera onca|Low', aliases, allow_empty=True)['species'] == 'jaguar'
    assert parse_output('Invalid output text', aliases, allow_empty=True)['parse_error'] is True


def test_frame_sampling_and_resize(tmp_path):
    vid = tmp_path / 'sample.mp4'
    _write_synth_video(vid, n_frames=30, size=(640, 480))
    sampled = list(sample_frames(vid, 10))
    assert [idx for idx, _ in sampled] == [1, 4, 7, 10, 13, 16, 19, 22, 25, 28]
    images = paper_images(vid, 10, 768)
    assert len(images) == 10
    assert all(max(im.size) == 768 for im in images)
