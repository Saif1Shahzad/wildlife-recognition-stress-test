from types import SimpleNamespace
import numpy as np
from PIL import Image

from improved.adaptive_sahi import detect_with_sahi, generate_tiles, nms_boxes
from improved.ir_enhance import is_ir_or_low_light, maybe_enhance_crop
from improved.speciesnet_classifier import label_mapping
from improved.temporal_gate import has_temporal_support, suppress_static_boxes
from improved.track_aggregation import aggregate_probabilities, aggregate_votes, ranked_crops
from improved.track_merger import merge_tracks
from improved.viewpoint_router import ViewpointRouter


def test_track_aggregation():
    v1 = np.array([[0.8, 0.2], [0.6, 0.4]])
    v2 = np.array([[0.3, 0.7]])
    assert aggregate_probabilities([v1, v2], ['a', 'b'], 2) == ('b', 0.7)
    assert aggregate_votes([]) == (None, None)
    assert aggregate_votes([('a', 0.6), ('a', 0.8), ('b', 0.9)]) == ('a', 0.7)

    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    frame[50:150, 50:150] = 200
    crops = ranked_crops({0: [(0, [60, 60, 140, 140])]}, {0: frame}, padding=0.2, maximum=3)
    assert len(crops[0]) == 1


def test_temporal_gate_and_static_suppression():
    static_frames = [[i, [[10.0, 10.0, 100.0, 100.0, 0.45]]] for i in range(4)]
    filtered = suppress_static_boxes(static_frames, iou_threshold=0.9, min_static_frames=3)
    assert all(len(boxes) == 0 for _, boxes in filtered)
    supported, _, info = has_temporal_support(static_frames, gate_conf=0.4, high_conf=0.65, min_hits=2)
    assert supported is False
    assert info['supporting_frames'] == 0

    moving_frames = [
        [0, [[10.0, 10.0, 80.0, 80.0, 0.48]]],
        [1, [[120.0, 30.0, 190.0, 100.0, 0.52]]],
        [2, []],
    ]
    supported_move, _, info_move = has_temporal_support(moving_frames, gate_conf=0.4, high_conf=0.65, min_hits=2)
    assert supported_move is True
    assert info_move['supporting_frames'] == 2


def test_adaptive_sahi_and_nms():
    tiles = generate_tiles(1000, 700, tile_size=512, overlap=0.2)
    assert len(tiles) >= 4
    kept = nms_boxes([[10, 10, 50, 50, 0.9], [12, 12, 52, 52, 0.7], [200, 200, 260, 260, 0.8]], iou_threshold=0.5)
    assert len(kept) == 2

    class DummyDetector:
        def detect(self, img, threshold):
            h, w = img.shape[:2]
            if w > 600:
                return SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros((0,)))
            return SimpleNamespace(xyxy=np.array([[10.0, 10.0, 40.0, 40.0]]), confidence=np.array([0.8]))

    frame = np.zeros((700, 1000, 3), dtype=np.uint8)
    boxes = detect_with_sahi(frame, DummyDetector(), threshold=0.3)
    assert len(boxes) >= 1 and boxes[0][4] == 0.8


def test_ir_enhance_and_track_merger():
    gray_bgr = np.full((64, 64, 3), 30, dtype=np.uint8)
    gray_bgr[:32, :32] = 70
    assert is_ir_or_low_light(gray_bgr) is True
    out, applied = maybe_enhance_crop(gray_bgr)
    assert applied is True and out.shape == gray_bgr.shape

    tracks = {
        1: [(0, [10, 10, 50, 50]), (2, [14, 12, 54, 52])],
        2: [(5, [18, 15, 58, 55]), (7, [22, 18, 62, 58])],
        3: [(1, [400, 400, 420, 420])],  # length-1 noise tracklet
    }
    merged = merge_tracks(tracks, (640, 480), min_frames=2, max_frame_gap=10, max_norm_dist=0.15)
    assert len(merged) == 1
    assert len(merged[0]) == 4


def test_speciesnet_mapping_and_viewpoint_router():
    synth_taxa = [
        'id1;mammalia;carnivora;felidae;leopardus;pardalis;ocelot',
        'id2;mammalia;artiodactyla;tayassuidae;dicotyles;tajacu;collared peccary',
        'id3;mammalia;artiodactyla;tayassuidae;;;peccary family',
    ]
    mapped = label_mapping(['ocelot', 'collared peccary', 'peccary', 'bird'], synth_taxa)
    assert len(mapped['ocelot']) == 1
    assert len(mapped['collared peccary']) == 1
    assert len(mapped['peccary']) == 1
    assert len(mapped['bird']) == 0

    router = ViewpointRouter(bioclip_model=None)
    img = Image.new('RGB', (128, 128), color=(80, 110, 60))
    prob = router.aerial_probability([img])
    assert 0.0 <= prob <= 1.0
