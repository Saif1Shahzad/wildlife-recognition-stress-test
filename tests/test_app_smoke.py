"""Smoke checks for the app. Run with WILDLIFE_LIVE_TESTS=1 to test localhost."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.rendering import annotated_frames, media_files, verdict
from app.tabs.batch import batch_metrics, read_truth
from common.labels import active_vocabulary
from common.schema import ClipResult
from common.video_io import Media
from dataset import CLIPS
from eval.metrics import measure


class LocalSmoke(unittest.TestCase):
    def test_five_tabs(self):
        from app.main import build_app

        components = build_app().get_config_file()['components']
        tabs = [item['props']['label'] for item in components if item['type'] == 'tabitem']
        self.assertEqual(tabs[:5], ['Overview', 'Playground', 'Analyze', 'Compare', 'Batch'])

    def test_bad_media_and_trim(self):
        import cv2
        import numpy as np

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            broken = folder / 'broken.mp4'
            broken.write_bytes(b'not a movie')
            with self.assertRaisesRegex(ValueError, 'could not be decoded'):
                Media(broken)
            video = folder / 'long.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 1, (64, 64))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(65):
                    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            media = Media(video)
            self.assertEqual(media.count, 60)
            self.assertIn('first 60 seconds', media.warnings[0])

    def test_person_flag_withholds_media(self):
        record = ClipResult('improved', 'example', False, 'uncertain', 0, [], {'person_detected': True}, {}, {}, [])
        self.assertEqual(annotated_frames(record, {}), [])

    def test_empty_expected_species_does_not_block_results(self):
        record = ClipResult('improved', 'clip.mp4', False, 'ocelot', 1, [], {}, {'total': 1.0}, {}, [])
        self.assertIn('<h2>ocelot</h2>', verdict(record, None))

    def test_preview_preserves_frames_between_detections(self):
        import cv2
        import numpy as np

        record = ClipResult('improved', 'short.mp4', True, 'none', 0, [], {'person_detected': False}, {}, {}, [])
        scan = {'frames': {0: np.zeros((64, 64, 3), dtype=np.uint8)}}
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'short.mp4'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 12, (64, 64))
            self.assertTrue(writer.isOpened())
            try:
                for level in range(0, 200, 20):
                    writer.write(np.full((64, 64, 3), level, dtype=np.uint8))
            finally:
                writer.release()
            _, preview, download = media_files(record, scan, Path(folder), source)
            self.assertIsNotNone(preview, record.warnings)
            self.assertEqual(preview, download)
            capture = cv2.VideoCapture(preview)
            try:
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 12, places=1)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 10)
                for level in range(0, 200, 20):
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertAlmostEqual(float(frame.mean()), level, delta=8)
            finally:
                capture.release()

    def test_extended_vocabulary_maps_roe_deer(self):
        from common.labels import WILDLIFE_PRESET
        from improved.speciesnet_classifier import label_mapping

        label = 'European roe deer'
        native = 'roe-id;mammalia;artiodactyla;cervidae;capreolus;capreolus;european roe deer'
        vocab = active_vocabulary(WILDLIFE_PRESET)
        self.assertNotIn(label, active_vocabulary().labels)
        mapping = label_mapping(vocab.labels, [native], names=vocab.names)
        self.assertEqual(mapping[label], [native])
        self.assertEqual(mapping['deer (species uncertain)'], [])

    def test_full_speciesnet_vocabulary_uses_model_label_file(self):
        from unittest.mock import patch

        from common.labels import SPECIESNET_PRESET
        from improved.speciesnet_classifier import read_native_label_mapping

        records = [
            'id1;aves;passeriformes;muscicapidae;copsychus;malabaricus;white-rumped shama',
            'id2;aves;passeriformes;muscicapidae;copsychus;omissus;white-rumped shama',
            'id3;aves;passeriformes;pycnonotidae;alophoixus;bres;',
            'id4;;;;;;blank',
        ]
        with TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / 'info.json').write_text(json.dumps({'classifier_labels': 'labels.txt'}))
            (model_dir / 'labels.txt').write_text('\n'.join(records))
            with patch('improved.speciesnet_classifier.MODEL_DIR', model_dir):
                mapping = read_native_label_mapping()
                vocab = active_vocabulary(SPECIESNET_PRESET)
        self.assertEqual(tuple(mapping.values()), tuple((record,) for record in records))
        self.assertEqual(vocab.labels, ('white-rumped shama (copsychus malabaricus)',
                                        'white-rumped shama (copsychus omissus)', 'alophoixus bres', 'blank'))
        self.assertTrue(vocab.native_speciesnet)
        self.assertNotIn('alophoixus bres', active_vocabulary().labels)

    def test_custom_vocabulary_and_batch_metric_parity(self):
        vocab = active_vocabulary('Custom', 'Okapi | Okapia johnstoni\nOcelot')
        self.assertEqual(vocab.aliases()['okapia johnstoni'], 'Okapi')
        pred = {'clip_name': 'a.mp4', 'pipeline': 'improved', 'species': 'ocelot', 'is_empty': False,
                'animal_count': 2, 'latency_seconds': 1.234}
        with TemporaryDirectory() as directory:
            labels = Path(directory) / 'ground_truth.csv'
            labels.write_text('clip_id,species,animal_count,is_empty\na.mp4,ocelot,1,false\n')
            actual = read_truth(labels)
            self.assertEqual(batch_metrics([pred], actual)['improved'], measure([(actual['a.mp4'], pred)]))

    def test_showcase_and_results_explorer_populated(self):
        from app.main import preload
        from app.showcase import (
            case_choices,
            kpi_banner_html,
            showcase_analyze_payload,
            showcase_batch_payload,
            showcase_compare_payload,
            study2_ablation_rows,
            visual_gallery_items,
        )
        from app.tabs.results_explorer import benchmark, cached, rerun

        self.assertIn('kpi-grid', kpi_banner_html())
        choices = case_choices()
        self.assertGreaterEqual(len(choices), 6)
        for label in choices:
            v_html, img_path, video_path, tracks, timings, crops, json_path, ann_path = showcase_analyze_payload(label)
            self.assertIn('verdict', v_html)
            self.assertTrue(Path(img_path).is_file())
            self.assertTrue(Path(video_path).is_file())
            self.assertGreaterEqual(len(crops), 3)
            self.assertTrue(all(Path(p).is_file() for p, _ in crops))
            self.assertGreaterEqual(len(timings), 3)
            self.assertTrue(Path(json_path).is_file())
            self.assertTrue(Path(ann_path).is_file())
            self.assertGreater(len(tracks), 0 if 'Empty' not in label else -1)
            cmp_payload = showcase_compare_payload(label)
            self.assertEqual(len(cmp_payload), 13)
            self.assertTrue(Path(cmp_payload[2]).is_file())
            self.assertTrue(Path(cmp_payload[5]).is_file())
            self.assertTrue(Path(cmp_payload[8]).is_file())
            self.assertTrue(Path(cmp_payload[11]).is_file())
            self.assertIn('delta-banner', cmp_payload[12])

        b_rows, b_metrics, b_csv, b_json = showcase_batch_payload()
        self.assertEqual(len(b_rows), 12)
        self.assertIn('A3b_speciesnet_temporal', b_metrics)
        self.assertTrue(Path(b_csv).is_file())
        self.assertTrue(Path(b_json).is_file())

        status_text = preload(False)
        self.assertIsInstance(status_text, str)
        self.assertGreater(len(status_text), 10)

        bench_rows, _ = benchmark()
        self.assertGreaterEqual(len(bench_rows), 7)
        ab_headers, ab_rows, _ = study2_ablation_rows()
        self.assertEqual(len(ab_headers), 9)
        self.assertEqual(len(ab_rows), 10)
        self.assertGreaterEqual(len(visual_gallery_items()), 6)
        truth, base, imp = cached('sa_fari_000106.mp4', 'test')
        self.assertEqual(truth.get('species'), 'ocelot')
        self.assertIn('prediction', base)
        self.assertIn('prediction', imp)
        res = rerun('sa_fari_000106.mp4', 'test')
        self.assertIsInstance(res, dict)
        self.assertTrue(('prediction' in res) or ('cached_improved' in res))


@unittest.skipUnless(os.getenv('WILDLIFE_LIVE_TESTS') == '1', 'Requires the live local Gradio app')
class LiveSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gradio_client import Client

        cls.output = TemporaryDirectory()
        cls.client = Client('http://127.0.0.1:7860', download_files=cls.output.name, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.output.cleanup()

    def request_analysis(self, clip, preset='Dataset species', custom='', thresholds=(0.4, 0.20, 5)):
        from gradio_client import handle_file

        return self.client.predict([handle_file(str(clip))], preset, custom, 'speciesnet', True, False,
                                   False, False, False, *thresholds, '', None, api_name='/analyze')

    def test_analysis_real_clips_and_threshold_config(self):
        import cv2

        checks = ('sa_fari_000805.mp4', 'sa_fari_000269.mp4', 'kabr_21_01_2023_session_5-DJI_0206_002700.mp4',
                  'caltech_6f18b44a-5567-11e8-b0ee-dca9047ef277.mp4')
        for clip in checks:
            with self.subTest(clip=clip):
                output = self.request_analysis(CLIPS / clip)
                record = json.loads(Path(output[6]).read_text())
                self.assertEqual(record['clip_name'], clip)
                self.assertEqual(record['config_snapshot']['classifier'], 'speciesnet')
                self.assertGreater(record['timings']['total'], 0)
                if not record['flags']['person_detected']:
                    self.assertTrue(output[2], record['warnings'])
                    capture = cv2.VideoCapture(output[2])
                    try:
                        self.assertGreater(capture.get(cv2.CAP_PROP_FRAME_COUNT), 1)
                        self.assertTrue(capture.read()[0])
                    finally:
                        capture.release()
                if clip.startswith('caltech'):
                    self.assertIs(record['is_empty'], True)
                    self.assertEqual(record['timings']['vlm'], 0)
                    self.assertEqual(record['timings']['classification'], 0)
        output = self.request_analysis(CLIPS / checks[0], thresholds=(0.41, 0.32, 3))
        snapshot = json.loads(Path(output[6]).read_text())['config_snapshot']
        self.assertEqual((snapshot['empty_threshold'], snapshot['unknown_threshold'], snapshot['crop_count']), (0.41, 0.32, 3))

    def test_custom_label_appears_in_candidates(self):
        result = self.request_analysis(CLIPS / 'sa_fari_000805.mp4', 'Custom', 'ocelot\nokapi\nwild boar')
        record = json.loads(Path(result[6]).read_text())
        self.assertEqual(record['config_snapshot']['classifier'], 'bioclip')
        self.assertIn('okapi', {label for track in record['tracks'] for label, _ in track['top3']})

    def test_analyze_native_speciesnet(self):
        from common.labels import SPECIESNET_PRESET

        vocab = active_vocabulary(SPECIESNET_PRESET)
        result = self.request_analysis(CLIPS / 'sa_fari_000106.mp4', SPECIESNET_PRESET)
        record = json.loads(Path(result[6]).read_text())
        snapshot = record['config_snapshot']
        self.assertTrue(snapshot['native_speciesnet'])
        self.assertEqual(snapshot['active_labels'], list(vocab.labels))
        candidates = {label for track in record['tracks'] for label, _ in track['top3']}
        self.assertTrue(candidates)
        self.assertTrue(candidates <= set(vocab.labels))

    def test_compare_api(self):
        from gradio_client import handle_file

        path = CLIPS / 'sa_fari_000805.mp4'
        result = self.client.predict(handle_file(str(path)), 'baseline', '', '', None, api_name='/compare')
        baseline, improved = (json.loads(Path(result[index]).read_text()) for index in (5, 11))
        self.assertEqual(baseline['pipeline'], 'baseline:qwen:baseline')
        self.assertEqual(baseline['config_snapshot']['vlm_frames'], 10)
        self.assertGreater(baseline['timings']['vlm'], 0)
        self.assertEqual(improved['pipeline'], 'improved')

    def test_batch_ground_truth_and_new_image_cli_parity(self):
        import subprocess
        import sys

        from baseline.frame_sampling import paper_images
        from gradio_client import handle_file

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image = folder / 'unlisted-local-image.png'
            paper_images(CLIPS / 'sa_fari_000805.mp4', 1, 512)[0].save(image)
            output = self.request_analysis(image)
            app_record = json.loads(Path(output[6]).read_text())
            subprocess.run([sys.executable, '-m', 'scripts.infer_cli', '--input', str(image), '--out', str(folder)],
                           check=True, capture_output=True, text=True)
            cli_record = json.loads((folder / (image.name + '.improved.json')).read_text())
            for key in ('species', 'animal_count', 'is_empty', 'config_snapshot'):
                self.assertEqual(app_record[key], cli_record[key])
            truth = folder / 'ground_truth.csv'
            truth.write_text(f'clip_id,species,animal_count,is_empty\n{image.name},ocelot,1,false\n')
            payload = self.client.predict([handle_file(str(image))], '', handle_file(str(truth)), False, api_name='/batch')
            result = json.loads(Path(payload[3]).read_text())
            prediction = result['predictions'][0]
            expected = read_truth(truth)[image.name]
            self.assertEqual(result['metrics']['improved'], measure([(expected, prediction)]))

    def test_invalid_upload_and_trim_messages(self):
        import cv2
        import numpy as np
        from gradio_client.exceptions import AppError

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            broken = folder / 'corrupt.mp4'
            broken.write_bytes(b'broken video')
            with self.assertRaisesRegex(AppError, 'could not be decoded'):
                self.request_analysis(broken)
            long_video = folder / 'long-test.mp4'
            writer = cv2.VideoWriter(str(long_video), cv2.VideoWriter_fourcc(*'mp4v'), 1, (64, 64))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(65):
                    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            output = self.request_analysis(long_video)
            record = json.loads(Path(output[6]).read_text())
            self.assertTrue(any('first 60 seconds' in warning for warning in record['warnings']))

    def test_one_resident_vlm_when_switching_modes(self):
        from baseline.frame_sampling import paper_images
        from gradio_client import handle_file

        with TemporaryDirectory() as temporary:
            image = Path(temporary) / 'fallback-image.png'
            paper_images(CLIPS / 'sa_fari_000805.mp4', 1, 512)[0].save(image)
            file = handle_file(str(image))
            result = self.client.predict([file], 'Dataset species', '', 'speciesnet', True, False, False,
                                         True, False, 0.4, 1.0, 3, '', None, api_name='/analyze')
            record = json.loads(Path(result[6]).read_text())
            self.assertTrue(record['flags']['vlm_fallback_used'])
            self.assertEqual(result[-1].count('Qwen 7B'), 1)
            next_result = self.client.predict(file, 'baseline', '', '', None, api_name='/compare')
            self.assertEqual(next_result[-1].count('Qwen 7B'), 1)


if __name__ == '__main__':
    unittest.main()
