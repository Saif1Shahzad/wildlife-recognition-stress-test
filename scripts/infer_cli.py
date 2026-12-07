"""Run the local application's inference engine without opening a browser."""
import argparse
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from common.inference import analyze
from common.labels import SPECIESNET_PRESET, active_vocabulary
from common.video_io import MEDIA_TYPES
from config import RESULTS, settings, write_json
from improved.infer import Options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--pipeline', choices=('improved', 'baseline', 'compare'), default='improved')
    parser.add_argument('--model', choices=('qwen',), default='qwen')
    parser.add_argument('--prompt', choices=('baseline', 'p1', 'p2'), default='baseline')
    parser.add_argument('--out', type=Path, default=RESULTS / 'cli')
    vocab_args = parser.add_mutually_exclusive_group()
    vocab_args.add_argument('--vocabulary', type=Path)
    vocab_args.add_argument('--speciesnet-full', action='store_true', help='Use every native SpeciesNet class')
    parser.add_argument('--classifier', choices=('speciesnet', 'bioclip'))
    parser.add_argument('--cascade', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--sahi', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--ir', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--merge-tracks', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vlm-fallback', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--empty-threshold', type=float)
    parser.add_argument('--unknown-threshold', type=float)
    parser.add_argument('--crop-count', type=int)
    args = parser.parse_args()
    if args.speciesnet_full:
        if args.pipeline == 'baseline' or args.classifier == 'bioclip':
            parser.error('--speciesnet-full requires SpeciesNet in the improved or compare pipeline.')
        try:
            vocab = active_vocabulary(SPECIESNET_PRESET)
        except ValueError as error:
            parser.error(str(error))
    elif args.vocabulary:
        vocab = active_vocabulary('Custom', args.vocabulary.read_text())
    else:
        vocab = active_vocabulary()
    if args.vocabulary and args.classifier == 'speciesnet':
        parser.error('Use BioCLIP with a custom vocabulary.')
    overrides = {key: getattr(args, key) for key in ('empty_threshold', 'unknown_threshold', 'crop_count')
                 if getattr(args, key) is not None}
    options = Options.from_config(settings(), classifier=args.classifier or ('bioclip' if args.vocabulary else 'speciesnet'),
                                  cascade=args.cascade, sahi=args.sahi, enhance_ir=args.ir,
                                  merge_tracks=args.merge_tracks, vlm_fallback=args.vlm_fallback, **overrides)
    files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_TYPES) if args.input.is_dir() else [args.input]
    if not files:
        parser.error('No supported media files were found.')
    failures = 0
    for index, path in enumerate(files, 1):
        print(f'{index}/{len(files)} {path.name}', flush=True)
        try:
            batch = [result.to_json() for result, _, _ in analyze(path, vocab, args.pipeline, args.prompt, options)]
            output = batch[0] if len(batch) == 1 else batch
        except Exception as error:
            print(f'{path.name}: {error}', file=sys.stderr)
            failures += 1
            continue
        target = args.out / f'{path.name}.{args.pipeline}.json'
        write_json(target, output)
        print(target, flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
