"""Single entry point for app and command-line inference."""
from baseline.infer import analyze_clip_baseline
from common.labels import active_vocabulary
from common.model_manager import MODELS
from common.video_io import Media
from config import settings
from improved.infer import Options, analyze_clip_improved


def analyze(path, vocab, pipeline='improved', prompt='baseline', options=None, progress=None, manager=MODELS):
    def silent(*_):
        pass

    progress = progress or silent
    config = settings()
    options = options or Options.from_config(config)
    if not 0.1 <= options.empty_threshold <= 0.95 or not 0 <= options.unknown_threshold <= 1:
        raise ValueError('Detection and uncertainty thresholds must be within the supported range.')
    if not 1 <= options.crop_count <= 8:
        raise ValueError('Use between 1 and 8 crops per track.')
    if pipeline not in {'improved', 'baseline', 'compare'} or prompt not in {'baseline', 'p1', 'p2'}:
        raise ValueError('Choose a supported pipeline and Qwen prompt.')
    if vocab.native_speciesnet and (pipeline == 'baseline' or options.classifier != 'speciesnet'):
        raise ValueError('The full SpeciesNet vocabulary requires the SpeciesNet classifier.')
    media = Media(path, config['app']['max_duration_s'], config['app']['max_width'])
    with manager.lock:
        if pipeline == 'baseline':
            result, scan = analyze_clip_baseline(media, manager, vocab, prompt, config, progress)
            return [(result, scan, [])]
        if pipeline == 'improved':
            return [analyze_clip_improved(media, manager, vocab, config, options, progress)]
        baseline_vocab = active_vocabulary() if vocab.native_speciesnet else vocab
        baseline, scan = analyze_clip_baseline(media, manager, baseline_vocab, prompt, config,
                                               lambda value, message: progress(value * 0.5, f'Qwen · {message}'))
        improved = analyze_clip_improved(media, manager, vocab, config, options,
                                          lambda value, message: progress(0.5 + value * 0.5, f'Improved · {message}'))
        if baseline.flags['person_detected'] or improved[0].flags['person_detected']:
            for result in (baseline, improved[0]):
                if not result.flags['person_detected']:
                    result.flags['person_detected'] = True
                    result.warnings.append('The other comparison pass detected a person. Annotated media was withheld.')
            improved = (improved[0], improved[1], [])
        return [(baseline, scan, []), improved]
