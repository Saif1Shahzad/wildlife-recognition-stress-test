"""Label-constrained reconstructions of the paper's three prompt formats."""
BASELINE_OUTPUT = 'Output format: Label|High or Label|Low\nNo other text.'
REJECTION_OUTPUT = 'Output: Label|High, Label|Low, or EMPTY|High\nNo other text.'


def build_prompt(name, labels, cues=()):
    choices = ', '.join(labels)
    if name == 'baseline':
        return (f'Classify the animal in the images. The images are sampled frames from the same video.\n'
                f'Choose ONLY ONE label from this list:\n{choices}\n{BASELINE_OUTPUT}')
    intro = 'You are analyzing sampled frames from ONE camera-trap video.'
    rules = ('A false positive on an empty clip is a critical error.\n'
             'EMPTY RULE (strict): If you are NOT certain an animal body part appears in at least ONE '
             'frame, output EMPTY|High.\nCLASSIFICATION RULE: Only if an animal is clearly present, '
             'choose EXACTLY ONE label from the valid list.')
    if name == 'p2':
        intro = 'You are a wildlife identification expert reviewing this camera-trap video.'
        rules += ('\nDISAMBIGUATION: Check that the identification is consistent across frames. '
                  'Look for body proportions and silhouette. Ignore color under infrared.')
        if cues:
            rules += '\n' + '\n'.join(f'- {cue}' for cue in cues)
    return f'{intro}\n{rules}\nValid labels: {choices}\n{REJECTION_OUTPUT}'
