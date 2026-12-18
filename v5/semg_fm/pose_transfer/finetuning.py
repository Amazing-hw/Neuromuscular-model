"""Resolve label-dependent pose settings without changing SSL or its cache key."""
import math


def validate_options(training, study):
    data = training['data']
    seed = data.get('label_seed')
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError('data.label_seed must be null or a nonnegative integer')
    if data.get('label_policy', 'sessions') not in ('sessions', 'per_user'):
        raise ValueError('label_policy must be sessions or per_user')
    tasks = data.get('external_tasks')
    if tasks is not None:
        valid = ('typing', 'discrete_gesture', 'handwriting', 'wrist_angle')
        if (not isinstance(tasks, list) or not tasks or any(t not in valid for t in tasks)
                or len(set(tasks)) != len(tasks)):
            raise ValueError('external_tasks requires unique external task names')
        if study.get('motion_study', 'none') == 'none':
            raise ValueError('external_tasks ablations require a v5 motion study')
    control = study.get('spectral_control', False)
    if type(control) is not bool or (control and (study['frontends'] != ['waveform'] or
                                                 study.get('motion_study', 'none') == 'none')):
        raise ValueError('spectral_control requires a waveform v5 study')
    low = study.get('low_label_schedule', {})
    if not isinstance(low, dict) or set(low) - {
            'steps', 'warmup_steps', 'encoder_lr_scale', 'learning_rate', 'validation_interval'}:
        raise ValueError('invalid low_label_schedule settings')
    if low and study.get('motion_study', 'none') == 'none':
        raise ValueError('low_label_schedule requires a v5 motion study')
    if 'validation_interval' in low and ('val_check_interval' in training['trainer']
                                          or 'check_val_every_n_epoch' in training['trainer']):
        raise ValueError('do not mix validation_interval with Lightning validation overrides')
    for name in ('batch_size', 'batches_per_epoch'):
        if type(data.get(name, 1)) is not int or data.get(name, 1) < 1:
            raise ValueError(f'invalid data.{name}')
    acc = training['trainer']['accumulate_grad_batches']
    if type(acc) is not int or acc < 1:
        raise ValueError('accumulate_grad_batches must be a positive integer')


def pose_schedule(study, base, fraction, steps=None, lr=None):
    """Validation after N optimizer updates = N * accumulation microbatches."""
    low = study.get('low_label_schedule', {}) if fraction < 1 else {}
    steps = low.get('steps', study['pose_steps'] if steps is None else steps)
    lr = low.get('learning_rate', base.optimizer.learning_rate if lr is None else lr)
    warmup = low.get('warmup_steps', base.optimizer.warmup_steps)
    scale = low.get('encoder_lr_scale', base.optimizer.get('encoder_lr_scale', 1.))
    interval = low.get('validation_interval')
    if type(steps) is not int or type(warmup) is not int or not 0 <= warmup < steps:
        raise ValueError('supervised steps must exceed nonnegative integer warmup_steps')
    if type(lr) not in (float, int) or not 0 < lr < math.inf:
        raise ValueError('invalid supervised learning_rate')
    if type(scale) not in (float, int) or not 0 <= scale <= 1:
        raise ValueError('encoder_lr_scale must be between 0 and 1')
    batches = base.data.batches_per_epoch
    if interval is not None:
        if type(interval) is not int or interval <= 0 or interval > steps or steps % interval:
            raise ValueError('validation_interval must divide the number of supervised steps')
        batches = interval * base.trainer.accumulate_grad_batches
    return dict(steps=steps, batches=batches, optimizer=dict(
        learning_rate=float(lr), warmup_steps=warmup, encoder_lr_scale=float(scale)))
