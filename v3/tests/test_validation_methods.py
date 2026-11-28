import hashlib
import json

import pytest

from test_transfer_comparison import run
from test_pose_transfer import transfer_root, tiny_config
from semg_fm.pose_transfer.validation_methods import rank_methods, rank_methods_with_winner


def fits(tmp_path):
    paths = []
    for forecast in (False, True):
        for readout in ('direct','anchored_delta'):
            for seed in (0,1):
                path = tmp_path / str(forecast) / readout / str(seed)
                path.mkdir(parents=True)
                c = run("D", seed)["training_contract"]
                pre = c['pretrain_contract']
                if forecast:
                    for recipe in (c, pre):
                        recipe['objective'].update(forecast_weight=.25, forecast_horizon=5)
                c['pose_readout'] = readout
                c['coverage'] = {'val': {'windows': 20}, 'train': {'windows': 48}}
                c['init_encoder_sha256'] = hashlib.sha256(str((seed,forecast)).encode()).hexdigest()
                c['init_encoder'] = str(path / 'ssl.ckpt')
                (path / 'protocol.json').write_text(json.dumps(c))
                summary = dict(global_step=10, planned_steps=10, best_val_checkpoint='best.ckpt',
                               best_val_mae_deg=10.-float(forecast)-float(readout=='anchored_delta')+seed,
                               best_val_checkpoint_sha256=hashlib.sha256(str(path).encode()).hexdigest())
                p = path / 'fit_summary.json'
                p.write_text(json.dumps(summary))
                # Validating methods must not read any test metric.
                (path / 'evaluation.json').write_text('this file must not be opened')
                paths.append(p)
    return paths


def test_val_methods_rank_without_test_and_return_each_winning_checkpoint(tmp_path):
    paths = fits(tmp_path)
    text = rank_methods(paths)
    assert text == rank_methods(list(reversed(paths)))
    assert '8.5000' in text and 'anchored_delta' in text and 'forecast' in text
    for p in paths[-2:]:
        assert json.loads(p.read_text())['best_val_checkpoint_sha256'] in text


def spectral_fits(tmp_path):
    paths = []
    for target in ('patch', 'wide100', 'band100'):
        for seed in (0, 1):
            directory = tmp_path / target / str(seed)
            directory.mkdir(parents=True)
            c = run('C', seed)['training_contract']
            pre = c['pretrain_contract']
            pre.update(ssl_sampling='full_pass', ssl_epochs=1, verified_epochs=1, updates_per_epoch=12,
                       steps=12, actual_steps=12, ssl_subset={'external_fraction': 1.},
                       source_window_counts={task: 12 for task in ('typing','wrist_angle','handwriting','discrete_gesture')})
            c.update(validation_monitor='val/subject_macro_mae_deg', coverage={'val': {'windows': 20}},
                     init_encoder_sha256=hashlib.sha256(str((target, seed)).encode()).hexdigest())
            for stage in (pre, c):
                stage['objective']['spectral_target'] = target
            (directory/'protocol.json').write_text(json.dumps(c))
            path = directory/'fit_summary.json'
            # Micro favors band100, macro favors wide100. Only macro can determine this choice.
            macro = {'patch': 12., 'wide100': 10., 'band100': 11.}[target] + seed
            path.write_text(json.dumps(dict(global_step=10, planned_steps=10, best_val_checkpoint='best.ckpt',
                best_val_checkpoint_sha256=hashlib.sha256(str(directory).encode()).hexdigest(),
                validation_monitor='val/subject_macro_mae_deg', best_val_subject_macro_mae_deg=macro,
                best_val_mae_deg=9. if target == 'band100' else 11.)))
            paths.append(path)
    return paths


def test_spectrum_requires_complete_c_and_selects_macro_across_seeds(tmp_path):
    paths = spectral_fits(tmp_path)
    def winner():
        return rank_methods_with_winner(list(reversed(paths)), spectrum=True)[1]
    chosen = winner()
    assert chosen['objective'] == 'wide100' and chosen['selection_arm'] == 'C'
    assert chosen['mean_val_subject_macro_mae_deg'] == 10.5
    for p in paths:
        summary = json.loads(p.read_text())
        summary.update(best_val_subject_macro_mae_deg=10.)
        p.write_text(json.dumps(summary))
    assert winner()['objective'] == 'reconstruction'
    with pytest.raises(ValueError, match='patch, wide100 and band100'):
        rank_methods_with_winner(paths[2:], spectrum=True)
    summary.pop('best_val_subject_macro_mae_deg')
    paths[-1].write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='macro|validation winner'):
        winner()


def test_spectrum_rejects_partial_external_pool(tmp_path):
    paths = spectral_fits(tmp_path)
    for p in paths:
        file = p.parent/'protocol.json'
        c = json.loads(file.read_text())
        c['pretrain_contract']['ssl_subset']['external_fraction'] = .1
        file.write_text(json.dumps(c))
    with pytest.raises(ValueError, match='full-pass C'):
        rank_methods_with_winner(paths, spectrum=True)


@pytest.mark.parametrize('change', ['missing_seed','duplicate','one_candidate','truncated','changed_data',
                                   'optimizer','wrong_ssl','forecast_mismatch','seedwise_lr','test_input'])
def test_val_methods_reject_unpaired_or_confounding_changes(tmp_path, change):
    paths = fits(tmp_path)
    protocol = paths[-1].parent / 'protocol.json'
    c = json.loads(protocol.read_text())
    if change == 'missing_seed':
        paths.pop()
    elif change == 'duplicate':
        paths.append(paths[-1])
    elif change == 'one_candidate':
        paths = paths[:2]
    elif change == 'truncated':
        c['trainer']['limit_val_batches'] = 1
    elif change == 'changed_data':
        c['train_records_sha256'] = 'cd'*32
    elif change == 'optimizer':
        c['optimizer']['learning_rate'] = 0.3
    elif change == 'wrong_ssl':
        c['init_encoder_sha256'] = 'cd'*32
    elif change == 'forecast_mismatch':
        c['pretrain_contract']['objective']['forecast_weight']=.3
    elif change == 'seedwise_lr':
        for p in paths[1::2]:
            file = p.parent / 'protocol.json'
            conf = json.loads(file.read_text())
            conf['optimizer']['learning_rate'] = .005
            file.write_text(json.dumps(conf))
        c['optimizer']['learning_rate'] = .005
    else:
        paths.append(paths[-1].parent / 'evaluation.json')
    protocol.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        rank_methods(paths)


def test_rank_actual_ssl_and_pose_fits_without_evaluation(transfer_root, tmp_path):
    from omegaconf import OmegaConf
    from pose_transfer import execute

    cfg = tiny_config(transfer_root, tmp_path / 'prepare')
    cfg.action = 'prepare'
    execute(cfg)
    paths = []
    for forecast in (False, True):
        ssl = tmp_path / f'ssl-{forecast}'
        cfg.output_dir, cfg.action, cfg.init_encoder = str(ssl), 'pretrain', None
        cfg.pose_readout = 'direct'
        if forecast:
            OmegaConf.update(cfg, 'objective.forecast_weight', .25, force_add=True)
            OmegaConf.update(cfg, 'objective.forecast_horizon', 2, force_add=True)
        execute(cfg)
        for method in ('direct', 'anchored_delta'):
            dest = tmp_path / f'pose-{forecast}-{method}'
            cfg.output_dir, cfg.action, cfg.pose_readout = str(dest), 'finetune', method
            cfg.init_encoder = str(ssl / 'checkpoints/last.ckpt')
            execute(cfg)
            paths.append(dest / 'fit_summary.json')
    report = rank_methods(paths)
    assert 'forecast(w=0.25, h=2) / anchored_delta' in report
    assert 'reconstruction / direct' in report
