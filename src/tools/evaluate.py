# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import paddle

from paddle3d.apis.config import Config
from paddle3d.apis.trainer import Trainer
from paddle3d.slim import get_qat_config
from paddle3d.utils.checkpoint import load_pretrained_model
from paddle3d.utils.logger import logger
from paddle3d.utils.reproducibility import build_metrics, resolve_config


def parse_args():
    """
    """
    parser = argparse.ArgumentParser(description='Model evaluation')
    # params of training
    parser.add_argument(
        "--config", dest="cfg", help="The config file.", default=None, type=str)
    parser.add_argument(
        '--batch_size',
        dest='batch_size',
        help='Mini batch size of one gpu or cpu',
        type=int,
        default=None)
    parser.add_argument(
        '--model',
        dest='model',
        help='pretrained parameters of the model',
        type=str,
        default=None)
    parser.add_argument(
        '--num_workers',
        dest='num_workers',
        help='Num workers for data loader',
        type=int,
        default=2)
    parser.add_argument(
        '--run_dir',
        dest='run_dir',
        help='Run directory receiving metrics.json and provenance.',
        default=None,
        type=str)
    parser.add_argument(
        '--quant_config',
        dest='quant_config',
        help='Config for quant model.',
        default=None,
        type=str)

    return parser.parse_args()


def worker_init_fn(worker_id):
    np.random.seed(1024)


def main(args):
    """
    """
    if args.cfg is None:
        raise RuntimeError("No configuration file specified!")
    if args.model is None:
        raise RuntimeError(
            "--model is required so metrics.json can record checkpoint path and hash.")

    if not os.path.exists(args.cfg):
        raise RuntimeError("Config file `{}` does not exist!".format(args.cfg))

    run_dir = Path(args.run_dir).resolve() if args.run_dir else Path(args.model).resolve().parents[1]
    supplied_cfg = Path(args.cfg).resolve()
    existing_resolved = run_dir / 'resolved_config.yaml'
    existing_manifest = run_dir / 'experiment_manifest.json'
    if supplied_cfg.name == 'resolved_config.yaml' and existing_resolved.exists() and existing_manifest.exists():
        resolved_cfg = existing_resolved
    else:
        resolved_cfg, _ = resolve_config(args.cfg, run_dir)
    args.cfg = str(resolved_cfg)
    cfg = Config(path=args.cfg, batch_size=args.batch_size)

    if cfg.val_dataset is None:
        raise RuntimeError(
            'The validation dataset is not specified in the configuration file!'
        )
    elif len(cfg.val_dataset) == 0:
        raise ValueError(
            'The length of validation dataset is 0. Please check if your dataset is valid!'
        )

    dic = cfg.to_dict()
    batch_size = dic.pop('batch_size')
    dic.update({
        'dataloader_fn': {
            'batch_size': batch_size,
            'num_workers': args.num_workers,
            'worker_init_fn': worker_init_fn
        }
    })

    if args.quant_config:
        quant_config = get_qat_config(args.quant_config)
        cfg.model.build_slim_model(quant_config['quant_config'])

    if args.model is not None:
        load_pretrained_model(cfg.model, args.model)
        dic['checkpoint'] = None
        dic['resume'] = False
    else:
        dic['resume'] = True

    trainer = Trainer(**dic)
    result = trainer.evaluate()
    metric_r40 = result[0] if isinstance(result, tuple) else result
    class_metrics = metric_r40.get('Car', {})
    values = None
    for _, metric_values in class_metrics.items():
        if '3d' in metric_values:
            values = metric_values['3d']
            break
    if values is None or len(values) != 3:
        raise RuntimeError('Could not extract Car 3D AP_R40 Easy/Moderate/Hard')
    config = cfg.dic
    manifest_path = run_dir / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    checkpoint_path = Path(args.model).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError("Checkpoint does not exist: {}".format(checkpoint_path))
    settings = dict(config.get('protocol', {}))
    settings.update({
        'recall_type': 'R40',
        'metric_type': '3d',
        'class_name': 'Car',
        'iou_threshold': 0.7,
        'nms_score_threshold': config['model']['head']['nms_score_threshold'],
        'batch_size': batch_size,
        'num_workers': args.num_workers,
        'split_identifier': config['dataset']['split_identifier'],
        'split_hash': config['dataset']['split_hash'],
    })
    metrics = build_metrics(config, manifest, checkpoint_path, values, settings)
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    args = parse_args()
    main(args)
