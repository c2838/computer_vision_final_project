"""Time the delivered S1 checkpoint with the unchanged S2 timing loop.

Run from Team08_Stage1 with python -B -m src.benchmark_inference --help.
No training, optimizer, weight update, or checkpoint save is performed.
"""
import argparse
import ast
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .data import ClassificationData
from .evaluate import load_checkpoint


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_device(requested):
    if requested == 'auto':
        if torch.cuda.is_available():
            requested = 'cuda:0'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            requested = 'mps'
        else:
            requested = 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu or --device auto')
    if requested == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        raise ValueError('MPS is unavailable; use --device cpu or --device auto')
    return torch.device(requested)


def environment_differences(actual, historical):
    return {key: {'actual': actual.get(key), 'historical': value}
            for key, value in historical.items() if actual.get(key) != value}


def get_nvidia_smi():
    try:
        return subprocess.check_output(['nvidia-smi'], text=True, encoding='utf-8', timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--s2-evaluate', type=Path, required=True)
    parser.add_argument('--s2-metrics', type=Path, required=True)
    parser.add_argument('--s2-manifest', type=Path, required=True)
    parser.add_argument('--device', default='cpu', help='cpu (default), auto, cuda:0, or mps; no GPU model/build restriction')
    parser.add_argument('--out', type=Path, default=Path('results/inference_timing_recheck'))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    root = Path(__file__).resolve().parents[1]
    checkpoint_path = root / 'stage1_model.pth'
    weight_hash = sha256(checkpoint_path)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    s2_metrics = json.loads(args.s2_metrics.read_text(encoding='utf-8'))
    s2_manifest = json.loads(args.s2_manifest.read_text(encoding='utf-8'))
    device = resolve_device(args.device)
    historical_record = json.loads((root / 'results/inference_timing_20261210/metrics.json').read_text(encoding='utf-8'))
    dataset = ClassificationData(args.data_root, 'validation', augment=False)
    # ImageFolder is exactly the sample-discovery mechanism used by S2.
    s2_dataset = ImageFolder(args.data_root / 'validation')
    s1_paths = [p.relative_to(args.data_root).as_posix() for p, _ in dataset.samples]
    s2_paths = [Path(p).relative_to(args.data_root).as_posix() for p, _ in s2_dataset.samples]
    assert s1_paths == s2_paths and len(s1_paths) == 270
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    assert checkpoint['run_id'] == config['run_id'] == 'S1-E2'
    assert checkpoint['epoch'] == config['selected_epoch'] == 17
    assert checkpoint['dropout'] is True
    source = args.s2_evaluate.read_text(encoding='utf-8')
    tree = ast.parse(source)
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                ('update_confusion', 'classification_metrics', 'score', 'time_inference')]
    assert len(selected) == 4
    timing_function = next(n for n in selected if n.name == 'time_inference')
    # Only extend the returned dictionary AFTER measurement. The timer, warm-up,
    # sample preparation and forward/synchronize loop remain byte-for-byte logic.
    ret = timing_function.body[-1]
    assert isinstance(ret, ast.Return) and isinstance(ret.value, ast.Dict)
    ret.value.keys.append(ast.Constant(value='per_image_ms'))
    ret.value.values.append(ast.Name(id='times', ctx=ast.Load()))
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = dict(torch=torch, mean=mean, perf_counter=perf_counter,
                     platform=platform, CLASSES=tuple(s2_dataset.classes))
    exec(compile(module, str(args.s2_evaluate), 'exec'), namespace)
    # Like S2 evaluate(), complete full validation scoring before the timed call.
    metrics, matrix = namespace['score'](model, DataLoader(dataset, batch_size=16), device)
    original = json.loads((root / 'results/final_validation.json').read_text(encoding='utf-8'))['metrics']
    for key in ('samples', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1'):
        assert abs(metrics[key] - original[key]) < 1e-12, (key, metrics[key], original[key])
    assert matrix.tolist() == original['confusion_matrix']
    result = namespace['time_inference'](model, dataset, device)
    assert sha256(checkpoint_path) == weight_hash
    assert len(result['per_image_ms']) == result['timing_images'] == 50
    result.update({
        'measured_at': datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        'checkpoint_run_id': checkpoint['run_id'], 'checkpoint_epoch': checkpoint['epoch'],
        'checkpoint_sha256': weight_hash, 'checkpoint_bytes': checkpoint_path.stat().st_size,
        'model': 'ScratchCNN + Dropout p=0.3', 'input_shape': [1, 1, 200, 200],
        'preprocessing': 'grayscale; Resize(200,200); ToTensor; Normalize(mean=0.5,std=0.5)',
        'warmup_iterations': 5, 'warmup_sample': s1_paths[0],
        'precision': 'float32; no autocast', 'model_mode': 'eval + torch.inference_mode',
        'python': platform.python_version(), 'torch': torch.__version__,
        'torchvision': torchvision.__version__, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'timing_source_sha256': sha256(args.s2_evaluate),
        'timing_source': 'S2 evaluate.py time_inference(), only returned per-image list added after timing',
        'validation_order_matches_s2_all_270': True,
        'timing_sample_paths': s1_paths[:50],
        'timing_sample_sha256': [sha256(args.data_root / p) for p in s1_paths[:50]],
        'validation_metrics_confirmed': metrics,
        's2_reference_ms_per_image': s2_metrics['inference_ms_per_image'],
        's2_reference_is_existing_result_not_remeasured': True,
        's2_manifest_sha256': sha256(args.s2_manifest),
        's2_metrics_sha256': sha256(args.s2_metrics),
        'notes': 'One 50-image measurement; no retraining. Not end-to-end latency; S2 reference is historical, not same-session.',
        'nvidia_smi': get_nvidia_smi() if device.type == 'cuda' else None,
    })
    fields = ('device', 'hardware', 'system', 'torch', 'torchvision', 'cuda')
    historical_environment = {key: historical_record.get(key) for key in fields}
    differences = environment_differences(result, historical_environment)
    result['historical_environment'] = historical_environment
    result['historical_environment_differences'] = differences
    result['matches_recorded_environment_fields'] = not differences
    result['comparison_note'] = ('This is a NEW result; preserve the original 2026-12-10 measurement. '
        'Different environments must not be used for a direct historical S1/S2 speed comparison. '
        'Matching recorded fields alone does not prove equivalent runtime conditions.')
    if differences:
        print('Environment differs from the historical measurement; saving a separate result, not a direct speed comparison.', file=sys.stderr)
    args.out.mkdir(parents=True)
    (args.out / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (args.out / 'per_image_times.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'image_id', 'relative_path', 'sha256', 'inference_ms'])
        for i, (path, image_hash, milliseconds) in enumerate(zip(s1_paths[:50], result['timing_sample_sha256'], result['per_image_ms'])):
            writer.writerow([i, Path(path).stem, path, image_hash, repr(milliseconds)])
    (args.out / 's2_evaluate_reference.py').write_text(source, encoding='utf-8')
    for name, path in [('s2_reference_metrics.json', args.s2_metrics), ('s2_run_manifest.json', args.s2_manifest)]:
        (args.out / name).write_bytes(path.read_bytes())
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_image_ms','timing_sample_sha256','nvidia_smi')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
