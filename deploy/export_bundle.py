"""Build a relocatable sh_infer folder; standard library only, no robot/GPU.

Default is a dry plan. --copy creates a NEW output directory, never overwrites.
Weights are COPIED, not moved. Only the required VAE is copied from base_model.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

EXCLUDED = {'__pycache__', '.git', '.pytest_cache', '.mypy_cache', 'runs', 'model_weights', 'visualization', 'open_loopresults'}
PATH_KEYS = ('project_root', 'checkpoint', 'base_model', 'norm_stats', 'data_path', 'prompt_embedding')


def resolve_paths(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    paths = {}
    for key in PATH_KEYS:
        p = Path(config['model'][key]).expanduser()
        paths[key] = (p if p.is_absolute() else config_path.parent / p).resolve()
    return config, paths


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(config_path):
    config, paths = resolve_paths(config_path)
    source = Path(__file__).resolve().parents[1]
    entries = {}
    def add(file, destination):
        file = Path(file)
        if not file.is_file():
            raise FileNotFoundError(file)
        entries[str(destination).replace('\\', '/')] = file.resolve()
    # Stage only package files. Data/models are added through explicit config
    # paths below, so an existing portable bundle is not copied twice.
    for file in source.rglob('*'):
        relative = file.relative_to(source)
        if file.is_file() and not any(part in EXCLUDED for part in relative.parts) and file.suffix not in ('.pyc', '.pyo'):
            if file.name not in ('config.json', 'bundle_manifest.json', 'bundle_complete.json') or len(relative.parts) != 1:
                add(file, Path('sh_infer') / relative)
    for key, folder, dest in (
        ('project_root', paths['project_root'], Path('runtime/gigaworld-policy')),
        ('checkpoint', paths['checkpoint'], Path('model_weights/sh_step20000/transformer')),
        ('base_model', paths['base_model'] / 'vae', Path('model_weights/Wan2.2-TI2V-5B-Diffusers/vae')),
    ):
        if not folder.is_dir():
            raise FileNotFoundError(f'{key}: {folder}')
        files = [p for p in folder.rglob('*') if p.is_file() and not any(x in EXCLUDED for x in p.relative_to(folder).parts)]
        if not files:
            raise ValueError(f'Empty required directory: {folder}')
        for file in files:
            add(file, Path('sh_infer') / dest / file.relative_to(folder))
    for src, dest in (
        (paths['norm_stats'], 'assets/norm_stats.json'),
        (paths['prompt_embedding'], 'assets/' + paths['prompt_embedding'].name),
        (paths['prompt_embedding'].with_name('embedding.json'), 'assets/embedding.json'),
        (paths['data_path'] / 'meta/info.json', 'assets/data_contract/meta/info.json'),
    ):
        add(src, Path('sh_infer') / dest)
    # These are inspected explicitly, in addition to copying their directories.
    for folder in (paths['checkpoint'], paths['base_model'] / 'vae'):
        if not (folder/'config.json').is_file() or not any(folder.glob('*.bin')) and not any(folder.glob('*.safetensors')):
            raise ValueError(f'Missing config or weight files: {folder}')
    config['model'].update(project_root='runtime/gigaworld-policy', checkpoint='model_weights/sh_step20000/transformer',
                           base_model='model_weights/Wan2.2-TI2V-5B-Diffusers', norm_stats='assets/norm_stats.json',
                           prompt_embedding='assets/' + paths['prompt_embedding'].name, data_path='assets/data_contract')
    config['execution']['log_dir'] = 'runs'
    # Preserve current pending/verified status exactly. Packaging never grants
    # permission to connect or changes thresholds/motion behavior.
    return config, entries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config.json')
    parser.add_argument('--output', type=Path, required=True, help='New parent directory; creates output/sh_infer')
    parser.add_argument('--copy', action='store_true', help='Actually copy after inspecting the default plan')
    parser.add_argument('--sha256', action='store_true', help='Hash source and copied files; slower, recommended for transfer')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    config, entries = build_plan(args.config)
    if output.exists():
        raise FileExistsError(f'Use a new output directory, not an existing path: {output}')
    # Avoid recursively collecting or writing inside package/asset source trees.
    for src in entries.values():
        if output == src or output in src.parents or src.parent == output or src.parent in output.parents:
            raise ValueError(f'Output overlaps a source directory: {output}')
    total = sum(p.stat().st_size for p in entries.values())
    plan = {'mode': 'copy' if args.copy else 'plan_only', 'destination': str(output/'sh_infer'),
            'file_count': len(entries), 'bytes': total, 'GiB': round(total/2**30, 3),
            'sha256': args.sha256, 'emergency_stop_status': config['robot']['emergency_stop'].get('status')}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.copy:
        print('No files copied. Add --copy --sha256 to build and verify this bundle.')
        return
    parent = output.parent
    if not parent.is_dir():
        raise FileNotFoundError(f'Create destination parent first: {parent}')
    if shutil.disk_usage(parent).free < total + 1024**3:
        raise OSError('Not enough space (required files plus 1 GiB margin)')
    output.mkdir()  # exclusive create; interrupted output is never reused
    manifest = []
    for index, (relative, source) in enumerate(sorted(entries.items()), 1):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(source) if args.sha256 else None
        shutil.copy2(source, dest)
        if source.stat().st_size != dest.stat().st_size:
            raise OSError(f'Copy size mismatch: {relative}')
        if digest is not None and sha256(dest) != digest:
            raise OSError(f'Copy hash mismatch: {relative}')
        manifest.append({'path': str(Path(relative).relative_to('sh_infer')).replace('\\','/'),
                         'bytes': dest.stat().st_size, 'sha256': digest})
        if index % 100 == 0 or dest.stat().st_size > 1024**3:
            print(f'Copied {index}/{len(entries)}: {relative}', flush=True)
    cfg = output/'sh_infer/config.json'
    cfg.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    manifest.append({'path':'config.json','bytes':cfg.stat().st_size,'sha256':sha256(cfg) if args.sha256 else None})
    metadata = {'created_utc':datetime.now(timezone.utc).isoformat(), 'hashes_included':args.sha256, 'files':manifest}
    (output/'sh_infer/bundle_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'sh_infer/bundle_complete.json').write_text(json.dumps({'complete':True,'files':len(manifest)}),encoding='utf-8')
    print(f'Bundle complete: {output / "sh_infer"}. No model load or robot connection performed.')


if __name__ == '__main__':
    main()
