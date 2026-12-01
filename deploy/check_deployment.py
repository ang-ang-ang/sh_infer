"""Read-only deployment checks; never construct G2Robot or call gdk_init."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys


def verify_bundle(root):
    manifest_path = root/'bundle_manifest.json'
    completed = root/'bundle_complete.json'
    if not completed.is_file() or not json.loads(completed.read_text(encoding='utf-8')).get('complete'):
        raise ValueError('No successful bundle_complete.json marker; export may be incomplete')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    checked = 0
    for row in manifest['files']:
        file = (root/row['path']).resolve()
        if root.resolve() not in file.parents:
            raise ValueError(f'Unsafe manifest path: {row["path"]}')
        if not file.is_file() or file.stat().st_size != row['bytes']:
            raise ValueError(f'Missing/truncated bundle file: {row["path"]}')
        if row['sha256']:
            digest = hashlib.sha256()
            with file.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
            if digest.hexdigest()!=row['sha256']:
                raise ValueError(f'Checksum mismatch: {row["path"]}')
        checked += 1
    print(f'PASS bundle: {checked} files, SHA-256 included={manifest["hashes_included"]}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument('--config',type=Path,default=root/'config.json')
    parser.add_argument('--verify-bundle',action='store_true',help='Verify exported files before editing config')
    parser.add_argument('--imports',action='store_true',help='Import inference snapshot without loading weights')
    parser.add_argument('--cuda',action='store_true',help='Check GPU and bf16 support; no model load')
    parser.add_argument('--gdk',action='store_true',help='Import vendor bindings; the import may start DDS/discovery threads')
    args=parser.parse_args(argv)
    print(f'Python: {sys.version.split()[0]} | {platform.platform()} | {platform.machine()}')
    if args.verify_bundle:
        verify_bundle(root)
        if not (args.imports or args.cuda or args.gdk):
            return 0  # transfer verification only requires the standard library
    sys.path.insert(0,str(root.parent))
    from sh_infer.run_g2_infer import load_config,check_assets
    c=load_config(args.config)
    check_assets(c)
    model=c['model']
    for name,folder in (('transformer',Path(model['checkpoint'])),('vae',Path(model['base_model'])/'vae')):
        if not (folder/'config.json').is_file() or not any(folder.glob('*.bin')) and not any(folder.glob('*.safetensors')):
            raise FileNotFoundError(f'{name}: missing config.json or weights in {folder}')
    if not (Path(model['data_path'])/'meta/info.json').is_file():
        raise FileNotFoundError('data_path/meta/info.json is required by the model loader')
    print('PASS assets: paths, statistics, embedding, model file presence, dataset metadata')
    if args.imports:
        from sh_infer.model_bridge import _load_inference_module
        module=_load_inference_module(Path(model['project_root']))
        print(f'PASS inference imports: {module.__file__}')
    if args.cuda:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA is not available')
        device=torch.device(model['device'])
        with torch.cuda.device(device):
            prop=torch.cuda.get_device_properties(device)
            supported=torch.cuda.is_bf16_supported()
            print(f'GPU: {prop.name}; VRAM={prop.total_memory/2**30:.2f} GiB; torch={torch.__version__}; CUDA build={torch.version.cuda}; bf16={supported}')
            if model.get('dtype')=='bf16' and not supported:raise RuntimeError('Configured bf16 is unsupported')
        print('PASS CUDA (model weights not loaded)')
    if args.gdk:
        sdk=importlib.import_module('agibot_gdk')
        for name in ('Robot','Camera','JointControlReq','JointServoControlReq','JointState','JointStates','CameraType','gdk_init','gdk_release'):
            if not hasattr(sdk,name):raise AttributeError(f'GDK missing {name}')
        for name in ('joint_control_request','joint_servo_control','move_ee_pos','get_joint_states'):
            if not hasattr(sdk.Robot,name):raise AttributeError(f'GDK Robot missing {name}')
        print(f'PASS GDK bindings: {getattr(sdk,"__file__","<built-in>")}; gdk_init and Robot/Camera construction were not called')
    stop=c['robot']['emergency_stop']
    print(f'INFO automatic G2 stop API: {stop.get("status","unknown")}; verified={stop.get("verified",False)}')
    print('Deployment check completed. This does not authorize or validate robot motion.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
