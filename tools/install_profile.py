"""Install one Linux GPU profile. Run from a checkout with Conda on PATH."""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = json.loads((ROOT / 'configs/software_environments.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=spec['profiles'])
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    key = args.profile
    profile = spec['profiles'][key]
    prefix = ROOT / '.venvs' / key
    run = ['conda', 'run', '--no-capture-output', '-p', str(prefix)]
    pip = ['python', '-m', 'pip', 'install']
    commands = [['conda', 'create', '-y', '-p', str(prefix), 'python='+profile['python'], 'pip', *profile.get('conda_packages', [])]]
    for source in profile['source_dirs']:
        repo = spec['external_sources'][source]
        target = ROOT / '.external' / source
        if target.exists():
            if not args.plan and subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'], text=True).strip() != repo['commit']:
                raise SystemExit(f'Existing source revision differs: {target}')
        else:
            commands += [['git','clone','--no-checkout',repo['url'],str(target)], ['git','-C',str(target),'checkout','--detach',repo['commit']]]
    wheel = profile['torch'].split('+')[1]
    commands += [run + pip + ['--index-url', 'https://download.pytorch.org/whl/'+wheel,'torch=='+profile['torch'],'torchvision=='+profile['torchvision']], run + pip + profile['packages']]
    for cmd in profile['additional_commands']:
        commands.append(run + ['bash','-ec',cmd])
    if profile['install_checkout']:
        commands.append(run + pip + ['-e','.'])
    sources = [str(ROOT/'third_party/april_medseg')] + [str(ROOT/'.external'/s) for s in profile['source_dirs']]
    commands += [['conda','env','config','vars','set','-p',str(prefix),'PYTHONPATH='+':'.join(sources)], run+['python','-m','pip','check'],run+['python','-c',f'import torch; assert torch.__version__ == {profile["torch"]!r}; assert torch.cuda.is_available()']]
    if not args.plan:
        if os.name != 'posix' or prefix.exists():
            raise SystemExit('Use Linux and a fresh environment prefix: '+str(prefix))
        (ROOT/'.external').mkdir(exist_ok=True)
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd,cwd=ROOT,check=True)
    print('conda activate '+shlex.quote(str(prefix)))


if __name__ == '__main__':
    main()
