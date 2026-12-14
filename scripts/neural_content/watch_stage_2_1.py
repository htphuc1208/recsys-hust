"""Continuous Stage 2.1 file-API monitor, independent of the kernel WebSocket."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.neural_content.watch_stage_2 import watch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',default='ncb-t4')
    parser.add_argument('--interval',type=float,default=15)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    if args.interval<=0:parser.error('--interval must be positive')
    from colab_cli.common import state as cli_state
    from colab_cli.contents import ContentsClient
    cache=ROOT/'artifacts/neural_content/stage_2_1/monitor'
    cache.mkdir(parents=True,exist_ok=True)
    remote='/content/recsys-hust/reports/neural_content/stage_2_1'

    def fetch():
        session=cli_state.get_session(args.session,ignore_missing_session=True)
        if session is None:raise FileNotFoundError('Session unavailable')
        client=ContentsClient(session)
        client.download(remote+'/background_status.json',str(cache/'status.json'))
        state=json.loads((cache/'status.json').read_text(encoding='utf-8'))
        name,seed=state.get('model'),state.get('seed')
        log_path='execution_log.txt'
        if state['status']=='running' and name in ['S04','S06'] and seed in [1,2] and state.get('current_stage')==f'{name}/seed_{seed}':
            log_path=f'execution_logs/{name}_seed_{seed}.log'
            # Read current-run files; transition snapshots can still contain the previous seed.
            artifact=f'/content/recsys-hust/artifacts/neural_content/stage_2_1/{name}/seed_{seed}'
            state.pop('training',None);state.pop('validation',None)
            try:
                client.download(artifact+'/training_state.json',str(cache/'training_state.json'))
                state['training']=json.loads((cache/'training_state.json').read_text(encoding='utf-8'))
            except FileNotFoundError:
                pass
            try:
                client.download(artifact+'/validation_history.csv',str(cache/'validation_history.csv'))
                history=list(csv.DictReader((cache/'validation_history.csv').open(encoding='utf-8')))
                state['validation']=history[-1] if history else None
            except FileNotFoundError:
                pass
        client.download(remote+'/'+log_path,str(cache/'execution_log.txt'))
        details={key:state.get(key) for key in ['training','validation','gpu_observation','checkpoint'] if state.get(key)}
        text=json.dumps(details,indent=2,ensure_ascii=False)+'\n'+ '\n'.join((cache/'execution_log.txt').read_text(encoding='utf-8',errors='replace').splitlines()[-15:])
        return state,text

    try:return watch(fetch,interval=args.interval,lines=70,once=args.once)
    except KeyboardInterrupt:
        print('\nDa dung theo doi; job Colab tiep tuc chay.')
        return 0


if __name__=='__main__':raise SystemExit(main())
