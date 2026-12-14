from pathlib import Path
root = Path('/content/recsys-hust/reports/neural_content/stage_2')
state = root / 'background_status.json'
print(state.read_text() if state.exists() else 'No background status file found')
log = root / 'execution_log.txt'
if log.exists():
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 24000))
        print('\n'.join(stream.read().decode('utf-8', errors='replace').splitlines()[-50:]))
