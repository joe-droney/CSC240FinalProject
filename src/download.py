"""Download immutable local snapshots of the eleven prospectus seasons."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

def download():
    records = []
    for year in range(2014, 2025):
        season = f'{year % 100:02d}{(year + 1) % 100:02d}'
        url = f'https://www.football-data.co.uk/mmz4281/{season}/E0.csv'
        target = ROOT / 'data/raw' / f'E0_{season}.csv'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            print('Downloading', url, flush=True)
            with urlopen(Request(url, headers={'User-Agent': 'CSC240 academic analysis'}), timeout=60) as response:
                target.write_bytes(response.read())
        records.append({'season': year, 'url': url, 'file': str(target.relative_to(ROOT)),
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    (ROOT / 'data/raw/manifest.json').write_text(json.dumps({'checked_utc': datetime.now(timezone.utc).isoformat(), 'files': records}, indent=2))

if __name__ == '__main__':
    download()
