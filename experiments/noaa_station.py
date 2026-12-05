"""NOAA regional station smoke test. No synthetic runtime fallback."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.request
from urllib.parse import urlparse

BASE = 'https://www.coralreefwatch.noaa.gov/product/vs/data/'
STATIONS = {key: BASE + key + '.txt' for key in ('lakshadweep','gulf_of_kutch','gulf_of_mannar')}
HOSTS = {'www.coralreefwatch.noaa.gov','coralreefwatch.noaa.gov'}
HEADER = 'YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max'.split()
FIELDS = ['sst_min_c','sst_max_c','sst_c','anomaly_c','hotspot_c','dhw_c_weeks','alert_code']
MAX_BYTES = 5 * 1024 * 1024

def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def number(value, field):
    x = float(value)
    # Conservative smoke-test guard against nonfinite/sentinel values; verify
    # provider's fill values before using this adapter in production.
    if not math.isfinite(x) or x <= -99 or x >= 999: return None
    if field == 'alert_code':
        return int(x) if x.is_integer() and 0 <= x <= 7 else None
    if field in ('hotspot_c','dhw_c_weeks') and x < 0: return None
    if field.startswith('sst_') and not -3 <= x <= 50: return None
    if field == 'anomaly_c' and not -30 <= x <= 30: return None
    return x

def parse_station(text):
    lines = text.splitlines()
    def metadata(key):
        matches = [i for i,line in enumerate(lines) if line.strip() == key + ':']
        if len(matches) != 1 or matches[0]+1 >= len(lines): raise ValueError('Missing metadata: '+key)
        return lines[matches[0]+1].strip()
    name=metadata('Name')
    lon=float(metadata('Polygon Middle Longitude')); lat=float(metadata('Polygon Middle Latitude'))
    if not name or not (-90 <= lat <= 90 and -180 <= lon <= 360): raise ValueError('Invalid station marker')
    lon=(lon+180)%360-180
    heads=[i for i,line in enumerate(lines) if line.split()==HEADER]
    if len(heads)!=1: raise ValueError('Unexpected NOAA column schema')
    rows=[]; seen=set()
    for line in lines[heads[0]+1:]:
        if not line.strip(): continue
        cells=line.split()
        if len(cells)!=len(HEADER): raise ValueError('Unexpected row width')
        date=dt.date(*map(int,cells[:3])).isoformat()
        if date in seen: raise ValueError('Duplicate observation date: '+date)
        seen.add(date)
        rows.append({'date':date, **{k:number(v,k) for k,v in zip(FIELDS,cells[3:])}})
    if not rows: raise ValueError('No observation rows')
    rows.sort(key=lambda r:r['date'])
    # A recent-only POC does not interpret historical first-valid metadata.
    return {'stationName':name,'marker':{'lat':lat,'lon':lon},'rows':rows}

def validate_url(url):
    p=urlparse(url)
    if p.scheme!='https' or p.hostname not in HOSTS or p.username or p.password or p.port not in (None,443):
        raise ValueError('Unexpected NOAA URL')

class NOAAOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def fetch(url):
    validate_url(url)
    opener=urllib.request.build_opener(NOAAOnlyRedirect())
    req=urllib.request.Request(url,headers={'User-Agent':'ReefGuard-AI-academic-smoke/0.1'})
    with opener.open(req,timeout=20) as response:
        validate_url(response.geturl())
        raw=response.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES: raise ValueError('Response too large')
    return raw

def atomic_write(path, data):
    temp=path.with_name(path.name+'.tmp')
    temp.write_bytes(data); os.replace(temp,path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region',choices=STATIONS,required=True)
    p.add_argument('--days',type=int,default=90)
    p.add_argument('--out',type=Path,default=Path('artifacts/noaa'))
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    if not 1<=a.days<=365: p.error('--days must be 1..365')
    a.out.mkdir(parents=True,exist_ok=True)
    meta_path=a.out/(a.region+'.snapshot.json'); url=STATIONS[a.region]
    if a.offline:
        meta=json.loads(meta_path.read_text()); digest=meta['rawSha256']
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest): raise ValueError('Invalid hash')
        raw=(a.out/(digest+'.txt')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest or meta['sourceUrl']!=url: raise ValueError('Cache integrity mismatch')
    else:
        raw=fetch(url); digest=hashlib.sha256(raw).hexdigest()
        meta={'sourceUrl':url,'fetchedAt':utcnow(),'rawSha256':digest}
    parsed=parse_station(raw.decode('utf-8-sig'))
    latest=parsed['rows'][-1]
    latest_date=dt.date.fromisoformat(latest['date']); today=dt.datetime.now(dt.timezone.utc).date()
    if latest_date>today: raise ValueError('Unexpected future observation')
    if (today-latest_date).days>365: raise ValueError('No recent observations; check upstream availability')
    cutoff=latest_date-dt.timedelta(days=a.days-1)
    parsed['rows']=[r for r in parsed['rows'] if dt.date.fromisoformat(r['date'])>=cutoff]
    if not a.offline:
        atomic_write(a.out/(digest+'.txt'),raw)
        atomic_write(meta_path,json.dumps(meta,indent=2).encode())
    result={**parsed,**meta,'stationId':a.region,'latest':latest,'observationDate':latest['date'],
            'status':'cached' if a.offline else 'live','delayed':(today-latest_date).days>3,
            'parserVersion':'poc-0.1','warnings':['Regional observation; alert code mapping and fill conventions require source review.']}
    if a.offline and (dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(meta['fetchedAt'])).total_seconds()>21600:
        result['status']='cached_stale'
    atomic_write(a.out/(a.region+'.json'),json.dumps(result,indent=2,allow_nan=False).encode())
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}|{'rowCount':len(parsed['rows'])},indent=2))

if __name__=='__main__': main()
