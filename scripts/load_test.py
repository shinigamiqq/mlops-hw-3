"""HTTP streaming load test: 30 requests per concurrency level, after warmup."""
import argparse, asyncio, json, os, statistics, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[1]
PROMPTS=['Какие действуют ограничения загрузки файлов?','Какой тариф у моей организации?','Проверь текущий статус сервиса upload.']
async def one(client, sem, i):
    async with sem:
        start=time.perf_counter(); status='error'; first=None; request_id=None; chars=0; error=None
        try:
            async with client.stream('POST','/chat',headers={'Authorization':'Bearer '+os.getenv('USER_TOKEN_ALICE','dev-alice-token')},json={'session_id':f'load-{uuid.uuid4().hex}','message':PROMPTS[i%len(PROMPTS)]},timeout=120) as r:
                r.raise_for_status(); event=''
                async for line in r.aiter_lines():
                    if line.startswith('event: '): event=line[7:]
                    elif line.startswith('data: '):
                        try: d=json.loads(line[6:])
                        except: continue
                        if event=='start': request_id=d.get('request_id')
                        elif event=='token':
                            if first is None and d.get('content'): first=(time.perf_counter()-start)*1000
                            chars+=len(d.get('content',''))
                        elif event=='done': status='completed'
                        elif event=='error': status='error'; error=d.get('error')
        except Exception as e: error=f'{type(e).__name__}: {e}'
        return {'index':i,'status':status,'duration_ms':(time.perf_counter()-start)*1000,'ttft_ms':first,'chars':chars,'request_id':request_id,'error':error}

async def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='baseline'); p.add_argument('--concurrency',type=int,default=4); p.add_argument('--requests',type=int,default=30); p.add_argument('--base-url',default=os.getenv('APP_URL','http://localhost:8000')); a=p.parse_args()
    import yaml
    config_path=ROOT/'configs'/f'{a.config}.yaml'
    if not config_path.exists(): raise SystemExit(f'Config not found: {config_path}')
    async with httpx.AsyncClient(base_url=a.base_url) as c:
        h=await c.get('/health'); h.raise_for_status()
        expected=f"{a.config}-{yaml.safe_load(config_path.read_text(encoding='utf-8')).get('version')}"
        if h.json().get('version') != expected: raise SystemExit(f"App runs {h.json().get('version')}, expected {expected}. Set AGENT_CONFIG={a.config} and recreate app container.")
        warm=await one(c,asyncio.Semaphore(1),-1)
        sem=asyncio.Semaphore(a.concurrency); wall_start=time.perf_counter()
        rows=await asyncio.gather(*(one(c,sem,i) for i in range(a.requests)))
        wall_seconds=time.perf_counter()-wall_start
    durations=sorted(x['duration_ms'] for x in rows)
    ttfts=sorted(x['ttft_ms'] for x in rows if x['ttft_ms'] is not None)
    def pct(values,q): return values[min(len(values)-1,max(0,int((len(values)-1)*q)))] if values else None
    success=sum(x['status']=='completed' for x in rows)
    report={'config':a.config,'concurrency':a.concurrency,'requests':a.requests,'warmup':warm,'wall_seconds':wall_seconds,'success':success,'errors':a.requests-success,'success_rate':success/a.requests if a.requests else 0,'throughput_rps':success/wall_seconds if wall_seconds else 0,'p50_ttft_ms':statistics.median(ttfts) if ttfts else None,'p95_ttft_ms':pct(ttfts,.95),'p50_duration_ms':statistics.median(durations) if durations else None,'p95_duration_ms':pct(durations,.95),'measurements':rows,'created_at':datetime.now(timezone.utc).isoformat()}
    out=ROOT/'reports'/'load'; out.mkdir(parents=True,exist_ok=True); path=out/f'{a.config}_c{a.concurrency}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in report.items() if k!='measurements'},ensure_ascii=False,indent=2)); print('Measurements:',path.relative_to(ROOT))
if __name__=='__main__': asyncio.run(main())
