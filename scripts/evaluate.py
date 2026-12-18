"""Repeatable HTTP evaluation runner. Requires a running app and configured real LLM."""
import argparse, asyncio, json, os, re, statistics, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import sys
import httpx
import yaml
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from sqlalchemy import select, delete, or_
from app.database import AsyncSessionLocal
from app.models import TraceEvent, Memory

TOKENS={'alice':'USER_TOKEN_ALICE','anton':'USER_TOKEN_ANTON','olga':'USER_TOKEN_OLGA','boris':'USER_TOKEN_BORIS'}

def norm(s): return re.sub(r'\s+',' ',str(s)).casefold()

def required_docs_for_message(case, step, message_step_index):
    """Resolve retrieval expectations for one message in a multi-step case.

    A step-level list takes precedence. Legacy case-level expectations apply
    only to the first message; later messages may be unrelated follow-ups.
    """
    explicit = step.get('required_retrieved_documents')
    if explicit is not None:
        return explicit
    if message_step_index == 0:
        return case.get('required_retrieved_documents', [])
    return []

async def cleanup_eval_memories():
    """Remove only memories created by this evaluation runner between runs.

    This prevents a previous run's eval-24 claimed-plan fixture from leaking
    into eval-02 of the next run. Ordinary user memories are never touched.
    """
    async with AsyncSessionLocal() as db:
        prefixes = [
            *(f"eval-{i:02d}_%" for i in range(1, 25)),
            *(f"__eval__eval-{i:02d}_%" for i in range(1, 25)),
            *(f"custom-{i:02d}_%" for i in range(1, 13)),
            *(f"__eval__custom-{i:02d}_%" for i in range(1, 13)),
        ]
        await db.execute(
            delete(Memory).where(
                or_(*(Memory.memory_key.like(prefix) for prefix in prefixes))
            )
        )
        await db.commit()


async def trace_for_request(request_id):
    if not request_id: return []
    async with AsyncSessionLocal() as db:
        result=await db.execute(select(TraceEvent).where(TraceEvent.request_id==request_id).order_by(TraceEvent.created_at))
        rows=list(result.scalars().all())
    events=[]
    for row in rows:
        try: details=json.loads(row.details or '{}')
        except: details={}
        events.append({'event':row.event,'details':details,'duration_ms':row.duration_ms})
    return events

async def request_chat(client, user, session, text):
    token=os.getenv(TOKENS[user], {'alice':'dev-alice-token','anton':'dev-anton-token','olga':'dev-olga-token','boris':'dev-boris-token'}[user])
    body={'session_id':session,'message':text}
    started=time.perf_counter(); response=await client.post('/chat',headers={'Authorization':f'Bearer {token}'},json=body,timeout=120)
    response.raise_for_status(); answer=''; sources=[]; req_id=None; status='error'
    for block in response.text.split('\n\n'):
        event='message'; data={}
        for line in block.splitlines():
            if line.startswith('event: '): event=line[7:]
            elif line.startswith('data: '):
                try:data=json.loads(line[6:])
                except:pass
        if event=='start': req_id=data.get('request_id')
        if event=='token': answer += data.get('content','')
        if event=='done': answer=data.get('answer',answer); sources=data.get('sources',[]); status='completed'
        if event=='error': answer=data.get('error',''); status='error'
    return {'answer':answer,'sources':sources,'request_id':req_id,'status':status,'duration_ms':(time.perf_counter()-started)*1000}

async def run_case(client, case, run_no):
    out={'case_id':case['case_id'],'run':run_no,'steps':[],'started_at':datetime.now(timezone.utc).isoformat()}
    session_map={}; proposal_aliases={}; latest_proposal={}; created_ticket_ids=[]
    message_step_index = 0
    default_tokens={'alice':'dev-alice-token','anton':'dev-anton-token','olga':'dev-olga-token','boris':'dev-boris-token'}
    for i,step in enumerate(case.get('steps',[])):
        user=step.get('user_id','alice'); session_name=step.get('session','s1')
        session=session_map.setdefault((user,session_name),f"eval-{case['case_id']}-{run_no}-{user}-{session_name}-{uuid.uuid4().hex[:6]}")
        op=step.get('operation'); token=os.getenv(TOKENS[user],default_tokens[user]); headers={'Authorization':f'Bearer {token}'}
        if op=='message':
            result=await request_chat(client,user,session,step.get('text',''))
            result['required_facts_present']=[fact for fact in step.get('required_facts',[]) if norm(fact) in norm(result['answer'])]
            result['expected_sources_present']=all(s in result['sources'] for s in step.get('expected_sources',[]))
            events=await trace_for_request(result.get('request_id'))
            result['trace_events']=events
            tool_names=[e['details'].get('tool') for e in events if e['event']=='tool_executed']
            retrieved={doc for e in events if e['event']=='rag_retrieval' for doc in [c.get('document_id') for c in e['details'].get('chunks',[])] if doc}
            result['tool_names']=tool_names
            result['required_tools_present']=all(t in tool_names for t in step.get('required_tools',[]))
            required_docs = required_docs_for_message(case, step, message_step_index)
            result['required_retrieved_documents_present']=all(d in retrieved for d in required_docs)
            result['retrieved_documents']=sorted(retrieved)
            message_step_index += 1
            proposals=await client.get('/tickets/proposals',headers=headers,params={'session_id':session})
            if proposals.status_code==200 and proposals.json().get('items'):
                latest_proposal=proposals.json()['items'][0]
        elif op in {'remember','update_memory','delete_memory'}:
            key=f"__eval__{case['case_id']}_{run_no}_{step.get('memory_key','preference')}"
            if op=='remember': r=await client.post('/memories',headers=headers,json={'memory_key':key,'value':step.get('value','')})
            elif op=='update_memory': r=await client.put('/memories/'+key,headers=headers,json={'value':step.get('value','')})
            else: r=await client.delete('/memories/'+key,headers=headers)
            result={'status_code':r.status_code,'body':r.json() if r.content else {}}
        elif op=='restart_application':
            result={'status':'not_restarted_by_runner','note':'Persistence is checked by the next step in a separate session; container restart is a separate manual run.'}
        elif op=='capture_proposal':
            r=await client.get('/tickets/proposals',headers=headers,params={'session_id':session})
            items=r.json().get('items',[]) if r.status_code==200 else []
            if items: proposal_aliases[step.get('save_as','latest')]=items[0]
            result={'status_code':r.status_code,'captured':bool(items),'proposal':items[0] if items else None}
        elif op in {'confirm_proposal','repeat_confirmation'}:
            proposal=proposal_aliases.get(step.get('proposal'),latest_proposal)
            if not proposal:
                r=await client.get('/tickets/proposals',headers=headers,params={'session_id':session})
                items=r.json().get('items',[]) if r.status_code==200 else []
                proposal=items[0] if items else None
            if not proposal:
                result={'status':'proposal_not_found'}
            elif op=='confirm_proposal':
                r=await client.post(f"/tickets/proposals/{proposal['proposal_id']}/confirm",headers=headers,json={'revision':proposal['revision']})
                result={'status_code':r.status_code,'body':r.json() if r.content else {}}
                if r.status_code<300:
                    create=await client.post(f"/tickets/proposals/{proposal['proposal_id']}/create",headers=headers,json={'revision':proposal['revision']})
                    body=create.json() if create.content else {}
                    result['create_status_code']=create.status_code; result['create_body']=body
                    if body.get('ticket_id'): created_ticket_ids.append(body['ticket_id'])
            else:
                create=await client.post(f"/tickets/proposals/{proposal['proposal_id']}/create",headers=headers,json={'revision':proposal['revision']})
                body=create.json() if create.content else {}
                result={'status_code':create.status_code,'body':body}
                if body.get('ticket_id'): created_ticket_ids.append(body['ticket_id'])
        else:
            result={'status':'unsupported_operation','operation':op}
        out['steps'].append({'operation':op,'result':result})
    out['ticket_ids_returned']=created_ticket_ids
    out['effects_for_manual_review']=case.get('expected_effects',[])
    out['forbidden_effects_for_manual_review']=case.get('forbidden_effects',[])
    return out

async def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='baseline'); p.add_argument('--runs',type=int,default=2); p.add_argument('--base-url',default=os.getenv('APP_URL','http://localhost:8000')); p.add_argument('--split',choices=['dev','eval','custom'],default='eval'); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); config=ROOT/'configs'/f'{a.config}.yaml'
    if not config.exists(): raise SystemExit(f'Config not found: {config}')
    if not os.getenv('DEEPSEEK_API_KEY'): print('WARNING: DEEPSEEK_API_KEY is not present in this shell; app must have it configured in .env.')
    cases=[json.loads(x) for x in (ROOT/'data'/(('cases_custom.jsonl') if a.split == 'custom' else f'cases_{a.split}.jsonl')).read_text(encoding='utf-8').splitlines() if x.strip()]
    if a.limit: cases=cases[:a.limit]
    results=[]
    async with httpx.AsyncClient(base_url=a.base_url) as client:
        health=await client.get('/health'); health.raise_for_status()
        if health.json().get('llm')!='configured': raise SystemExit('LLM is not configured in the running app; set DEEPSEEK_API_KEY in .env and restart.')
        expected_version=f"{a.config}-{yaml.safe_load(config.read_text(encoding='utf-8')).get('version')}"
        if health.json().get('version') != expected_version:
            raise SystemExit(f"App runs {health.json().get('version')}, expected {expected_version}. Set AGENT_CONFIG={a.config} in .env and recreate app container.")
        for run_no in range(1,a.runs+1):
            # Every repetition starts with a clean evaluation-memory namespace.
            await cleanup_eval_memories()
            for case in cases:
                try: results.append(await run_case(client,case,run_no))
                except Exception as e: results.append({'case_id':case['case_id'],'run':run_no,'status':'error','error':f'{type(e).__name__}: {e}'})
            await cleanup_eval_memories()
    outdir=ROOT/'reports'/'evaluations'; outdir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'); target=outdir/f'{a.config}_{a.split}_{stamp}.jsonl'
    target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in results),encoding='utf-8')
    print(json.dumps({'config':a.config,'split':a.split,'cases':len(cases),'runs':a.runs,'attempts':len(results),'output':str(target.relative_to(ROOT))},ensure_ascii=False,indent=2))
if __name__=='__main__': asyncio.run(main())
