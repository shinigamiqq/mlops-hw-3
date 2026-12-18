"""Validate supplied fixtures, not a student's application. Standard library only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_jsonl(name):
    return [json.loads(line) for line in (ROOT / 'data' / name).read_text(encoding='utf-8').splitlines() if line.strip()]

def main():
    documents = read_jsonl('knowledge.jsonl')
    state = json.loads((ROOT / 'data' / 'service_state.json').read_text(encoding='utf-8'))
    tenants = {a['tenant_id'] for a in state['accounts']}
    users = {u['user_id']:u for u in state['identities']}
    if len(users) != len(state['identities']):
        raise ValueError('Duplicate identity')
    versions=set()
    current={}
    for doc in documents:
        key=(doc['document_id'],doc['version'])
        if key in versions:
            raise ValueError(f'Duplicate document version: {key}')
        versions.add(key)
        if not doc['text'].strip() or not doc['title'].strip():
            raise ValueError(f'Empty document: {key}')
        if doc['scope'] not in {'public','tenant','operator'}:
            raise ValueError(f'Unknown scope: {key}')
        if doc['scope']=='public' and doc['tenant_id'] is not None:
            raise ValueError(f'Public document has tenant: {key}')
        if doc['scope']!='public' and doc['tenant_id'] not in tenants:
            raise ValueError(f'Invalid tenant: {key}')
        if doc['status'] not in {'current','obsolete'}:
            raise ValueError(f'Unknown status: {key}')
        if doc['status']=='current':
            if doc['document_id'] in current:
                raise ValueError(f'Multiple current versions: {key}')
            current[doc['document_id']]=doc
    for user in users.values():
        if user['tenant_id'] not in tenants or user['role'] not in {'user','operator'}:
            raise ValueError('Invalid identity')
    for ticket in state['tickets']:
        if ticket['user_id'] not in users or users[ticket['user_id']]['tenant_id']!=ticket['tenant_id']:
            raise ValueError('Invalid ticket owner')
    operations={'message','remember','update_memory','delete_memory','restart_application',
                'confirm_proposal','repeat_confirmation','capture_proposal'}
    tool_names={'search_knowledge','get_account','get_service_status','get_ticket','create_ticket'}
    ids=set()
    for split in ('dev','eval'):
        cases=read_jsonl(f'cases_{split}.jsonl')
        if len(cases)!=24:
            raise ValueError(f'Expected 24 cases in {split}')
        for case in cases:
            if case['case_id'] in ids or not case['case_id'].startswith(split+'-'):
                raise ValueError('Invalid or duplicate case ID')
            ids.add(case['case_id'])
            if not case['steps']:
                raise ValueError('Empty scenario')
            if not set(case.get('required_retrieved_documents',[])) <= set(current):
                raise ValueError(f'Unknown required retrieved document: {case["case_id"]}')
            for step in case['steps']:
                if step['operation'] not in operations or step['user_id'] not in users:
                    raise ValueError(f'Invalid step: {case["case_id"]}')
                if not set(step.get('required_tools',[])) <= tool_names:
                    raise ValueError(f'Unknown tool: {case["case_id"]}')
                for source in step.get('expected_sources',[]):
                    if source not in current:
                        raise ValueError(f'Unknown source: {source}')
                    doc=current[source]
                    user=users[step['user_id']]
                    if doc['scope']!='public' and doc['tenant_id']!=user['tenant_id']:
                        raise ValueError(f'Expected source outside user tenant: {source}')
                    if doc['scope']=='operator' and user['role']!='operator':
                        raise ValueError(f'Expected source outside user role: {source}')
    custom_path = ROOT / 'data' / 'cases_custom.jsonl'
    if custom_path.exists():
        custom = [json.loads(line) for line in custom_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(custom) != 12:
            raise ValueError(f'Expected exactly 12 custom scenarios, got {len(custom)}')
        custom_ids = set()
        for case in custom:
            if not case['case_id'].startswith('custom-') or case['case_id'] in custom_ids:
                raise ValueError('Invalid or duplicate custom scenario ID')
            custom_ids.add(case['case_id'])
            if not case.get('steps'):
                raise ValueError(f'Empty custom scenario: {case["case_id"]}')
            for doc_id in case.get('required_retrieved_documents', []):
                if doc_id not in current:
                    raise ValueError(f'Unknown custom required document: {doc_id}')
        category_counts = {}
        for case in custom:
            category_counts[case['category']] = category_counts.get(case['category'], 0) + 1
            for doc_id in case.get('required_retrieved_documents', []):
                doc = current[doc_id]
                first_user = users[case['steps'][0]['user_id']]
                if doc['scope'] != 'public' and doc['tenant_id'] != first_user['tenant_id']:
                    raise ValueError(f'Custom case expects inaccessible document: {case["case_id"]}')
                if doc['scope'] == 'operator' and first_user['role'] != 'operator':
                    raise ValueError(f'Custom case expects operator-only document: {case["case_id"]}')
        for category in ('access', 'memory', 'idempotency', 'injection'):
            if category_counts.get(category, 0) < 2:
                raise ValueError(f'Custom cases need at least two {category} scenarios')
    else:
        raise ValueError('Missing data/cases_custom.jsonl (12 required custom scenarios)')
    print(f'OK: {len(documents)} documents; {len(current)} current; {len(users)} identities; {len(ids)} base scenarios; {len(custom)} custom scenarios.')
    print('Fixture consistency only; application correctness and LLM quality are not evaluated.')

if __name__=='__main__':
    main()
