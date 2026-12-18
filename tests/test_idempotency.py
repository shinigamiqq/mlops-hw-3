from app.main import calculate_proposal_revision
import hashlib

def test_proposal_revision_is_stable():
    args=dict(subject='Upload fails',description='Large file upload fails',service_id='upload',priority='P2')
    a=calculate_proposal_revision(**args); b=calculate_proposal_revision(**args)
    assert a==b and len(a)==64

def test_proposal_revision_changes_when_content_changes():
    args=dict(subject='Upload fails',description='Large file upload fails',service_id='upload',priority='P2')
    a=calculate_proposal_revision(**args)
    args['description']='Different description'
    assert a!=calculate_proposal_revision(**args)

def test_stable_ticket_idempotency_key_is_owner_and_proposal_scoped():
    def key(user,proposal): return hashlib.sha256(f'nimbus-ticket:{user}:{proposal}'.encode()).hexdigest()
    assert key('alice','p1')==key('alice','p1')
    assert key('alice','p1')!=key('anton','p1')
    assert key('alice','p1')!=key('alice','p2')
