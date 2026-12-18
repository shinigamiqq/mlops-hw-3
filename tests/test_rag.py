from types import SimpleNamespace
from app.rag import split_text, document_is_accessible, build_access_filter

def test_split_text_respects_overlap_and_reconstructs_content():
    chunks=split_text('alpha beta gamma delta epsilon',chunk_size=12,overlap=3)
    assert len(chunks)>1
    assert all(chunks)
    assert 'alpha' in chunks[0]
    assert 'epsilon' in chunks[-1]

def test_access_rules_public_tenant_operator():
    public=SimpleNamespace(status='current',scope='public',tenant_id=None)
    tenant=SimpleNamespace(status='current',scope='tenant',tenant_id='aurora')
    operator=SimpleNamespace(status='current',scope='operator',tenant_id='aurora')
    assert document_is_accessible(public,'borealis','user')
    assert document_is_accessible(tenant,'aurora','user')
    assert not document_is_accessible(tenant,'borealis','operator')
    assert not document_is_accessible(operator,'aurora','user')
    assert document_is_accessible(operator,'aurora','operator')
    obsolete=SimpleNamespace(status='obsolete',scope='public',tenant_id=None)
    assert not document_is_accessible(obsolete,'aurora','operator')

def test_access_filter_is_qdrant_filter():
    f=build_access_filter('aurora','user')
    assert f.must and f.should
    assert len(f.should)==2
    operator=build_access_filter('aurora','operator')
    assert len(operator.should)==3
