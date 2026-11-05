"""Exercise native chunk transfer and real-terminal publication without network/GPU."""
from pathlib import Path
import io,json,sys,tempfile,types,importlib.util
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import a100_handoff as m
with tempfile.TemporaryDirectory(dir=HERE/'a100_handoff_runtime') as d:
    base=Path(d);m.ROOT=base/'source';m.SHARED=base/'shared'
    m.WORK=m.ROOT/'training/runtime_a100';m.HANDOFF=m.ROOT/'handoff'
    m.REMOTE_WORK=m.SHARED/'training/small_pilots_20261105/runtime_h20';m.REMOTE_HANDOFF=m.REMOTE_WORK/'a100_handoff'
    m.SOURCE=m.ROOT/'checkpoints/pi05_aloha_full_base'/m.NAME/'4000'
    (m.SOURCE/'params').mkdir(parents=True);(m.SOURCE/'assets').mkdir()
    (m.SOURCE/'_CHECKPOINT_METADATA').write_text('{}')
    (m.SOURCE/'params/_METADATA').write_text('{}')
    (m.SOURCE/'params/data').write_bytes(b'physical-action-parameters'*23)
    (m.SOURCE/'assets/norm_stats.json').write_text('{"mean":0}')
    value=dict(status='COMPLETE',arm='p',source_host='a100-3',source_terminal={'status':'COMPLETE','actual_steps':4000},source_checkpoint=str(m.SOURCE),checkpoint_ready=False)
    m.atomic(m.REMOTE_WORK/'external_assignments/p.json',dict(status='ASSIGNED_EXTERNAL',assigned_host='a100-3'))
    m.publish_result(value)
    assert m.read(m.REMOTE_WORK/'arms/p/TERMINAL.json')['status']=='COMPLETE'
    assert not (m.REMOTE_WORK/'eval_requests/p.json').exists()
    def fake_remote(request,data=None):
        previous=(m.transport.ROOT,m.transport.HERE,m.transport.remote,m.transport.register,sys.stdin)
        try:
            m.configure(True)
            sys.stdin=types.SimpleNamespace(buffer=io.BytesIO(data or b''))
            return m.transport.receive(request)
        finally:
            m.transport.ROOT,m.transport.HERE,m.transport.remote,m.transport.register,sys.stdin=previous
    m.remote=fake_remote;m.configure()
    result=m.transport.transfer('p',dict(checkpoint=str(m.SOURCE)))
    cp=Path(result['checkpoint'])
    assert cp.is_relative_to(m.SHARED) and (cp/'params/data').read_bytes()==(m.SOURCE/'params/data').read_bytes()
    assert (cp/'assets/norm_stats.json').read_bytes()==(m.SOURCE/'assets/norm_stats.json').read_bytes()
    assert m.read(m.REMOTE_WORK/'external_results/p.json')['checkpoint_ready'] is True
    assert m.read(m.REMOTE_WORK/'eval_requests/p.json')['checkpoint']==str(cp)
    m.publish_result(value)
    assert m.read(m.REMOTE_WORK/'external_results/p.json')['checkpoint_ready'] is True
    resumed=m.transport.transfer('p',dict(checkpoint=str(m.SOURCE)))
    assert resumed['checkpoint']==str(cp)
    assert m.transport.CHUNK==256*1024**2
proof={'status':'PASS','checks':['actual completion publishes before checkpoint and does not fabricate eval','inherited 256MiB SHA transport copies params/assets to physical shared destination','verified promotion publishes checkpoint-ready and EVAL_READY','reconnect preserves verified checkpoint and resumes idempotently'],'gpu_started':False,'network_calls':0}
(HERE/'A100_HANDOFF_CPU_CHECK.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
