"""Adapt old returned-batch observer to D's actual source mapping in this process."""
from collections import Counter
import json,os,time
from press_half_runtime import destination

def install(allocation):
    import motion_smoke_audit as old
    def commit(trace):
        if not trace.pending:raise RuntimeError('Returned batch lacks original sampler receipt')
        epoch,indices=trace.pending.popleft();branches=Counter();sources=Counter();kinds=Counter();resolved=[]
        for index in indices:
            branch,i=destination(index,trace.base_len,trace.extra_len,allocation)
            resolved.append([branch,i]);branches['base' if branch=='standard' else 'cf']+=1
            if branch=='standard':sources['standard']+=1;continue
            frame=int(trace.extra._frames[i]);segment=trace.extra._segments[int(trace.extra._seg_of[frame])]
            sources['original_cf' if frame<73955 else 'push_pair' if frame<82800 else 'press_pair']+=1
            kinds[str(segment.get('kind','unknown'))]+=1
        row=dict(batch_index=trace.sequence,epoch=epoch,monotonic_ns=time.monotonic_ns(),time_ns=time.time_ns(),
                 indices=indices,batch_size=len(indices),branch_counts=dict(branches),source_counts=dict(sources),
                 cf_kind_counts=dict(kinds),actual_source_frame=resolved,allocation=allocation,
                 override='Native indices unchanged; source mapping follows NEW press_half_runtime.destination')
        trace.file.write(json.dumps(row,separators=(',',':'))+'\n');trace.file.flush();os.fsync(trace.file.fileno());trace.sequence+=1
    old._Trace.commit=commit
    return old.install
