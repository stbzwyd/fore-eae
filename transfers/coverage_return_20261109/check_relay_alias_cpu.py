"""Legacy relay aliases for all actual H20 training hosts; no network calls."""
import ast
import datetime as dt
import json
from pathlib import Path
import watch


def main():
    results = {}
    job = {'name':'small8_20261109_plain_s43'}
    checkpoint = str(watch.expected_checkpoint(job['name']))
    for hostname, short in watch.HOSTS.items():
        code = watch.workstation_program(job, {'source_host':hostname, 'checkpoint':checkpoint})
        tree = ast.parse(code)
        assign = next(n for n in tree.body if isinstance(n, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id=='spec' for t in n.targets))
        spec = ast.literal_eval(assign.value)
        source = spec['source'].split(':',1)
        assert source[0] == ('h20-3' if short=='h20-3' else 'h20')
        assert source[1] == checkpoint
        assert spec['destination'].startswith('a100:')
        assert "root/'copy.lock'" in code and 'LOCK_EX|fcntl.LOCK_NB' in code
        assert "'--overwrite'" not in code
        results[short] = source[0]
    value = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), status='PASS',
                 legacy_aliases=results, copy_lock_preserved=True, no_overwrite=True,
                 no_network_or_gpu_used=True)
    out = watch.E/'validation/results_20261110_0945/TRANSFER_ALIAS_CPU.json'
    out.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value))


if __name__=='__main__': main()
