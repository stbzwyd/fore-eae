#!/usr/bin/env python3
"""Test only the approved P3 tolerance and unchanged exact P1 predicate; no JAX import."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tests/t_pcc_b0_regression.py'
BACKUP=ROOT/'scratch/pre_b0_p3_tolerance_20261024/tests/t_pcc_b0_regression.py'
CRITERION='pc_frac==0 and max_abs_diff<=1e-6 (Claude 14:46, cross-graph ULP)'


def main():
    tree=ast.parse(SOURCE.read_text())
    definitions=[node for node in tree.body if
                 isinstance(node,ast.FunctionDef) and node.name=='p3_check' or
                 isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='P3_CRITERION' for target in node.targets)]
    namespace={};exec(compile(ast.Module(body=definitions,type_ignores=[]),str(SOURCE),'exec'),namespace)
    p3=namespace['p3_check'];checks={}
    def record(name,value):checks[name]={'passed':bool(value)}
    record('P3_at_1e6_passes',p3(1e-6,0)['passed'])
    record('P3_just_above_1e6_rejected',not p3(math.nextafter(1e-6,math.inf),0)['passed'])
    record('P3_original_1ulp_passes',p3(4.76837158203125e-7,0)['passed'])
    record('P3_nonzero_pc_frac_rejected',not p3(0,math.nextafter(0.,1.))['passed'])
    record('P3_nan_rejected',not p3(math.nan,0)['passed'])
    record('P3_inf_rejected',not p3(math.inf,0)['passed'])
    record('P3_criterion_exact',p3(0,0)['criterion']==CRITERION)
    old=ast.parse(BACKUP.read_text())
    def p1_loop(t):
        function=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        return next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='kind')
    old_loop,new_loop=p1_loop(old),p1_loop(tree)
    record('P1_loop_AST_unchanged',ast.dump(old_loop)==ast.dump(new_loop))
    assignment=next(n for n in new_loop.body if isinstance(n,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='exact' for target in n.targets))
    predicate=compile(ast.Expression(body=assignment.value),str(SOURCE),'eval')
    def exact(loss,metrics):
        return eval(predicate,{'pcc':SimpleNamespace(jnp=SimpleNamespace(array_equal=lambda a,b:a==b)),
                               'loss':loss,'baseline_loss':[1.],
                               'metrics':metrics,'baseline_metrics':{'m':[1.]}})
    record('P1_exact_values_pass',exact([1.],{'m':[1.]}))
    record('P1_one_ulp_loss_rejected',not exact([math.nextafter(1.,math.inf)],{'m':[1.]}))
    record('P1_one_ulp_metric_rejected',not exact([1.],{'m':[math.nextafter(1.,math.inf)]}))
    record('P1_changed_metric_keys_rejected',not exact([1.],{'other':[1.]}))
    result=dict(status='PASS' if all(v['passed'] for v in checks.values()) else 'FAIL',
                scope='Pure CPU scalar boundaries and original P1 AST/predicate; no real-B0 rerun or GPU',
                checks=checks,criterion=CRITERION,
                source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                               str(Path(__file__).resolve().relative_to(ROOT)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                original_runner_sha256=hashlib.sha256(BACKUP.read_bytes()).hexdigest())
    (ROOT/'tests/t_pcc_b0_tolerance_cpu_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
