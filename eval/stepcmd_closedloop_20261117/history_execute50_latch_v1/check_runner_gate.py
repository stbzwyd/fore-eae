from runner_gate import paired_gate
assert paired_gate([True]*50,[True]*50)['status']=='PASS'
a=[True]*25+[False]*25;b=[False]*10+[True]*15+[True]*10+[False]*15
r=paired_gate(a,b);assert r['status']=='PASS' and r['agreement']==.6 and r['delta_pp']==0
assert paired_gate([False]*50,[True]*50)['status']=='FAIL'
assert paired_gate([True]*50,[False]*50)['status']=='FAIL'
try:paired_gate([True]*49,[True]*49)
except ValueError:pass
else:raise AssertionError('Incomplete panel accepted')
print('PASS: unchanged, balanced flips, positive/negative systematic shift, incomplete panel')
