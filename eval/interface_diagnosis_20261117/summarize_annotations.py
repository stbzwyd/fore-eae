from diag_common import *
from collections import Counter
CATEGORIES=['wrong_object','arm_conflict','later_sequence_error','correct_target_execution_error','no_progress','unknown']
def main():
 cases=read(W/'CASES.json')['cases'];groups={};invalid=[]
 for c in cases:
  a=read(W/'annotations'/f"{c['id']}.json");key=c['task']+'/'+c['direction'];s=groups.setdefault(key,Counter(total=0,reviewed=0,unreviewed=0));s['total']+=1
  if a['status']!='REVIEWED':s['unreviewed']+=1;continue
  if a['category'] not in CATEGORIES or not a.get('evidence'):
   invalid.append(c['id']);continue
  s['reviewed']+=1;s[a['category']]+=1
 atomic(W/'ANNOTATION_REPORT.json',dict(utc=now(),complete=all(x['reviewed']==x['total'] for x in groups.values()) and not invalid,groups=groups,invalid=invalid,rule='All discordances; provisional/unreviewed excluded from cause percentages; unknown retained'))
if __name__=='__main__':main()
