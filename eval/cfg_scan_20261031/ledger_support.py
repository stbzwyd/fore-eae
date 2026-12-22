"""Append-only result ledger. CPU-only; never launches experiments or edits old rows.

append --input ENTRY.json [--dry-run]
validate
ENTRY may be an object, a list, or {"entries": [...]}. Call once for RUNNING,
then once for COMPLETE/FAILED; a correction is a new event with correction_of.
"""
import argparse,datetime as dt,fcntl,hashlib,json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LEDGER=ROOT/'docs/RESULTS_LEDGER.md'
STORE=ROOT/'validation/results_ledger_20261030'
EVENTS=STORE/'events.jsonl'
HEADER='''# FORE 全项目实验结果总账\n\n只追加，不改旧行。缺失写“未核实/未测”，不把未知或技术错误当科学负结果。\n同一评测的 RUNNING、完成、口径重算或更正分别追加；evaluation_id、机器、批次、状态和来源SHA构成幂等事件键。\nE0列依次为专家可跟随换手、结束状态换物体、grasp→push、其余可判motion、原步骤；各自保留分母。旧口径仅在明确标注的行使用。\n原任务整任务与变体联合成功分别注明；不同机器/批次/训练seed/评测noise rep不得直接合并。\n完整机器读取事件与来源SHA：[events.jsonl](../validation/results_ledger_20261030/events.jsonl)。覆盖审计另有不可变快照，后续结果由 `eval/results_ledger_20261030.py append --input ...` 追加。\n\n| 序号/事件 | evaluation_id/名称 | 状态 | seed | 数据/改动 | 训练机器/批次 | 评测机器/批次 | 评测集/n | arm | object | push | remaining motion | step | 整任务/其它指标 | 登记判定/限制 | 来源 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n'''

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def esc(value):
 if value is None:return '未核实'
 if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False,sort_keys=True)
 return str(value).replace('|','&#124;').replace('\n','<br>').replace('\r','')
def source_list(entry):
 out=[]
 for item in entry.get('sources',[]):
  item={'path':item} if isinstance(item,str) else dict(item)
  p=Path(item['path']).expanduser()
  if not p.is_absolute():p=ROOT/p
  p=p.resolve()
  if not p.is_file():raise ValueError('Source is not a file: '+str(p))
  sha=digest(p)
  if item.get('sha256') and item['sha256']!=sha:raise ValueError('Source SHA differs: '+str(p))
  item.update(path=str(p),sha256=sha,bytes=p.stat().st_size);out.append(item)
 if not out:raise ValueError('At least one real source file is required')
 return sorted(out,key=lambda x:(x['path'],x['sha256']))
def normalize(entry):
 e=dict(entry)
 for k in ['evaluation_id','name','status','eval_machine','eval_batch']:
  if not isinstance(e.get(k),str) or not e[k].strip():raise ValueError('Required non-empty field: '+k)
 e['sources']=source_list(e)
 e.setdefault('seed','未核实');e.setdefault('data_change','未核实');e.setdefault('train_machine_batch','未核实');e.setdefault('eval_set_n','未核实');e.setdefault('panels',{});e.setdefault('whole','未测/未核实');e.setdefault('verdict','待定：无独立判定记录');e.setdefault('observed_utc','未核实');e.setdefault('correction_of',None)
 key={k:e[k] for k in ['evaluation_id','eval_machine','eval_batch','status']};key['sources']=[{k:s[k] for k in ['path','sha256']} for s in e['sources']]
 e['event_key']=hashlib.sha256(canonical(key)).hexdigest()
 return e

def row(record):
 e=record['entry'];p=e['panels'];links='; '.join(f"[{Path(s['path']).name}]({s['path']})" for s in e['sources'])
 note=e['verdict']+(('；更正 '+e['correction_of']) if e.get('correction_of') else '')
 vals=[f"{record['sequence']:04d} / {e['observed_utc']}",e['evaluation_id']+' / '+e['name'],e['status'],e['seed'],e['data_change'],e['train_machine_batch'],e['eval_machine']+' / '+e['eval_batch'],e['eval_set_n'],p.get('arm','未测/未核实'),p.get('object','未测/未核实'),p.get('push','未测/未核实'),p.get('remaining','未测/未核实'),p.get('step','未测/未核实'),e['whole'],note]
 return '| '+' | '.join(esc(v) for v in vals)+' | '+links+' <!-- ledger-event:'+e['event_key']+' --> |\n'

def load_events():
 if not EVENTS.exists():return []
 records=[]
 for i,line in enumerate(EVENTS.read_text().splitlines(),1):
  try:r=json.loads(line)
  except Exception as ex:raise ValueError(f'Event log line{i} is malformed; preserve it and investigate') from ex
  if r['sequence']!=i:raise ValueError('Event sequence differs')
  copy=dict(r);claimed=copy.pop('record_sha256')
  if hashlib.sha256(canonical(copy)).hexdigest()!=claimed:raise ValueError('Event record hash differs')
  if r.get('previous_record_sha256')!=(records[-1]['record_sha256'] if records else None):raise ValueError('Event hash chain differs')
  records.append(r)
 return records

def append(entries,dry_run=False):
 normalized=[normalize(e) for e in entries]
 if dry_run:return {'status':'DRY_RUN','entries':len(normalized),'keys':[e['event_key'] for e in normalized]}
 STORE.mkdir(parents=True,exist_ok=True);LEDGER.parent.mkdir(exist_ok=True)
 with (STORE/'ledger.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);records=load_events();existing={r['entry']['event_key']:r for r in records}
  if not LEDGER.exists():
   with LEDGER.open('x') as f:f.write(HEADER);f.flush();os.fsync(f.fileno())
  text=LEDGER.read_text()
  if not text.startswith('# FORE 全项目实验结果总账\n'):raise ValueError('Refusing to append to an unrecognized existing ledger')
  # Recover only a journalled row missing after an interrupted two-file append.
  recovered=[]
  for r in records:
   marker='<!-- ledger-event:'+r['entry']['event_key']+' -->'
   if marker not in text:
    with LEDGER.open('a') as f:f.write(row(r));f.flush();os.fsync(f.fileno())
    text+=row(r);recovered.append(r['sequence'])
  appended=[];duplicates=[]
  for e in normalized:
   if e['event_key'] in existing:duplicates.append(existing[e['event_key']]['sequence']);continue
   r={'schema':1,'sequence':len(records)+1,'appended_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'previous_record_sha256':records[-1]['record_sha256'] if records else None,'entry':e}
   r['record_sha256']=hashlib.sha256(canonical(r)).hexdigest()
   with EVENTS.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
   with LEDGER.open('a') as f:f.write(row(r));f.flush();os.fsync(f.fileno())
   records.append(r);existing[e['event_key']]=r;appended.append(r['sequence'])
  return {'status':'APPENDED','appended':appended,'duplicates_skipped':duplicates,'journalled_rows_recovered':recovered,'total_events':len(records),'ledger':str(LEDGER)}

def validate():
 STORE.mkdir(parents=True,exist_ok=True)
 with (STORE/'ledger.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_SH);records=load_events();text=LEDGER.read_text() if LEDGER.exists() else ''
  missing=[r['sequence'] for r in records if '<!-- ledger-event:'+r['entry']['event_key']+' -->' not in text]
  keys=[r['entry']['event_key'] for r in records]
  if missing or len(set(keys))!=len(keys):raise ValueError('Missing Markdown rows or duplicate event keys')
  return {'status':'PASS','events':len(records),'ledger_sha256':digest(LEDGER) if LEDGER.exists() else None,'hash_chain_verified':True,'all_markdown_rows_present':True,'note':'Historical sourceSHA is recorded at append time; mutable live sources are not silently reinterpreted.'}

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True);a=sub.add_parser('append');a.add_argument('--input',required=True);a.add_argument('--dry-run',action='store_true');sub.add_parser('validate');args=p.parse_args()
 if args.mode=='validate':result=validate()
 else:
  data=json.loads(Path(args.input).read_text());entries=data if isinstance(data,list) else data.get('entries',[data]);result=append(entries,args.dry_run)
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
