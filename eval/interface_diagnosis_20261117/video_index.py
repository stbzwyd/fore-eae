"""CPU-only overview images for every discordant pair; never infer semantics from joints."""
from diag_common import *
import argparse,concurrent.futures,hashlib,html,io,subprocess,traceback
from PIL import Image,ImageDraw
FF=E.parents[2]/'benchmarks/envs/robotwin-sim/bin/ffmpeg'
INDICES=[0,25,50,75,100,150,200,250,300,400,600,800]
def one(case):
 target=W/'contact_sheets'/f"{case['id']}.jpg"; target.parent.mkdir(exist_ok=True)
 if target.exists() and (target.with_suffix('.v2')).exists():return
 order=['expanded_plain','expanded_bn']
 if int(hashlib.sha256(case['id'].encode()).hexdigest(),16)%2:order.reverse()
 canvas=Image.new('RGB',(6*224,4*190),(235,235,235));draw=ImageDraw.Draw(canvas)
 for side,model in enumerate(order):
  src=case['sources'][model];video=Path(src['video'])
  if not video.is_file():raise FileNotFoundError(str(video))
  filt='select='+ '+'.join(f'eq(n\\,{i})' for i in INDICES)+',scale=224:168'
  raw=subprocess.run([str(FF),'-v','error','-threads','1','-i',str(video),'-vf',filt,'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],capture_output=True,timeout=180,check=True).stdout
  # Video includes the initial observation followed by policy actions; no temporal rescaling of shorter videos.
  frame_bytes=224*168*3; count=len(raw)//frame_bytes
  meta=json.loads(subprocess.run([str(FF.with_name('ffprobe')),'-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','json',str(video)],capture_output=True,text=True,check=True).stdout)
  frame_count=int(meta['streams'][0]['nb_frames']); slots=[i for i in INDICES if i<frame_count]
  if count!=len(slots):raise ValueError(f"frame count mismatch {case['id']} {model}: {count} vs {len(slots)}")
  for k,idx in enumerate(INDICES):
   x=(k%6)*224;y=(side*2+k//6)*190;draw.text((x+4,y+2),f"{'A' if side==0 else 'B'} video-frame {idx}",fill='black')
   if idx in slots:
    n=slots.index(idx);im=Image.frombytes('RGB',(224,168),raw[n*frame_bytes:(n+1)*frame_bytes]);canvas.paste(im,(x,y+21))
   else:draw.text((x+4,y+70),'ROLLOUT ENDED',fill='black')
 canvas.save(target,quality=88);target.with_suffix('.v2').write_text('Actual video-frame indexing; action offset may differ by recorder')
 atomic(W/'contact_sheets'/f"{case['id']}.key.json",dict(order=order,action_indices=INDICES,display_fps=10,source=case['sources'],semantic_labels_inferred=False))
def main():
 cases=read(W/'CASES.json')['cases'];errors=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  fs={pool.submit(one,c):c for c in cases}
  for k,f in enumerate(concurrent.futures.as_completed(fs),1):
   try:f.result()
   except Exception:errors.append(dict(id=fs[f]['id'],error=traceback.format_exc()))
   atomic(W/'VIDEO_PROGRESS.json',dict(utc=now(),done=k,total=len(cases),errors=errors,semantically_reviewed=0))
 lines=['# First-divergence review index','','All 235 discordances, both winner directions. A/B mapping is stored separately. Thumbnails are an overview only: use full videos to localize the first semantic error. Uncertain/occluded cases remain UNKNOWN.','']
 for c in cases:lines.append(f"- {c['id']}: [overview](contact_sheets/{c['id']}.jpg), [plain video]({c['sources']['expanded_plain']['video']}), [bn video]({c['sources']['expanded_bn']['video']})")
 (W/'VIDEO_INDEX.md').write_text('\n'.join(lines)+'\n')
 atomic(W/'VIDEO_COMPLETE.json',dict(utc=now(),generated=len(cases)-len(errors),expected=len(cases),errors=errors,classification_complete=False))
if __name__=='__main__':main()
