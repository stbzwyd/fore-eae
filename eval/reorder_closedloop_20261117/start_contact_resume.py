from reorder_common import *
import subprocess
with (W/'CONTACT_RESUME.log').open('a') as log:
 p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'resume_after_contact_check.py')],cwd=E,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('CONTACT_RESUME',p.pid)
