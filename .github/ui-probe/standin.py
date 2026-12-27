"""TEMPORARY (UI audit): the linker's list of exports for standin.cpp: every engine function it does not have is the real one's."""
import re, subprocess, sys
real, src, out = sys.argv[1:4]
own = set(re.findall(r'^srup_status (srup_\w+)\(', open(src).read(), re.M))
names = [l.split()[-1] for l in subprocess.check_output(['dumpbin', '/nologo', '/exports', real], text=True).splitlines() if re.search(r'\bsrup_\w+$', l)]
open(out, 'w').write('LIBRARY srupengine\nEXPORTS\n' + ''.join(f'  {n}\n' for n in names))
print(len(names), 'exports,', len(own), 'of them the stand-in\'s')
open('real.def', 'w').write('LIBRARY srupengine_real.dll\nEXPORTS\n' + ''.join(f'  {n}\n' for n in names if n not in own))
