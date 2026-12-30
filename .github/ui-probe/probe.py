"""UI probe: drives SR Upscale with the keyboard and writes screenshots and a log."""
import ctypes, json, os, shutil, struct, subprocess, sys, time, traceback

# It writes over SRUpscale.ini, puts made-up files into models, deletes the saved vast.ai key and ends every SR Upscale that runs.
if os.environ.get('GITHUB_ACTIONS') != 'true': sys.exit('probe.py runs on a GitHub runner only, never on a PC that somebody uses')

ctypes.windll.user32.SetProcessDPIAware()
import uiautomation as ua
from _ctypes import COMError
from PIL import Image, ImageDraw, ImageGrab

REL, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
ua.SetGlobalSearchTimeout(5)
EXE = os.path.join(REL, 'res', 'SRUpscale.App.exe')
INI = os.path.join(REL, 'SRUpscale.ini')
u32 = ctypes.windll.user32


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n'); LOG.flush()


# ---- made-up inputs ------------------------------------------------------------------------------------------------
def sparse_model(path, tensors, total):
    """A safetensors header with real shapes over a sparse file of `total` bytes: identified, never loaded."""
    size = {'I8': 1, 'BF16': 2, 'F32': 4, 'U8': 1}
    head, off, blobs = {}, 0, []
    for name, dtype, shape, blob in tensors:
        n = size[dtype]
        for d in shape: n *= d
        head[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [off, off + n]}
        if blob: blobs.append((off, blob))
        off += n
    # one more tensor fills the file up to its size
    js = json.dumps(head)
    pad_header = len(js) + 200
    fill = total - 8 - pad_header - off
    head['fill'] = {'dtype': 'U8', 'shape': [fill], 'data_offsets': [off, off + fill]}
    js = json.dumps(head).ljust(pad_header).encode()
    assert len(js) == pad_header
    open(path, 'wb').close()
    subprocess.run(['fsutil', 'sparse', 'setflag', path], check=True)
    with open(path, 'r+b') as f:
        f.write(struct.pack('<Q', pad_header) + js)
        for o, b in blobs:
            f.seek(8 + pad_header + o); f.write(b)
        f.truncate(total)


def make_models():
    d = os.path.join(REL, 'models'); os.makedirs(d, exist_ok=True)
    b = 'visual_transformer_blocks.0.'
    q = json.dumps({'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 256}).encode()
    t = [(b + 'self_attention.to_query.weight', 'I8', [2560, 2560], None),
         (b + 'self_attention.to_query.weight_scale', 'F32', [1], None),
         (b + 'self_attention.to_query.comfy_quant', 'U8', [len(q)], q),
         ('time_embed_table', 'BF16', [26, 64], None),
         ('visual_embeddings.in_layer.weight', 'BF16', [2560, 64], None),
         ('out_layer.out_layer.weight', 'BF16', [64, 2560], None),
         ('out_layer.modulation.out_layer.weight', 'BF16', [64, 64], None),
         (b + 'self_attention.query_norm.weight', 'BF16', [128], None),
         (b + 'feed_forward.in_layer.weight', 'I8', [10240, 2560], None),
         (b + 'visual_modulation_table', 'BF16', [26, 6 * 2560], None)]
    t += [(f'visual_transformer_blocks.{i}.x', 'BF16', [1], None) for i in range(1, 50)]
    sparse_model(os.path.join(d, 'model-int8.safetensors'), t, 4002479920)
    v = [('decoder.conv_in.weight', 'F32', [512, 16, 3, 3], None), ('encoder.conv_out.weight', 'F32', [32, 512, 3, 3], None),
         ('encoder.conv_in.weight', 'F32', [128, 3, 3, 3], None), ('decoder.mid.attn_1.q.weight', 'F32', [512, 512, 1, 1], None),
         ('encoder.down.0.block.0.conv1.weight', 'F32', [128, 128, 3, 3], None)]
    sparse_model(os.path.join(d, 'vae.safetensors'), v, 167666902)


def make_pictures():
    d = os.path.join(OUT, 'in'); os.makedirs(d, exist_ok=True)
    out = []
    for i, c in enumerate([(90, 130, 180), (180, 120, 80), (80, 150, 90)]):
        im = Image.new('RGB', (320, 240), c); g = ImageDraw.Draw(im)
        for k in range(0, 320, 20): g.line((k, 0, 320 - k, 240), fill=(255 - k // 2, 200, 90), width=2)
        g.text((20, 20), f'picture {i + 1}', fill=(255, 255, 255))
        p = os.path.join(d, f'picture {i + 1}.png'); im.save(p); out.append(p)
    for i in range(1, 5):
        p = os.path.join(d, f'clip{i}.mp4')
        open(p, 'w').write('srup-fake-video\nwidth=640\nheight=360\nrate=25\nframes=250\nspeed=8\naudio=1\nmp4_cannot_hold_audio=0\n')
        out.append(p)
    return out


def calm(ask):
    """A window that changes while it is read answers with a COM error now and then: ask again."""
    for i in range(5):
        try: return ask()
        except COMError:
            if i == 4: raise
            time.sleep(0.3)


# ---- the app -------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, name, ini='', files=(), env=None, wait=4):
        self.name, self.n = name, 0
        log(f'\n===== {name}')
        open(INI, 'w', encoding='utf-8').write('crash_log = true\n' + ini)
        subprocess.run(['cmdkey', '/delete:SRUpscale/vast.ai'], capture_output=True)  # no made-up key goes to vast.ai
        shutil.rmtree(os.path.join(os.environ['LOCALAPPDATA'], *STORE), ignore_errors=True)
        e = dict(os.environ, **{**dict(SRUP_REMOTE_BACKEND='fake', SRUP_VIDEO_BACKEND='fake'), **(env or {})})
        e = {k: v for k, v in e.items() if v}
        self.env = e
        self.p = subprocess.Popen([EXE, *files], env=e)
        self.w = ua.WindowControl(searchDepth=1, ProcessId=self.p.pid) if False else None
        end = time.time() + 40
        while time.time() < end:
            for w in ua.GetRootControl().GetChildren():
                if w.ProcessId == self.p.pid and 'SR Upscale' in w.Name: self.w = w
            if self.w: break
            time.sleep(0.5)
        if not self.w:
            log('exit code', hex((self.p.poll() or 0) & 0xffffffff), 'crash log:')
            f = os.path.join(REL, 'SRUpscale.log')
            if os.path.exists(f): log(open(f, encoding='utf-8', errors='replace').read()[-3000:])
            log(subprocess.run(['powershell', '-c', "Get-WinEvent -FilterHashtable @{LogName='Application';Level=2} -MaxEvents 2 | % Message"], capture_output=True, text=True).stdout[-2500:])
            raise RuntimeError('no window')
        self.h = self.w.NativeWindowHandle
        time.sleep(wait)
        self.front()

    def front(self):
        u32.ShowWindow(self.h, 5); u32.SetForegroundWindow(self.h); time.sleep(0.3)

    def shot(self, tag):
        self.n += 1
        r = ctypes.wintypes.RECT(); u32.GetWindowRect(self.h, ctypes.byref(r))
        f = f'{self.name}-{self.n:02d}-{tag}.png'
        ImageGrab.grab((max(r.left, 0), max(r.top, 0), r.right, r.bottom)).save(os.path.join(OUT, f))
        log('shot', f)

    def key(self, k, wait=0.35):
        ua.SendKeys(k, interval=0.02, waitTime=0.02); time.sleep(wait)

    def focus(self):
        c = ua.GetFocusedControl()
        if not c: return 'nothing'
        r = c.BoundingRectangle
        return f'{c.ControlTypeName}[{c.AutomationId}] "{c.Name}" {r.width()}x{r.height()} at {r.left},{r.top}'

    def tabs(self, count, key='{Tab}'):
        seen = []
        for i in range(count):
            self.key(key, 0.12)
            f = self.focus(); seen.append(f); log(f'  {key} {i + 1}: {f}')
            if i > 3 and f == seen[0]: break
        return seen

    def find(self, aid, timeout=3):
        c = self.w.Control(AutomationId=aid, searchDepth=40)
        return c if calm(lambda: c.Exists(timeout, 0.2)) else None

    def tip(self, aid='UpscaleButton', hover=False):
        c = self.find(aid, 1)
        if not c: return None
        said = ''
        if hover:
            r = c.BoundingRectangle; u32.SetCursorPos(r.left - 5, r.top - 5); time.sleep(.3)
            for d in range(4): u32.SetCursorPos(r.xcenter() + d, r.ycenter()); time.sleep(.3)
            time.sleep(1)
            t = [x for top in ua.GetRootControl().GetChildren() if top.ProcessId == self.p.pid for x, _ in ua.WalkControl(top, True, 12) if x.ControlTypeName == 'ToolTipControl']
            said = ' / tooltip ' + repr([x.Name for x in t]); u32.SetCursorPos(1020, 5)
        return f'"{c.Name}"{said} / {"on" if c.IsEnabled else "off"}'

    def value(self, c): return c.GetPattern(ua.PatternId.ValuePattern).Value

    def show(self, aid):
        c = self.find(aid); p = c and c.GetPattern(ua.PatternId.ScrollItemPattern)
        if p: p.ScrollIntoView(); time.sleep(.6)
        return c

    def paste(self, *files):
        subprocess.run(['powershell', '-c', 'Set-Clipboard -Path ' + ','.join(f"'{f}'" for f in files)])
        self.front(); self.click('ViewerPanel'); self.key('{Ctrl}v', 2)

    def rows(self):
        l = self.find('QueueList', 1)
        return calm(lambda: [c.Name for c in l.GetChildren() if c.ControlTypeName == 'ListItemControl']) if l else []

    def size(self, w, h): u32.MoveWindow(self.h, 0, 0, w, h, True); time.sleep(1)

    def quit(self):
        u32.PostMessageW(self.h, 0x10, 0, 0); time.sleep(1.5)
        if not self.alive(): log('  closed without a question'); return False
        try: own = self.w.GetChildren()
        except Exception: own = []
        boxes = [c for c in ua.GetRootControl().GetChildren() + own if c.ClassName == '#32770' and c.ProcessId == self.p.pid]
        for b in boxes: log('  message box:', b.Name, '|', [c.Name for c in b.GetChildren()])
        return bool(boxes)

    def text(self, aid):
        c = self.find(aid, 1)
        return c.Name if c else None

    def click(self, aid, wait=0.8):
        c = self.find(aid)
        if not c: log('  not found:', aid); return False
        c.Click(simulateMove=False, waitTime=0.05); time.sleep(wait); return True

    def click_name(self, name, wait=0.8):
        c = self.w.Control(Name=name, searchDepth=40)
        if not c.Exists(3, 0.2): log('  not found by name:', name); return False
        c.Click(simulateMove=False, waitTime=0.05); time.sleep(wait); return True

    def alive(self): return self.p.poll() is None

    def dump(self, aid=None, depth=40):
        root = self.find(aid) if aid else self.w
        if not root: return
        for c, d in ua.WalkControl(root, True, depth):
            t = c.ControlTypeName
            if c.Name or c.AutomationId: log('   ' + ' ' * d + f'{t}[{c.AutomationId}] "{c.Name}"' + ('' if c.IsEnabled else ' (off)'))

    def close(self):
        log('  alive at the end:', self.alive())
        self.p.kill(); self.p.wait(); time.sleep(1)
        if os.path.exists(INI): log('  ini theme:', [l for l in open(INI, encoding='utf-8') if l.startswith(('theme', 'upscale_on'))])


import ctypes.wintypes
STORE = ("SRUpscale", "rentals-test")
SCENES = []
def scene(f): SCENES.append(f); return f

def crashes():
    """What Windows and the app know about an end that nobody asked for."""
    f = os.path.join(REL, 'SRUpscale.log')
    if os.path.exists(f): log('SRUpscale.log:', open(f, encoding='utf-8', errors='replace').read()[-3000:])
    log(subprocess.run(['powershell', '-c', "Get-WinEvent -FilterHashtable @{LogName='Application';Level=2} -MaxEvents 3 | % Message"], capture_output=True, text=True).stdout[-3500:])
    d, cdb = os.path.join(OUT, 'dumps'), r'C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe'
    for x in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        log('dump', x, os.path.getsize(os.path.join(d, x)), 'cdb', os.path.exists(cdb))
        if os.path.exists(cdb):
            try: log(subprocess.run([cdb, '-z', os.path.join(d, x), '-y', PDB, '-c', '.ecxr;kn 60;lm m SRUp*;q'], capture_output=True, text=True, timeout=150, errors='replace').stdout[-9000:])
            except Exception as e: log('cdb', e)
        os.remove(os.path.join(d, x))


PDB = ';'.join({os.path.dirname(os.path.join(d, x)) for top in ('src', 'build', 'RELEASE') for d, _, n in os.walk(top) for x in n if x.lower().startswith('srupscale') and x.lower().endswith('.pdb')}) or '.'
if __name__ == '__main__':
    for v, t, x in (('DumpFolder', 'REG_EXPAND_SZ', os.path.join(OUT, 'dumps')), ('DumpType', 'REG_DWORD', '1'), ('DumpCount', 'REG_DWORD', '10')):
        subprocess.run(['reg', 'add', r'HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\SRUpscale.App.exe', '/v', v, '/t', t, '/d', x, '/f'])
    sys.modules['probe'] = sys.modules['__main__']
    import scenes
    ONLY = sys.argv[3:]
    subprocess.Popen([sys.executable, '-X', 'utf8', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'listen.py'), os.path.join(OUT, 'spoken.txt')])
    make_models(); scenes.PICS[:] = make_pictures()
    log('screen', ImageGrab.grab().size, 'contrast/dpi', u32.GetDpiForSystem())
    failed = []
    for f in SCENES:
        if ONLY and f.__name__ not in ONLY: continue
        try: f()
        except Exception: failed.append(f.__name__); log('FAILED', f.__name__, traceback.format_exc()); ImageGrab.grab().save(os.path.join(OUT, f'fail-{f.__name__}.png')); subprocess.run(['taskkill', '/f', '/im', 'SRUpscale.App.exe']); time.sleep(8); crashes()
    sys.exit('failed scenes: ' + ', '.join(failed) if failed else 0)
