"""UI probe: the scenes for "This PC and a rented GPU". Nothing is rented, and the engine is the stand-in."""
from probe import *
PICS = []  # filled by probe.py
DARK = 'theme = dark\n'
IN = lambda *n: [PICS[i] for i in n]
BOTH = DARK + 'upscale_on = both\n'
AFTER = os.environ.get('PROBE_APP') != 'before'


def batch(name, count, big=(), size=None):
    """A folder of its own, so that no result is there already. big: numbers of pictures that a rental does not take."""
    d = os.path.join(OUT, 'in-' + name); os.makedirs(d, exist_ok=True); out = []
    for i in range(1, count + 1):
        w, h = size or ((8400, 8200) if i in big else (320 + 40 * i, 240 + 30 * i))
        im = Image.new('RGB', (w, h), (40 + 15 * i % 200, 120, 200 - 12 * i)); g = ImageDraw.Draw(im)
        for k in range(0, w, 20): g.line((k, 0, w - k, h), fill=(255, 200, 90), width=2)
        g.text((20, 20), f'photo {i}', fill=(255, 255, 255))
        p = os.path.join(d, f'photo {i:02d}.png'); im.save(p); out.append(p)
    return out


def results(name):
    d = os.path.join(OUT, 'in-' + name)
    made = sorted(f for f in os.listdir(d) if not (f.startswith('photo ') and len(f) == len('photo 01.png')))
    there = [f for f in made if '_TEST' in f]
    log(f'  results: {len(made)}, of the rented GPU {len(there)}: {there}, of this PC: {[f for f in made if f not in there]}')
    shutil.rmtree(d, ignore_errors=True)


def state(a, tag=''):
    c = a.find('RunProgress', 1); t = calm(a.tip)
    try: v = round(c.GetPattern(ua.PatternId.RangeValuePattern).Value, 3) if c else None
    except Exception: v = '-'
    log(f'  {tag} {t} | {calm(lambda: a.text("RunStatusText"))!r} | bar {v}')
    log('     ', a.rows())


def bar(a):
    c = a.find('MessageBar', 1)
    if c: log('  message:', calm(lambda: [x.Name for x, d in ua.WalkControl(c, True, 8) if x.ControlTypeName == 'TextControl']))


def follow(a, tag, seconds, shots=()):
    begin, n = time.time(), 0
    while time.time() - begin < seconds:
        state(a, f'{tag} {time.time() - begin:.0f}s')
        if n in shots: a.shot(f'{tag}{n}')
        n += 1
        if '"Upscale"' in (calm(a.tip) or ''): break
        time.sleep(2)
    log(f'  {tag}: ended after {time.time() - begin:.0f} s')
    state(a, tag + ' end'); bar(a)


def begin(a, wait=1.5):
    a.click('UpscaleButton', 5); a.shot('ask')
    for c, d in ua.WalkControl(a.w, True, 30):
        if c.ControlTypeName == 'TextControl' and any(s in c.Name for s in ('This PC', 'this PC', 'About', 'about', 'rented')): log('  dialog:', c.Name)
    return a.click_name('Start the test', wait)


@scene
def first():  # the first start on a fresh runner is slow
    a = App('first', DARK, IN(0), wait=20); a.shot('start'); a.close()


@scene
def slow_line():  # the rented GPU is fast, its results take 8 s each
    a = App('slowline', BOTH, batch('slowline', 20, size=(1300, 900)), env={'SRUP_REMOTE_FAKE': 'slowline', 'STANDIN_MS': '700'}, wait=9)
    begin(a, .5); follow(a, 'slowline', 260, (4, 10, 20)); a.shot('done'); a.close(); results('slowline')


@scene
def slow_line_slow_here():  # this PC is slower than the line
    a = App('slowhere', BOTH, batch('slowhere', 12, size=(1300, 900)), env={'SRUP_REMOTE_FAKE': 'slowline', 'STANDIN_MS': '2500'}, wait=9)
    begin(a, .5); follow(a, 'slowhere', 260); a.shot('done'); a.close(); results('slowhere')


@scene
def share():
    a = App('share', BOTH, batch('share', 12), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '2500'}, wait=9)
    begin(a, .5); follow(a, 'share', 150, (3,)); a.shot('done'); a.close(); results('share')


@scene
def fast_rental():
    a = App('fast', BOTH, batch('fast', 10), env={'STANDIN_MS': '6000'}, wait=9)
    begin(a, .5); follow(a, 'fast', 120); a.shot('done'); a.close(); results('fast')


@scene
def slow_line_added():  # more come after this PC has taken all that was left
    p = batch('added', 16, size=(1300, 900))
    a = App('added', BOTH, p[:12], env={'SRUP_REMOTE_FAKE': 'slowline', 'STANDIN_MS': '700'}, wait=8)
    begin(a, 34); state(a, 'before'); a.paste(*p[12:]); state(a, 'pasted'); follow(a, 'added', 200); a.shot('done'); a.close(); results('added')


@scene
def slow_line_fails():  # one fails on the rented GPU meanwhile
    a = App('fails', BOTH, batch('fails', 12, size=(1300, 900)), env={'SRUP_REMOTE_FAKE': 'slowline,failpicture', 'STANDIN_MS': '700'}, wait=8)
    begin(a, .5); follow(a, 'fails', 200); a.shot('done'); a.close(); results('fails')
