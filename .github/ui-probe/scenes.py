"""UI probe: the scenes for "This PC and a rented GPU". Nothing is rented, and the engine is the stand-in."""
from probe import *
PICS = []  # filled by probe.py
DARK = 'theme = dark\n'
IN = lambda *n: [PICS[i] for i in n]
BOTH = DARK + 'upscale_on = both\n'
AFTER = os.environ.get('PROBE_APP') != 'before'


def batch(name, count, big=()):
    """A folder of its own, so that no result is there already. big: numbers of pictures that a rental does not take."""
    d = os.path.join(OUT, 'in-' + name); os.makedirs(d, exist_ok=True); out = []
    for i in range(1, count + 1):
        w, h = (8400, 8200) if i in big else (320 + 40 * i, 240 + 30 * i)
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
def run():
    a = App('run', DARK, batch('run', 3), env={'SRUP_REMOTE_BACKEND': '', 'STANDIN_MS': '900'}, wait=7)
    a.click('UpscaleButton', 1.5); follow(a, 'run', 30, (0,)); a.shot('done'); a.close(); results('run')


@scene
def rented():  # as before
    a = App('rented', DARK + 'upscale_on = rented_gpu\n', batch('rented', 3), wait=8)
    begin(a); follow(a, 'rented', 60, (1,)); a.shot('done'); a.close(); results('rented')


@scene
def rented_six():
    a = App('rentedsix', DARK + 'upscale_on = rented_gpu\n', batch('rentedsix', 6), wait=8)
    begin(a); follow(a, 'rentedsix', 60, (3,)); a.shot('done'); a.close(); results('rentedsix')


if AFTER:
    @scene
    def choice():
        a = App('choice', DARK, IN(0, 1), wait=7)
        a.shot('this-pc'); a.click('UpscaleOnCombo', 1); a.shot('list'); a.key('{End}'); a.key('{Enter}', 1); a.shot('both'); log(a.text('RunStatusText')); a.close()

    @scene
    def share():
        a = App('share', BOTH, batch('share', 12), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '2500'}, wait=9)
        a.shot('idle'); begin(a, .5); a.shot('begun'); follow(a, 'share', 150, (1, 3, 5, 8, 12)); a.shot('done'); a.close(); results('share')

    @scene
    def fast_rental():
        a = App('fast', BOTH, batch('fast', 10), env={'STANDIN_MS': '6000'}, wait=9)
        begin(a, .5); follow(a, 'fast', 120, (2, 4)); a.shot('done'); a.close(); results('fast')

    @scene
    def small():  # this PC is through before the rented GPU is there
        a = App('small', BOTH, batch('small', 3), env={'STANDIN_MS': '100'}, wait=8)
        begin(a, .3); follow(a, 'small', 60, (0,)); a.shot('done'); a.close(); results('small')

    @scene
    def stopped():
        a = App('stopped', BOTH, batch('stopped', 8), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '3000'}, wait=8)
        begin(a, 9); state(a, 'before Stop'); a.key('{Esc}', 1); state(a, 'after Esc'); a.click('UpscaleButton', 1); a.shot('stopping'); follow(a, 'stop', 60); a.shot('stopped')
        a.click('UpscaleButton', 5); a.shot('again'); a.close(); results('stopped')

    @scene
    def no_credit():  # the rental fails at once: this PC does all
        a = App('nocredit', BOTH, batch('nocredit', 5), env={'SRUP_REMOTE_FAKE': 'nocredit', 'STANDIN_MS': '1500'}, wait=8)
        begin(a, 3); a.shot('failed'); follow(a, 'nocredit', 60); a.shot('done'); a.close(); results('nocredit')

    @scene
    def fails_there():  # the second picture of the machine: this PC does it
        a = App('failsthere', BOTH, batch('failsthere', 6), env={'SRUP_REMOTE_FAKE': 'failpicture', 'STANDIN_MS': '4000'}, wait=8)
        begin(a, 1); follow(a, 'failsthere', 90); a.shot('done'); a.close(); results('failsthere')

    @scene
    def fails_here():  # the card of this PC is lost in its second picture: the rented GPU does the rest
        a = App('failshere', BOTH, batch('failshere', 8), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '2000', 'STANDIN_LOST_AFTER': '1'}, wait=8)
        begin(a, 5); a.shot('lost'); follow(a, 'failshere', 120, (2,)); a.shot('done'); a.close(); results('failshere')

    @scene
    def added():
        p = batch('added', 9)
        a = App('added', BOTH, p[:4], env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '3000'}, wait=8)
        begin(a, 4); a.paste(*p[4:]); state(a, 'pasted'); a.shot('added'); follow(a, 'added', 120); a.shot('done'); a.close(); results('added')

    @scene
    def ejected():  # the model has to load first
        a = App('ejected', BOTH, batch('ejected', 5), env={'STANDIN_MS': '1500'}, wait=8)
        a.click('EjectButton', 2); begin(a, .4); a.shot('loading'); follow(a, 'ejected', 60); a.close(); results('ejected')

    @scene
    def too_large():  # one picture that a rental does not take
        a = App('toolarge', BOTH, batch('toolarge', 6, big=(2,)), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '30'}, wait=10)
        begin(a, 1); follow(a, 'toolarge', 100, (2,)); a.shot('done'); a.close(); results('toolarge')

    @scene
    def tones():
        a = App('tones', BOTH + 'advanced = true\ntone = true\n', batch('tones', 2), wait=8)
        a.click('UpscaleButton', 3); bar(a); state(a); a.shot('refused'); a.close(); results('tones')

    @scene
    def closing():
        a = App('closing', BOTH, batch('closing', 6), env={'SRUP_REMOTE_FAKE': 'slow', 'STANDIN_MS': '3000'}, wait=8)
        begin(a, 10); u32.PostMessageW(a.h, 0x10, 0, 0); time.sleep(2); a.shot('ask-close')
        names = [c.Name for c, d in ua.WalkControl(a.w, True, 30) if c.ControlTypeName == 'ButtonControl' and c.Name]; log('  buttons:', names)
        for n in ('Destroy and close',):
            if n in names and a.click_name(n, 1): break
        for i in range(20):
            if not a.alive(): break
            log('  closing:', a.text('RunStatusText')); time.sleep(1.5)
        log('  closed by itself:', not a.alive()); a.close(); results('closing')
