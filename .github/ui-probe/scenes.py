"""UI probe: Passes."""
import glob
from probe import *
from PIL import Image
PICS = []
BASE = 'theme = dark\nstills_open = true\nrebuild_small_faces = false\nskin_tones = off\nscale = 2\n'
LOCAL = {'SRUP_REMOTE_BACKEND': ''}
IN = lambda *n: [PICS[i] for i in n]


def results():
    for f in sorted(glob.glob(os.path.join(OUT, 'in', '*_upscaled*'))):
        im = Image.open(f); t = str(im.info); i = t.find('"passes"')
        log('  RESULT', os.path.basename(f), im.size, '| record:', t[i:i + 50] if i >= 0 else 'no passes'); im.close(); os.remove(f)


def state(a, tag):
    log(f'  {tag}: status "{a.text("RunStatusText")}" | sizes "{a.text("ViewerSizeText")}" | rows {a.rows()}')


def until(a, seconds):
    last = None; end = time.time() + seconds
    while time.time() < end:
        t = (a.text('RunStatusText'), tuple(a.rows()))
        if t != last: log('   ', t); last = t
        if t[0] and ('Done' in t[0] or 'finished' in t[0] or 'upscaled' in t[0].lower()): break
        time.sleep(.2)


@scene
def pane():
    a = App('pane', BASE, IN(0), env=LOCAL, wait=8)
    if not a.show('PassesSlider'): return log('  no Passes here'), a.close()
    on = lambda n: a.find(n).IsEnabled
    a.shot('one'); state(a, '1 pass'); log('  toggle on:', on('PassesResizeSwitch'))
    s = a.find('PassesSlider'); s.SetFocus()
    for i in range(5): a.key('{Right}', .8); state(a, f'right {i + 1}')
    log('  toggle on:', on('PassesResizeSwitch')); a.shot('five')
    a.click('PassesResizeSwitch', 1); state(a, 'resize between'); a.shot('resize')
    a.click('Scale16Button', 1); state(a, '16x'); log('  slider on:', on('PassesSlider')); a.shot('16x')
    a.click('Scale2Button', 1); state(a, '2x again'); log('  slider on:', on('PassesSlider')); a.close()
    log('  ini:', [l.strip() for l in open(INI, encoding='utf-8') if l.startswith('passes')])


@scene
def runs():
    for extra in ('', 'passes = 3\n', 'passes = 3\npasses_resize = true\n', 'passes = 2\ncolor_fix = adain\n', 'passes = 2\ncolor_fix = wavelet\n'):
        a = App('run' + str(len(extra)), BASE + extra, IN(0, 1), env=dict(LOCAL, STANDIN_MS='900'), wait=8)
        a.click('UpscaleButton', .3); until(a, 40); time.sleep(2); state(a, 'end'); a.shot('done'); results(); a.close()


@scene
def cancel():
    a = App('cancel', BASE + 'passes = 4\n', IN(0), env=dict(LOCAL, STANDIN_MS='1500'), wait=8)
    a.click('UpscaleButton', 2.2); state(a, 'under way'); a.shot('pass')
    a.click('UpscaleButton', .1); a.click('UpscaleButton', .5); state(a, 'cancelled and started again'); until(a, 60); time.sleep(2); state(a, 'end'); results()
    a.click('UpscaleButton', 2); a.click('UpscaleButton', 2); state(a, 'cancelled'); results(); a.close()


@scene
def refused():
    a = App('large', BASE.replace('scale = 2', 'scale = 4') + 'passes = 5\n', IN(0), env=LOCAL, wait=8)
    a.click('UpscaleButton', 3); state(a, 'too large'); a.shot('large'); a.dump('MessageBar'); a.close()
    a = App('rented', BASE + 'passes = 2\nupscale_on = rented_gpu\n', IN(0), wait=8)
    a.click('UpscaleButton', 3); a.shot('rented'); a.dump('MessageBar'); a.close()
