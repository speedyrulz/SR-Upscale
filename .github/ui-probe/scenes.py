"""UI probe: the file format in the main window."""
from probe import *
PICS = []  # filled by probe.py: 0 to 2 are pictures, 3 to 6 are clips of the video stand-in
DARK = 'theme = dark\n'
IN = lambda *n: [PICS[i] for i in n]


def saved_format(): return [l.strip() for l in open(INI, encoding='utf-8') if l.startswith(('output_format', 'jpeg_quality'))]


def chosen(a, aid='FileFormatCombo'):
    c = a.find(aid, 1)
    if not c: return 'no such box'
    s = c.GetPattern(ua.PatternId.SelectionPattern)
    return [x.Name for x in s.GetSelection()] if s else c.Name


def results():
    d = os.path.dirname(PICS[0]); out = {}
    for f in sorted(os.listdir(d)):
        if '_' in f:
            p = os.path.join(d, f); out[f] = (os.path.getsize(p), Image.open(p).format, Image.open(p).size); os.remove(p)
    return out


def pick(a, aid, downs):  # with the keyboard, from the top of the list
    a.find(aid).SetFocus(); a.key('{Home}'); [a.key('{Down}', .2) for _ in range(downs)]; time.sleep(.5)


def ended(a):  # says how, when it did
    if a.alive(): return False
    log('  ENDED BY ITSELF, exit code', hex((a.p.poll() or 0) & 0xffffffff), 'crash log:')
    f = os.path.join(REL, 'SRUpscale.log')
    if os.path.exists(f): log(open(f, encoding='utf-8', errors='replace').read()[-3000:])
    time.sleep(3)
    log(subprocess.run(['powershell', '-c', "Get-WinEvent -FilterHashtable @{LogName='Application';Level=2} -MaxEvents 2 | % Message"], capture_output=True, text=True).stdout[-2500:])
    return True


def during(name, f, before, change, press, where='rented', files=None, env=None):
    rented = where == 'rented'
    a = App(name, DARK + f'advanced = {before}\noutput_format = {f}\njpeg_quality = 60\n' + ('upscale_on = rented_gpu\n' if rented else ''), files or IN(0, 1),
            env=env if rented else {'SRUP_REMOTE_BACKEND': '', 'STANDIN_MS': '3000'}, wait=8)
    a.click('UpscaleButton', 6 if rented else 1.5)
    if rented: a.click_name('Start the test', 2)
    log('at the change:', a.rows())
    if change and a.find('FileFormatCombo', 1): pick(a, 'FileFormatCombo', 0 if f == 'jpeg' else 1)
    if press: a.click('AdvancedButton')
    t = time.time()
    while time.time() < t + 24 and a.alive():
        if a.n < 8: a.shot(f'after-{time.time() - t:.0f}s')
        time.sleep(2)
    if ended(a): log(f'  {time.time() - t:.0f} s after the change'); log(results()); return
    log(f, 'at the start, advanced', before, ':', a.text('RunStatusText'), a.rows(), results(), '| after it:', chosen(a), saved_format()); a.close()
    log('  advanced in the file:', [l for l in open(INI, encoding='utf-8') if l.startswith(('advanced', 'suffix'))])


def rainbow():  # a picture that nothing takes for black-and-white
    d = os.path.dirname(PICS[0]); p = os.path.join(d, 'colors.png')
    im = Image.merge('HSV', (Image.linear_gradient('L').resize((320, 240)), Image.new('L', (320, 240), 220), Image.linear_gradient('L').rotate(90).resize((320, 240)).point(lambda v: 90 + v // 2)))
    im.convert('RGB').save(p); return [p]


@scene
def neither(): during('neither', 'jpeg', 'true', False, False)
@scene
def press_off(): during('press-off', 'jpeg', 'true', False, True)
@scene
def press_on(): during('press-on', 'jpeg', 'false', False, True)
@scene
def format_only(): during('format-only', 'jpeg', 'true', True, False)
@scene
def both_off(): during('both-off', 'jpeg', 'true', True, True)
@scene
def both_on(): during('both-on', 'jpeg', 'false', True, True)
@scene
def png_off(): during('png-off', 'png', 'true', True, True)
@scene
def png_on(): during('png-on', 'png', 'false', True, True)
@scene
def here_off(): during('here-off', 'png', 'true', False, True, 'here')
@scene
def here_on(): during('here-on', 'png', 'false', False, True, 'here')
@scene
def colors(): during('colors', 'png', 'true', False, False, files=rainbow())
@scene
def colors_real_skin(): during('colors-real-skin', 'png', 'true', False, False, files=rainbow(), env={'STANDIN_SKIN': '1'})
