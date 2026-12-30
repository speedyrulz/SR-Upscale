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


@scene
def start():
    for theme in ('dark', 'light'):
        a = App('start-' + theme, f'theme = {theme}\n', IN(0, 1), wait=7)
        a.shot('window'); log('format:', chosen(a)); a.click('FileFormatCombo'); a.shot('list'); a.key('{Esc}')
        a.size(900, 600); a.shot('smallest'); a.close()


@scene
def both_places():
    a = App('places', DARK, IN(0), wait=7)
    if not a.find('FileFormatCombo', 1): log('no file format in the main window'); a.close(); return
    pick(a, 'FileFormatCombo', 1); log('main window:', chosen(a), '| file:', saved_format()); a.shot('jpeg')
    a.click('SettingsButton', 1.5); a.click('OutputSectionItem'); a.show('FormatNote'); a.shot('settings')
    log('settings:', chosen(a, 'FormatCombo'), '|', a.text('FormatNote'))
    pick(a, 'FormatCombo', 2); a.key('{Esc}', 1.5); log('WebP chosen in settings, main window:', chosen(a), '| file:', saved_format()); a.shot('webp'); a.close()
    a = App('kept', DARK + 'output_format = jpeg\n', IN(0), wait=7); log('jpeg in the file, main window:', chosen(a)); a.close()


@scene
def saved_as():
    for f in ('png', 'jpeg'):
        a = App('local-' + f, DARK + f'output_format = {f}\n', IN(0, 1), env={'SRUP_REMOTE_BACKEND': '', 'STANDIN_MS': '300'}, wait=7)
        a.click('UpscaleButton', 9); log(f, 'here:', a.rows(), results()); a.close()
        a = App('rented-' + f, DARK + f'upscale_on = rented_gpu\noutput_format = {f}\n', IN(0, 1), wait=8)
        a.click('UpscaleButton', 6); a.shot('ask'); a.click_name('Start the test', 25); a.shot('done')
        log(f, 'rented:', a.text('RunStatusText'), a.rows(), results()); a.close()


@scene
def changed_meanwhile():  # a rented run keeps the format it was started with, also when Advanced is switched during it
    for f, downs in (('jpeg', 0), ('png', 1)):
        for before in ('true', 'false'):
            a = App(f'change-{f}-{before}', DARK + f'advanced = {before}\nupscale_on = rented_gpu\noutput_format = {f}\njpeg_quality = 60\n', IN(0, 1), wait=8)
            a.shot('window'); a.click('UpscaleButton', 6); a.click_name('Start the test', 2); log('at the change:', a.rows())
            pick(a, 'FileFormatCombo', downs); a.click('AdvancedButton'); log('main window:', chosen(a), '| file:', saved_format()); a.shot('changed'); time.sleep(22); a.shot('done')
            log(f, 'at the start, advanced', before, ':', a.text('RunStatusText'), a.rows(), results(), '| after it:', chosen(a), saved_format()); a.close()
            log('  advanced in the file:', [l for l in open(INI, encoding='utf-8') if l.startswith(('advanced', 'suffix'))])
