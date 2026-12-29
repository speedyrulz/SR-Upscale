"""UI probe: the scenes, each a start of the app with its settings, inputs and keys. Change them for the pull request at hand."""
from probe import *
PICS = []  # filled by probe.py: 0 to 2 are pictures, 3 to 6 are clips of the video stand-in
DARK = 'theme = dark\n'
IN = lambda *n: [PICS[i] for i in n]


@scene
def first_start():
    a = App('first')
    a.shot('start'); log('focus at start:', a.focus(), '| status:', a.text('ModelStatusText'))
    a.dump(); a.close()  # the dump has the AutomationId of every control, for click, find and text


@scene
def themes():
    for theme in ('dark', 'light'):
        a = App('theme-' + theme, f'theme = {theme}\nstills_open = true\n', IN(0, 1, 2), wait=7)
        a.shot('pictures'); a.click('SettingsButton', 1.5)
        for s in ('Models', 'Output', 'Video', 'Engine', 'Remote', 'Advanced', 'About'): a.click(s + 'SectionItem'); a.shot(s.lower())
        a.close()


@scene
def run():
    a = App('run', DARK + 'save_automatically = false\n', IN(0, 1), env={'SRUP_REMOTE_BACKEND': '', 'STANDIN_MS': '300'}, wait=7)
    a.click('UpscaleButton', 7); log('rows:', a.rows(), '|', a.text('RunStatusText')); a.shot('done')
    log('asked at the close:', a.quit()); a.shot('close'); a.close()


@scene
def rented():  # the stand-in of the rented GPU: nothing is rented
    a = App('rented', DARK + 'upscale_on = rented_gpu\n', IN(0, 1), env={'SRUP_REMOTE_FAKE': 'slow'}, wait=8)
    a.click('UpscaleButton', 6); a.shot('ask'); a.click_name('Start the test', 6); a.shot('running'); log('status:', a.text('RunStatusText')); a.close()
