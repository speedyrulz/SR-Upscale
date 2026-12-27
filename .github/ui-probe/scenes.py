from probe import *
PICS = []


@scene
def first_start():
    a = App('first')
    a.shot('start'); log('focus at start:', a.focus())
    log('status:', a.text('ModelStatusText'), '|', a.text('RunStatusText'))
    a.tabs(45)
    a.shot('after-tabs')
    a.dump()
    a.close()


@scene
def themes():
    for theme in ('dark', 'light'):
        a = App('theme-' + theme, f'theme = {theme}\n', PICS[:3], wait=7)
        a.shot('pictures')
        a.click('UpscaleButton', 2); a.shot('upscale-no-gpu')
        log('message/status:', a.text('RunStatusText'), '|', a.text('ModelStatusText'))
        a.close()


@scene
def settings_pages():
    a = App('settings', 'theme = dark\n')
    a.click('SettingsButton', 1.5); log('focus in Settings:', a.focus())
    a.shot('models'); a.tabs(14)
    for s in ('Output', 'Video', 'Engine', 'Remote', 'Advanced', 'About'):
        a.click(s + 'SectionItem'); a.shot(s.lower())
    a.key('{Esc}', 1); log('focus after Settings:', a.focus())
    # Enter in a box
    a.click('SettingsButton', 1.5); a.click('RemoteSectionItem'); a.click('RemoteKeyBox'); a.key('abcdef'); a.key('{Enter}', 1)
    a.shot('enter-in-key-box'); log('dialog still open after Enter in the key box:', bool(a.find('RemoteKeyBox', 1)))
    a.close()


@scene
def keyboard():
    a = App('keys', 'theme = dark\n', PICS[:3], wait=7)
    log('queue:', a.text('QueueSummaryText'))
    a.click('SharpenValueBox'); a.key('{Ctrl}a'); a.key('0{.}5'); a.key('{Ctrl}z'); a.shot('ctrl-z-in-box'); log('box focus:', a.focus())
    a.click('QueueList'); log('focus list:', a.focus())
    a.key('{Down}'); a.key('{Delete}', 1); log('after Delete:', a.text('QueueSummaryText'), '| focus', a.focus())
    a.key('{Delete}', 1); log('after Delete 2:', a.text('QueueSummaryText'), '| focus', a.focus())
    a.key('{Shift}{F10}', 1); a.shot('queue-menu'); a.key('{Esc}')
    a.click('ViewerPanel'); a.key('{Left}'); a.key('{Add}'); a.key('1'); a.shot('viewer-keys'); log('focus viewer:', a.focus(), a.text('ZoomText'))
    a.close()


@scene
def rented():
    a = App('rented', 'theme = dark\nupscale_on = rented_gpu\n', PICS[:2], wait=8)
    a.shot('before'); a.click('UpscaleButton', 5); a.shot('ask'); log('focus in the rent dialog:', a.focus()); a.dump(depth=12) if False else None
    a.tabs(6)
    if a.click_name('Start the test', 4): a.shot('running'); log('status:', a.text('RunStatusText'))
    for i in range(6):
        time.sleep(4); log('status:', a.text('RunStatusText'))
    a.shot('later'); a.close()


@scene
def video():
    a = App('video', 'theme = dark\n', PICS[3:], wait=6)
    a.shot('open'); a.click('UpscaleButton', 3); a.shot('running'); log('status:', a.text('RunStatusText')); a.close()
