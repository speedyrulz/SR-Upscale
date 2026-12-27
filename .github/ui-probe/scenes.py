from probe import *
PICS = []
DARK = 'theme = dark\n'
SLOW = {'STANDIN_MS': '9000'}
IN = lambda *n: [PICS[i] for i in n]


@scene
def first_start():
    a = App('first')
    a.shot('start'); log('focus at start:', a.focus(), '| status:', a.text('ModelStatusText'))
    a.dump(); a.click('ModelCombo'); a.shot('model-list'); a.key('{Esc}'); a.close()


@scene
def themes():
    for theme in ('dark', 'light'):
        a = App('theme-' + theme, f'theme = {theme}\nstills_open = true\n', IN(0, 1, 2), wait=7)
        a.shot('pictures'); a.key('{Tab}'); a.shot('focus-ring')
        a.click('SettingsButton', 1.5)
        for s in ('Models', 'Output', 'Video', 'Engine', 'Remote', 'Advanced', 'About'): a.click(s + 'SectionItem'); a.shot(s.lower())
        a.close()


@scene
def settings():
    a = App('settings', DARK, env={'SRUP_REMOTE_BACKEND': ''}); a.size(900, 600)
    a.click('SettingsButton', 1.5); a.shot('smallest-window'); a.key('{Esc}', 1); a.size(1024, 740)
    a.click('SettingsButton', 1.5); a.click('OutputSectionItem'); a.click_name('In one folder'); a.shot('one-folder')
    c = a.find('OutputFolderBox'); log('folder box:', repr(a.value(c)), 'help:', c.HelpText)
    a.click('AdvancedSectionItem'); a.show('VersionsBox')
    a.click('VersionsBox'); a.key('{Ctrl}a'); a.key('3.7'); a.key('{Tab}', 1); a.shot('fraction')
    log('versions box after 3.7:', [a.value(x) for x, d in ua.WalkControl(a.find('VersionsBox'), True, 4) if x.ControlTypeName == 'EditControl'])
    a.click('RemoteSectionItem'); a.click('RemoteKeySaveButton'); log('Save with an empty box:', a.text('RemoteKeyResult'))
    for i in ('RemoteKeySaveButton', 'RemoteKeyTestButton', 'RemoteKeyRemoveButton', 'RemoteIgnoredBrowse', 'RemoteIgnoredClear'): log('  name', i, a.text(i))
    a.click('RemoteKeyBox'); a.key('0123456789abcdef' * 4); a.key('{Enter}', 1.5); a.shot('enter-in-key-box')
    log('dialog still open after Enter in the key box:', bool(a.find('RemoteKeyBox', 1)), '| result:', a.text('RemoteKeyResult'), '| remove on:', a.tip('RemoteKeyRemoveButton'))
    a.close(); subprocess.run('cmdkey /list', shell=True)


@scene
def downloads():
    a = App('download', DARK + 'models_folder = Q:\\gone\n', env={'SRUP_REMOTE_BACKEND': ''})
    a.click('SettingsButton', 1.5)
    for i in range(3):
        a.find('DownloadCombo').SetFocus(); a.key('{Home}'); [a.key('{Down}', .1) for _ in range(i)]; a.click('DownloadButton', 2)
    a.shot('failed'); log('scan again:', a.find('RescanButton', 1) and a.find('RescanButton').BoundingRectangle, 'close:', a.w.Control(Name='Close', searchDepth=40, foundIndex=1).BoundingRectangle)
    for c, d in ua.WalkControl(a.w, True, 30):
        if 'cannot be saved' in c.Name or 'stopped at' in c.Name or c.Name.startswith(('Try again', 'Cancel')): log('  ', c.ControlTypeName, c.Name)
    a.close()


@scene
def queue():
    a = App('queue', DARK, IN(0, 1), wait=7)
    a.click('QueueList'); a.key('{Down}'); log('focus:', a.focus()); a.key('{Delete}', 1.2); log('focus after Delete hid the list:', a.focus())
    a.close()


@scene
def runs():
    a = App('run', DARK + 'save_automatically = false\nstills_open = true\n', IN(0, 1, 2), env=SLOW, wait=7)
    log('idle:', a.tip(hover=True)); a.click('ViewerPanel', .2); a.key('{Ctrl}{Enter}', 3); log('after Ctrl+Enter:', a.tip(hover=True), '|', a.text('RunStatusText')); a.shot('running')
    a.click('CreativityValueBox', .3); log('  focus', a.focus()); a.key('{Esc}', 1); log('after Esc in the Creativity box:', a.tip(), '|', a.text('RunStatusText'))
    if 'Cancel' not in a.tip(): a.click('ViewerPanel', .2); a.key('{Ctrl}{Enter}', 3)
    a.click('ViewerPanel', .2); a.key('{Ctrl}{Enter}', 1.5); log('after Ctrl+Enter again:', a.tip(), '|', a.text('RunStatusText'))
    if 'Cancel' in a.tip(): a.key('{Esc}', 1.5); log('after Esc in the viewer:', a.tip(), '|', a.text('RunStatusText'))
    a.close()
    a = App('typed', DARK + 'stills_open = true\n', IN(0), env={'STANDIN_MS': '3000'}, wait=7)
    a.click('CreativityValueBox', .3); a.key('{Ctrl}a'); a.key('7'); a.key('{Ctrl}{Enter}', 1); log('creativity 7 typed, Ctrl+Enter:', a.tip()); time.sleep(6)
    log('status:', a.text('RunStatusText'))
    for f in os.listdir(os.path.dirname(PICS[0])):
        if '_' in f and f.endswith('.png'):
            raw = open(os.path.join(os.path.dirname(PICS[0]), f), 'rb').read(); i = raw.lower().find(b'creativity'); log('  result', f, raw[i:i + 40] if i > 0 else 'no creativity found'); os.remove(os.path.join(os.path.dirname(PICS[0]), f))
    a.close()


@scene
def unsaved():
    a = App('unsaved', DARK + 'save_automatically = false\n', IN(0, 1), env={'SRUP_REMOTE_BACKEND': '', 'STANDIN_MS': '300'}, wait=7)
    a.click('UpscaleButton', 7); log('rows:', a.rows(), '|', a.text('RunStatusText')); a.shot('done')
    log('asked at the close:', a.quit()); a.shot('close')
    if a.alive():
        a.key('n', 1); log('still open after No:', a.alive(), a.rows())
        a.click('QueueList'); a.key('{Shift}{F10}', 1); a.shot('menu'); a.click_name('Clear all', 1.5); a.shot('clear'); log('rows after Clear all:', a.rows())
        a.key('{Esc}', 1); log('rows after Cancel:', a.rows())
        log('asked again:', a.quit()); a.key('y', 2); log('alive after Yes:', a.alive())
    a.close()


@scene
def viewer():
    a = App('viewer', DARK + 'save_automatically = false\n', IN(0), env={'STANDIN_MS': '300'}, wait=7)
    a.click('UpscaleButton', 5)
    d = a.w.Control(Name='Before and after divider', searchDepth=40); a.click('ViewerPanel'); d.SetFocus(); time.sleep(.4)
    log('focus:', a.focus()); a.key('{Left}'); a.shot('divider-focus'); a.key('{Shift}{F10}', 1); log('one side:', a.find('BeforeButton', 1) is None, '| focus', a.focus()); a.shot('one-side')
    a.key('{Shift}{F10}', 1); log('both sides again:', a.find('BeforeButton', 1) is not None, '| focus', a.focus()); a.shot('both-again'); a.close()


def hover(a, aid, tag):
    r = a.find(aid).BoundingRectangle; u32.SetCursorPos(r.left - 12, r.top - 12); time.sleep(.3)
    for d in range(5): u32.mouse_event(1, 3, 2, 0, 0) if d else u32.SetCursorPos(r.xcenter() - 10, r.ycenter() - 5); time.sleep(.2)
    time.sleep(1.2); a.shot(tag)


@scene
def tooltips():
    a = App('tip', DARK, IN(0, 1), env=SLOW, wait=7)
    hover(a, 'UpscaleButton', 'idle'); a.click('UpscaleButton', 2); hover(a, 'UpscaleButton', 'running'); a.close()
    a = App('tip-video', DARK, IN(3), wait=7)
    a.click('UpscaleButton', 2); hover(a, 'UpscaleButton', 'running'); a.close()


@scene
def auto_resize():
    a = App('auto', DARK + 'stills_open = true\nresize_mode = auto\nresize_back = true\nresize_expanded = true\n', IN(0), wait=6)
    a.show('ResizeBackSwitch'); a.shot('resize-back'); log('note:', a.text('ResizeBackAutoNote')); a.close()


@scene
def video():
    a = App('video', DARK, IN(3, 4, 5), env=SLOW, wait=7)
    log('rows:', a.rows()); a.click('UpscaleButton', 4); a.shot('running'); log('running:', a.tip(hover=True), '| eject:', a.tip('EjectButton'))
    log('focus next frame'); a.click('FrameForwardButton'); t = a.text('TimelineText'); a.key('{Right}', .5); a.key('{Right}', .5); log('timeline', t, '->', a.text('TimelineText'), a.focus())
    a.paste(PICS[6]); log('rows after pasting a fourth clip:', a.rows()); a.shot('pasted')
    a.click('ViewerPanel', .2); a.key('{Ctrl}{Enter}', 2); log('Ctrl+Enter in a video run:', a.tip())
    a.click('ViewerPanel', .2)
    if '"Stop"' in a.tip(): a.key('{Esc}', 3)
    log('stopped:', a.rows(), a.tip()); a.shot('stopped')
    l = a.find('QueueList'); 
    for c, d in ua.WalkControl(l, True, 8):
        if c.ControlTypeName in ('HyperlinkControl', 'ButtonControl'): log('  row button:', c.Name)
    r = [c for c in l.GetChildren() if 'aused' in c.Name]
    if r: r[0].Click(simulateMove=False); time.sleep(.5); a.key('{Delete}', 1.5); a.shot('delete-paused'); log('rows after Delete on the paused one:', len(a.rows()))
    a.close()


@scene
def eject():
    d = os.path.join(REL, 'models'); os.rename(d, d + '-off'); os.makedirs(d)
    try:
        a = App('nomodel', DARK); log('eject:', a.tip('EjectButton')); a.click('EjectButton', 2); a.shot('eject'); log('status:', a.text('ModelStatusText')); a.close()
    finally:
        os.rmdir(d); os.rename(d + '-off', d)


@scene
def rented():
    R = DARK + 'upscale_on = rented_gpu\n'
    a = App('rented', R, IN(0, 1, 2), env={'SRUP_REMOTE_FAKE': 'slow'}, wait=8)
    a.click('UpscaleButton', 6); a.shot('ask'); a.click_name('Start the test', 6) or a.key('{Enter}'); a.shot('running'); log('running:', a.tip(hover=True), '|', a.text('RunStatusText'))
    a.click('SettingsButton', 1.5); log('X with Settings open:', a.quit()); a.shot('close-with-settings'); a.key('n', 1); a.key('{Esc}', 1)
    a.click('ViewerPanel', .2); a.key('{Ctrl}{Enter}', 1); log('Ctrl+Enter in a rented run:', a.tip()); a.shot('ctrl-enter')
    a.close()
    a = App('double', R, IN(0, 1, 2), env={'SRUP_REMOTE_FAKE': 'slow'}, wait=8)
    a.click('UpscaleButton', 6); a.click_name('Start the test', 9); log('before:', a.tip(), a.text('RunStatusText'))
    a.find('UpscaleButton').DoubleClick(simulateMove=False); time.sleep(1.5); log('after a double click:', a.tip(), '|', a.text('RunStatusText')); a.shot('double'); time.sleep(10); log('later:', a.tip(), a.text('RunStatusText')); a.close()
    d = os.path.join(os.environ['LOCALAPPDATA'], 'SRUpscale', 'runs-test')
    for f in sorted(os.listdir(d), key=lambda f: os.path.getmtime(os.path.join(d, f)))[-3:]:
        if os.path.isfile(os.path.join(d, f)): log(f, [l.strip()[-120:] for l in open(os.path.join(d, f), encoding='utf-8', errors='replace') if 'top was asked' in l] or 'no Stop at once in the log')
    for name, ini, fake in (('nocredit', '', 'nocredit'), ('overcost', 'remote_max_per_run = 0.1\nscale = 4\ntile_overlap = 0.9\ntiling = grid1024\n', ''), ('leftover', '', 'leftover,nodestroy')):
        a = App(name, R + ini, IN(0, 1, 2), env={'SRUP_REMOTE_FAKE': fake}, wait=9)
        a.shot('start'); a.click('UpscaleButton', 6); a.shot('ask'); log(name, [c.Name for c, d in ua.WalkControl(a.w, True, 14) if c.ControlTypeName in ('TextControl', 'ButtonControl', 'HyperlinkControl') and ('GPU' in c.Name or 'ettings' in c.Name or 'redit' in c.Name or 'illing' in c.Name)])
        if a.click_name('Start the test', 5): a.shot('go')
        a.close()


@scene
def unsaved_more():
    U = DARK + 'save_automatically = false\nstills_open = true\n'; E = {'STANDIN_MS': '300'}
    a = App('stale', U, IN(0, 1), env=E, wait=7)
    a.click('UpscaleButton', 7); log('rows:', a.rows()); a.click('Scale4Button', 2); log('asked when another scale let the results go (nothing to save):', a.quit()); a.shot('close'); a.close()
    a = App('mixed', U, IN(0, 1), env=E, wait=7)
    a.click('UpscaleButton', 7); a.click('UpscaleOnCombo', .6); a.key('{Down}'); a.key('{Enter}', 1.5); log('on:', a.tip(), a.rows()); a.shot('rented-chosen')
    log('asked with "A rented GPU" chosen:', a.quit()); a.shot('close')
    if a.alive():
        a.click_name('Keep SR Upscale open', 1.5); log('kept open:', a.alive(), a.rows(), '| status:', a.text('RunStatusText'), a.tip()); a.shot('kept')
        a.quit(); a.click_name('Close anyway', 4); log('open after "Close anyway":', a.alive())
    a.close()


@scene
def resized_settings():
    a = App('resized', DARK); a.size(1024, 760); a.click('SettingsButton', 1.5); a.shot('large'); a.size(900, 600); a.shot('made-smaller'); a.close()


@scene
def last():
    a = App('ring', DARK + 'save_automatically = false\n', IN(0), env={'STANDIN_MS': '300'}, wait=7)
    a.click('UpscaleButton', 5); a.w.Control(Name='Before and after divider', searchDepth=40).SetFocus(); a.key('{Tab}'); a.key('{Shift}{Tab}', .6); log('focus:', a.focus()); a.shot('divider'); a.close()
    a = App('tiprun', DARK, IN(0, 1), env=SLOW, wait=7)
    a.click('ViewerPanel'); a.find('UpscaleButton').SetFocus(); a.key('{Enter}', 2.5); hover(a, 'UpscaleButton', 'picture'); log('state:', a.tip()); a.close()
    a = App('tipclip', DARK, IN(3), wait=7)
    a.find('UpscaleButton').SetFocus(); a.key('{Enter}', 2.5); hover(a, 'UpscaleButton', 'video'); log('state:', a.tip()); a.close()
    a = App('tiprent', DARK + 'upscale_on = rented_gpu\n', IN(0, 1, 2), env={'SRUP_REMOTE_FAKE': 'slow'}, wait=8)
    a.click('UpscaleButton', 6); a.click_name('Start the test', 6); hover(a, 'UpscaleButton', 'rented'); a.close()
    a = App('nothing', DARK, IN(0), env={'STANDIN_MS': '300'}, wait=7)
    a.click('UpscaleButton', 5); log('rows:', a.rows(), a.text('RunStatusText')); a.click('UpscaleButton', 2); a.shot('again'); log('after Upscale again:', a.text('RunStatusText'), a.rows()); a.close()
    a = App('dear', DARK + 'upscale_on = rented_gpu\nremote_max_per_hour = 0.05\n', IN(0, 1), wait=8)
    a.click('UpscaleButton', 7); a.shot('ask'); log([c.Name for c, d in ua.WalkControl(a.w, True, 14) if c.ControlTypeName in ('TextControl', 'ButtonControl', 'HyperlinkControl') and any(w in c.Name for w in ('limit', 'price', 'free', 'Settings', 'again'))]); a.close()


@scene
def review():
    a = App('nowrite', DARK + 'output_location = folder\noutput_folder = Q:\\gone\n', IN(0), env={'STANDIN_MS': '300', 'SRUP_REMOTE_BACKEND': ''}, wait=7)
    a.click('UpscaleButton', 5); log('rows:', a.rows(), '|', a.text('RunStatusText')); a.shot('failed'); log('asked after a failed save:', a.quit()); a.shot('close'); a.close()
    a = App('smalldown', DARK + 'models_folder = Q:\\gone\n', env={'SRUP_REMOTE_BACKEND': ''}); a.size(900, 600)
    a.click('SettingsButton', 1.5)
    for i in range(3):
        a.find('DownloadCombo').SetFocus(); a.key('{Home}'); [a.key('{Down}', .1) for _ in range(i)]; a.click('DownloadButton', 2)
    a.shot('settings'); a.close()
    a = App('left', DARK + 'upscale_on = rented_gpu\n', env={'SRUP_REMOTE_FAKE': 'leftover,nodestroy'}, wait=9)
    a.quit(); a.shot('close'); log('status:', a.text('RunStatusText')); a.close()


@scene
def final():
    d = os.path.dirname(PICS[0]); clip, big = os.path.join(d, 'short.mp4'), os.path.join(d, 'big.png')
    open(clip, 'w').write(open(PICS[3]).read().replace('frames=250', 'frames=16')); Image.new('RGB', (6000, 4000), (90, 120, 150)).save(big)
    a = App('nothing2', DARK, [clip], wait=7)
    a.click('UpscaleButton', 9); log('rows:', a.rows(), a.text('RunStatusText')); a.click('UpscaleButton', 2); a.shot('again'); log('message:', [c.Name for c, _ in ua.WalkControl(a.w, True, 14) if 'othing' in c.Name and 'TEST' not in c.Name]); a.close()
    a = App('overrun', DARK + 'upscale_on = rented_gpu\nscale = 4\nremote_max_per_run = 0.1\n', [big], wait=10)
    a.click('UpscaleButton', 8); a.shot('ask'); log([c.Name for c, _ in ua.WalkControl(a.w, True, 14) if c.ControlTypeName == 'TextControl' and ('GPU' in c.Name or 'limit' in c.Name)]); a.close()


@scene
def answers():
    U = DARK + 'save_automatically = false\nstills_open = true\n'
    a = App('warm', DARK, IN(0), wait=15); a.close()
    a = App('answers', U, IN(0, 1), env={'STANDIN_MS': '300'}, wait=8)
    a.click('UpscaleButton', 8); log('rows:', a.rows()); a.quit(); a.shot('asked'); a.click_name('Keep SR Upscale open', 1.5)
    log('kept open:', a.alive(), a.rows(), '| status:', a.text('RunStatusText'), a.tip()); a.shot('kept')
    a.quit(); a.click_name('Close anyway', 5); log('open after "Close anyway":', a.alive()); a.close()
