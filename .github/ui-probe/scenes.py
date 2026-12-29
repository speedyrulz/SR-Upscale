"""UI probe for Red eye removal: a drawn face, with and without red eyes."""
import glob, re
from PIL import Image, ImageDraw, ImageFilter
from probe import *
PICS = []
def face(red):
    im=Image.new('RGB',(640,640),(90,120,150)); d=ImageDraw.Draw(im); e=lambda x,y,rx,ry,c: d.ellipse((x-rx,y-ry,x+rx,y+ry),fill=c)
    e(320,250,165,170,(60,42,32)); d.rectangle((265,450,375,640),fill=(196,142,116)); e(320,320,135,180,(218,166,140))
    for x in (262,378):
        e(x,292,30,15,(232,226,222)); e(x,292,15,15,(92,58,40)); e(x,292,10,10,red); e(x+3,289,2,2,(250,250,250))
        d.arc((x-36,250,x+36,290),200,340,fill=(60,42,32),width=8)
    d.polygon([(320,300),(300,372),(340,372)],fill=(200,146,120)); e(308,372,5,3,(120,70,60)); e(332,372,5,3,(120,70,60))
    e(320,425,46,14,(180,84,84)); d.line((276,425,364,425),fill=(120,50,50),width=3)
    return im.filter(ImageFilter.GaussianBlur(1.2))


def faces():
    d = os.path.join(OUT, 'in'); os.makedirs(d, exist_ok=True); out = []
    for n, c in (('red', (210, 36, 42)), ('dark', (20, 16, 15))):
        p = os.path.join(d, n + '.png'); face(c).save(p); out.append(p)
    return out


def saved():
    for f in glob.glob(os.path.join(OUT, 'in', '**', '*.png'), recursive=True):
        m = re.search(rb'"red_eye": *\{[^}]*\}', open(f, 'rb').read())
        log('  file', os.path.basename(f), m and m.group(0).decode())


@scene
def red_eyes():
    for theme in ('dark', 'light'):
        a = App('red-eye-' + theme, f'theme = {theme}\nstills_open = true\n', faces(), wait=8)
        a.show('RedEyeSwitch'); a.shot('off'); log('tip:', a.tip('RedEyeSwitch', hover=True))
        a.click('RedEyeSwitch', 4); a.shot('on')
        a.click('UpscaleButton', 12); a.shot('done'); log('rows:', a.rows())
        for i in (0, 1):
            l = a.find('QueueList', 1); items = [c for c in l.GetChildren() if c.ControlTypeName == 'ListItemControl']
            items[i].Click(simulateMove=False); time.sleep(3); log('item', i, items[i].Name, '|', a.text('RunStatusText')); a.dump_text()
            a.shot(f'item{i}')
        saved()
        a.key('{Ctrl}z', 3); a.shot('undo')
        log('ini:', [l.strip() for l in open(INI, encoding='utf-8') if l.startswith('red_eye')]); a.close()
