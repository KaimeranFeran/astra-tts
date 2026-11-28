"""Render the README's looping pixel-art star field. Requires Pillow."""
from pathlib import Path
import math
import random

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 384, 112
SCALE, FRAME_COUNT = 3, 64
PALETTE = [
    '#090e20', '#0c1328', '#0e1830', '#111e39', '#142542', '#182944',
    '#1c304d', '#26415d', '#2f5672', '#456983', '#678ea2', '#86b6bd',
    '#b4e0d9', '#d7f5df', '#ffffe9', '#81ddd3', '#18213a', '#29405c',
    '#36526c', '#4a6c87', '#648b9c', '#ccebd5', '#6286a0', '#b4bfd1',
]
GLYPHS = {
    'A': ['01110','11011','11011','11111','11011','11011','11011'],
    'S': ['01111','11000','11000','01110','00011','00011','11110'],
    'T': ['11111','00100','00100','00100','00100','00100','00100'],
    'R': ['11110','11011','11011','11110','11100','11010','11011'],
}
CONSTELLATION = [(238,60), (256,43), (270,48), (282,30), (301,20),
                 (327,34), (346,29), (355,16), (366,24)]


def plate():
    image = Image.new('P', (WIDTH, HEIGHT))
    image.putpalette([channel for color in PALETTE for channel in bytes.fromhex(color[1:])] + [0] * (768 - len(PALETTE) * 3))
    return image


def word(draw, letters, x, y, size, color):
    for letter in letters:
        for dy, row in enumerate(GLYPHS[letter]):
            for dx, pixel in enumerate(row):
                if pixel == '1':
                    px, py = x + dx * size, y + dy * size
                    draw.rectangle((px, py, px + size - 1, py + size - 1), fill=color)
        x += 6 * size


def star(draw, x, y, level, large):
    draw.point((x, y), fill=(9, 11, 13, 14)[level])
    if large or level >= 2:
        arm = 2 if level == 3 else 1
        draw.line((x-arm,y,x+arm,y),fill=(7,9,11,15)[level])
        draw.line((x,y-arm,x,y+arm),fill=(7,9,11,15)[level])
        draw.point((x,y),fill=(10,12,13,14)[level])
    if large and level == 3:
        draw.point([(x-3,y),(x+3,y),(x,y-3),(x,y+3)],fill=9)


def background():
    image = plate()
    d = ImageDraw.Draw(image)
    for i, y in enumerate([0,22,44,66,84,98]):
        d.rectangle((0,y,WIDTH-1,HEIGHT-1),fill=i)
    # Broad, stepped color blocks follow the horizon and the diagonal star band.
    d.polygon([(171,88),(217,68),(241,57),(263,57),(263,49),(293,49),(293,39),(326,39),
               (326,28),(347,28),(347,17),(384,10),(384,48),(356,53),(333,68),(306,68),
               (276,82),(249,82),(249,95),(212,105),(171,105)],fill=5)
    d.polygon([(217,88),(252,73),(280,70),(306,54),(331,54),(354,39),(384,34),
               (384,48),(355,56),(334,70),(303,74),(282,86),(240,96)],fill=6)
    d.polygon([(0,103),(18,98),(43,101),(64,98),(91,104),(112,101),(151,105),
               (191,98),(229,101),(251,96),(285,100),(306,94),(341,95),(364,90),
               (384,92),(384,112),(0,112)],fill=3)
    d.polygon([(0,109),(33,106),(70,108),(107,106),(133,109),(166,107),(208,109),
               (248,105),(271,108),(298,103),(323,105),(348,100),(384,97),(384,112),(0,112)],fill=0)
    d.line(CONSTELLATION[:5],fill=8)
    d.line(CONSTELLATION[4:7],fill=8)
    d.line(CONSTELLATION[6:],fill=8)
    # The wordmark stays fixed while the sky loops quietly behind it.
    word(d,'ASTRA',26,33,5,8)
    word(d,'ASTRA',25,30,5,13)
    word(d,'TTS',27,76,2,15)
    d.line((70,82,157,82),fill=8)
    d.rectangle((158,81,160,83),fill=15)
    return image


def render():
    rng = random.Random(11983)
    fixed = background()
    stars = []
    for _ in range(225):
        x,y = rng.randrange(10,376),rng.randrange(8,100)
        if (16 < x < 183 and 23 < y < 92) or any(abs(x-a)<5 and abs(y-b)<5 for a,b in CONSTELLATION):
            continue
        stars.append((x,y,rng.randrange(0,FRAME_COUNT),rng.random()<.11))
    frames = []
    for f in range(FRAME_COUNT):
        im = fixed.copy()
        d = ImageDraw.Draw(im)
        for x,y,phase,animated in stars:
            if animated:
                cycle = (f + phase) % FRAME_COUNT
                star(d,x,y,2 if 26 < cycle < 33 else (1 if 18 < cycle < 39 else 0),False)
            else:
                d.point((x,y),fill=7 + phase % 4)
        for i,(x,y) in enumerate(CONSTELLATION):
            pulse = (f - i * 5) % FRAME_COUNT
            star(d,x,y,3 if pulse in range(6,12) else 2 if pulse < 21 else 1,i in (3,4,6,7))
        if 24 <= f < 51:
            u = (f-24)/26
            x,y = round(357-58*u),round(6+21*u)
            length = round(18 * math.sin(math.pi*u))
            if length > 2:
                d.line((x+length,y-round(length*.37),x,y),fill=9)
                d.line((x+length//2,y-round(length*.18),x,y),fill=11)
                d.point((x,y),fill=14)
        frames.append(im.resize((WIDTH*SCALE,HEIGHT*SCALE),Image.Resampling.NEAREST))
    output = Path(__file__).resolve().parents[1] / 'assets/astra-banner.gif'
    frames[0].save(output,save_all=True,append_images=frames[1:],duration=80,loop=0,optimize=True,disposal=1)


if __name__ == '__main__':
    render()
