"""Manual spatial weights for 43 signs. Units are percent of sign width/height."""
from math import cos, sin, radians

from PIL import Image, ImageDraw, ImageOps


S = 4
INK, PAPER, RED, BLUE = 15, 240, 74, 48


def xy(x, y):
    return round(x*S), round(y*S)


class Pen:
    def __init__(self, bg=PAPER):
        self.image = Image.new("L", (100*S, 100*S), bg)
        self.d = ImageDraw.Draw(self.image)

    def oval(self, x, y, a, b, color=INK):
        self.d.ellipse([xy(x-a, y-b), xy(x+a, y+b)], fill=color)

    def rect(self, x, y, u, v, color=INK):
        self.d.rectangle([xy(x, y), xy(u, v)], fill=color)

    def poly(self, points, color=INK):
        self.d.polygon([xy(*p) for p in points], fill=color)

    def line(self, points, width, color=INK, cap=False):
        self.d.line([xy(*p) for p in points], fill=color, width=round(S*width), joint="curve")
        if cap:
            for x, y in (points[0], points[-1]):
                self.oval(x, y, width/2, width/2, color)

    def ring(self, x, y, a, b, width, color=INK):
        self.oval(x, y, a, b, color)
        self.oval(x, y, a-width, b-width, PAPER)


def digit(p, n, x, w, h, t):
    # Points in a local 0..1 box, measured along the stroke centre.
    a, b = (w-t)/2, (h-t)/2

    def path(*pts):
        p.line([(x+(2*u-1)*a, 50+(2*v-1)*b) for u,v in pts], t)

    if n == 0:
        for dx, c in [(0, INK), (t, PAPER)]:
            r = w/2-dx
            k = (h-w)/2
            p.rect(x-r, 50-k, x+r, 50+k, c)
            for y in [50-k, 50+k]:
                p.oval(x, y, r, r, c)
    elif n == 1:
        path((.12,.16),(.76,0),(.76,1.07))
    elif n == 2:
        path((0,.20),(.055,.105),(.19,.037),(.38,0),(.63,0),(.84,.048),
             (.96,.12),(1,.21),(.96,.29),(.88,.36),(.01,.97),(.01,1),(1.12,1))
    elif n == 3:
        path((0,.21),(.09,.11),(.23,.04),(.43,0),(.65,.01),(.84,.06),
             (.96,.14),(1,.23),(.94,.33),(.81,.41),(.6,.47),(.34,.47))
        path((.34,.47),(.57,.47),(.8,.52),(.96,.62),(1,.73),(.96,.85),
             (.82,.94),(.61,1),(.38,1),(.17,.95),(.045,.88),(-.02,.8))
    elif n == 5:
        path((1.06,0),(.035,0),(.035,.50),(.24,.425),(.48,.39),(.71,.41),
             (.9,.49),(1,.59),(1,.81),(.88,.92),(.66,.99),(.44,1),(.20,.96),
             (.06,.89),(-.01,.8))
    elif n == 6:
        p.ring(x, 50+h/2-w*.54, w/2, w*.54, t)
        path((.73,-.05),(.06,.61))
    elif n == 7:
        path((0,.19),(0,0),(1,0),(1,.05),(.13,1.05))
    elif n == 8:
        p.ring(x, 50-h*.245, w*.477, h*.255, t*.94)
        p.ring(x, 50+h*.228, w*.51, h*.272, t)


def speed(p, label, variant):
    number = (20,30,50,60,70,80,80,100,120)[label]
    if number < 100:
        gap, w, h, t = [(14.8,23,41,5.7), (14,21.7,38,4.45)][variant]
        digit(p, number//10, 50-gap, w, h, t)
        digit(p, 0, 50+gap, w*.99, h, t)
    else:
        gap, w, h, t = [(21,16.5,39,5), (20,15.4,38,4.2)][variant]
        digit(p, 1, 49-gap, w, h, t)
        digit(p, (number//10)%10, 49.5, w, h, t)
        digit(p, 0, 49.5+gap, w, h, t)


def vehicles(p, label, variant):
    if label == 16:
        p.rect(39,36,78,55)
        p.poly([(21,51),(24,43),(36,43),(37,56),(78,56),(78,60),(21,60)])
        p.poly([(23,51),(26,45),(32,45),(32,50)], PAPER)
        for x in (30,65):
            p.oval(x,61,5.6,5.6,PAPER)
            p.oval(x,61,4.5,4.5)
        return
    truck = label in (10,42)
    left = 43 if label >= 41 else (81 if variant == 0 else 151)
    for x, c in ((34,left),(65,INK)):
        if truck and x == 34:
            p.rect(21,33,47,60,c)
            for u in (26,42):
                p.rect(u-1.8,60,u+1.8,65,c)
            continue
        y = 54 if truck else 50
        p.poly([(x-13,y+6),(x-13,y-1),(x-10,y-9),(x+10,y-9),
                (x+13,y-1),(x+13,y+6)],c)
        p.poly([(x-11,y-2),(x-9,y-7),(x+9,y-7),(x+11,y-2)],PAPER)
        for u in (x-10,x+10):
            p.rect(u-1.7,y+6,u+1.7,y+10,c)
    if variant == 0:
        p.rect(20,65 if truck else 60,79,66.5 if truck else 61.5,55)


def warning(p, label, variant):
    if label == 11:
        p.poly([(42,81),(42,49),(50,40),(58,49),(58,81),(50,73)])
        p.rect(33,59,67,64)
    elif label == 18:
        p.oval(50,37,4.6,4.6)
        p.poly([(45.4,37),(54.6,37),(52,68),(48,68)])
        p.oval(50,76,4.8,4.8)
    elif label in (19,20):
        p.poly([(34,56),(39,51),(48,51),(54,53),(59,58),(61,65),
                (61,81),(57,78),(53,81),(53,66),(51,62),(47,60),(39,60)])
        if label == 20:
            p.image = ImageOps.mirror(p.image)
    elif label == 21:
        p.line([(42,43),(42,64),(44,65),(57,58),(59,59),(59,80)],7)
        p.poly([(38.5,44),(42,39),(45.5,44)])
    elif label == 22:
        p.rect(28,76,72,81)
        for x in (39,61):
            p.poly([(x-11,77),(x-7,75),(x-4,70),(x,69),(x+4,70),
                    (x+8,75),(x+11,77)])
    elif label == 23:
        p.poly([(33,56),(38,48),(55,51),(58,60),(57,66),(32,62)])
        p.poly([(35,56),(39,50),(54,52),(56,59)], PAPER)
        for x,y in [(36,63),(53,66)]:
            p.line([(x,y),(x-.5,y+4)],3)
        p.line([(35,70),(29,74),(30,76),(39,75),(42,77),(38,80),(32,81)],1.85)
        p.line([(52,70),(50,73),(54,75),(66,74),(70,76),(69,79)],1.85)
    elif label == 24:
        p.line([(42,46),(42,84)],4.7)
        p.line([(52,46),(52,59),(58,65),(58,84)],4.7)
    elif label == 25:
        p.oval(51,46,3.6,3.6)
        p.poly([(38,50),(47,49),(50,52),(48,66),(40,62),(44,52)])
        p.line([(44,51),(38,51),(35,58)],3)
        p.line([(41,64),(33,82)],3.8)
        p.line([(42,64),(49,69),(50,82)],3.6)
        p.line([(36,57),(63,76)],1.8)
        p.poly([(53,83),(64,69),(68,68),(72,70),(81,83)])
    elif label == 26:
        for y,c in [(43,75),(60,172),(77,54)]:
            p.oval(50,y,6.6,7.4,INK)
            p.oval(50,y,5.9,6.7,c if not variant else 44)
    elif label == 27:
        p.oval(46,38,4,4)
        p.poly([(45,44),(50,44),(54,60),(47,60)])
        p.line([(39,61),(46,46),(50,46),(58,52),(59,59)],3)
        p.line([(39,82),(47,63),(53,63),(65,81)],3.5)
    elif label == 28:
        for x,y,m in [(38,61,.8),(54,51,1)]:
            p.oval(x,y,3.4*m,3.4*m)
            p.line([(x+1,y+6*m),(x+3,y+20*m)],6*m)
            p.line([(x-10*m,y+13*m),(x,y+7*m),(x+8*m,y+6*m),(x+12*m,y+12*m)],2.7*m)
            p.line([(x+2,y+18*m),(x+1,84)],3*m)
            p.line([(x+3,y+18*m),(x+8*m,y+24*m),(x+16*m,y+27*m)],3*m)
    elif label == 29:
        for x in (36,64):
            p.ring(x,75,8.2,9.2,1.9)
        p.line([(36,75),(41,56),(46,54)],2)
        p.line([(40,61),(52,75),(64,75),(56,56)],2)
        p.line([(40,60),(58,60),(52,75)],1.85)
        p.line([(53,56),(61,56)],2)
    elif label == 30:
        for deg in range(0,360,60):
            a = radians(deg)
            def ray(u,v):
                return (50+u*cos(a)-v*sin(a),64+u*sin(a)+v*cos(a))
            p.line([ray(0,0),ray(0,17)],4)
            p.line([ray(-5,13),ray(0,10),ray(5,13)],3.5)
    elif label == 31:
        p.poly([(37,50),(48,45),(44,49),(48,58),(63,63),(66,69),
                (76,82),(68,77),(60,70),(47,67),(40,64),(45,62),(42,51)])
        p.line([(51,66),(39,65),(44,70)],2.4)
        p.line([(41,49),(51,42)],1.6)
        p.line([(58,67),(62,73),(69,77)],2)


def arrows(p, label, variant):
    def head(x,y,dx,dy,size):
        def pos(u,v):
            return x+size*(u*dx-v*dy), y+size*(u*dy+v*dx)
        shape = [(0,0),(-1,1),(-1.75,1),(-.75,0),(-1.75,-1),(-1,-1)]
        if variant:
            shape = [(0,0),(-1.7,1),(-1.51,0),(-1.7,-1)]
        p.poly([pos(*z) for z in shape],PAPER)
    if label in (33,34):
        p.line([(34,83),(34,55),(36,46),(42,39),(50,36),(71,36)],9.6,PAPER)
        head(82,36,1,0,17)
    elif label in (35,36,37):
        x = 50 if label == 35 else 42
        p.line([(x,90 if x == 50 else 84),(x,23)],10,PAPER)
        head(x,10 if x == 50 else 12,0,-1,21 if x == 50 else 16)
        if x == 42:
            p.line([(42,73),(45,64),(52,58),(60,56),(78,56)],8.5,PAPER)
            head(91,56,1,0,15.5)
    elif label in (38,39):
        p.line([(23,23),(69,69)],11,PAPER)
        head(76,76,.707,.707,20)
    elif label == 40:
        for start in (-5,115,235):
            pts = [(50+30*cos(radians(t)),50+30*sin(radians(t)))
                   for t in range(start,start-67,-6)]
            p.line(pts,5.8,PAPER)
            a = radians(start-81)
            head(50+30*cos(a),50+30*sin(a),sin(a),-cos(a),9)
    if label in (34,37,39):
        p.image = ImageOps.mirror(p.image)


def draw(label, variant=0, border=True):
    """Rasterize a fixed receptive field. Outside the support the weights vanish."""
    if label in (11,*range(18,32),13):
        p = Pen(RED if border else PAPER)
        if border:
            p.poly([(50,17),(14,88),(86,88)],PAPER)
        if label == 13:
            return ImageOps.flip(p.image)
        warning(p,label,variant)
    elif label == 12:
        p = Pen()
        for r,c in [(30,42),(28,137)]:
            p.poly([(50,50-r),(50+r,50),(50,50+r),(50-r,50)],c)
    elif label in (14,17):
        p = Pen(RED)
        if label == 17:
            p.rect(7,43,93,57,PAPER)
        else:
            p.line([(27,43),(26,37),(21,35),(16,37),(14,42),(16,48),(25,52),
                    (27,58),(25,64),(19,66),(14,63),(13,58)],4.8,PAPER)
            p.rect(30,33,47,38,PAPER)
            p.rect(36,37,41,67,PAPER)
            for x in (58,):
                p.line([(x-6,59),(x-6,41),(x-4,36),(x,35),(x+5,37),(x+6,41),
                        (x+6,60),(x+4,64),(x,65),(x-4,64),(x-6,59)],5,PAPER)
            p.line([(73,67),(73,35),(82,35),(86,39),(86,47),(82,51),(73,51)],5,PAPER)
    elif 33 <= label <= 40:
        p = Pen(BLUE)
        arrows(p,label,variant)
    else:
        cancel = label in (6,32,41,42)
        p = Pen()
        if border and not cancel:
            p = Pen(RED)
            r = 35.5 if not variant else 34.6
            p.oval(50,50,r,r,PAPER)
        if label <= 8:
            speed(p,label,variant)
        if label in (9,10,16,41,42):
            vehicles(p,label,variant)
        if cancel:
            p.image = p.image.point(lambda x: int(.67*x+72))
            if variant:
                p.d = ImageDraw.Draw(p.image)
                p.line([(9,97),(91,3)],16,75)
            else:
                p.d = ImageDraw.Draw(p.image)
                for j in range(-2,3):
                    p.line([(7+j*4.6,100),(93+j*4.6,0)],1.95,INK)
    return p.image
