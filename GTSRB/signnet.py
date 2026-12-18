"""Fixed-weight convolutional network. No dataset access, fitting or checkpoint."""
from itertools import product

import numpy as np
from PIL import Image, ImageFilter

from glyphs import draw


F = np.float32
ROUND = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 16)
WARN = (11, *range(18, 32))
ARROW = tuple(range(33, 41))
END = (6, 32, 41, 42)
GROUPS = (ROUND, WARN, ARROW, END, (12,), (13,), (14, 17), (15,))
assert sorted(c for g in GROUPS for c in g) == list(range(43))

SIDE = 72
FIELD = 1.20


def encode(image):
    # Estimate the sign box from the padding of a GTSRB frame.
    w, h = image.size
    sx, sy = (max(d * .55, d - 2 * max(5, d/12)) for d in (w,h))
    dx, dy = sx*FIELD/SIDE, sy*FIELD/SIDE
    affine = (dx, 0, w/2+.25-dx*SIDE/2, 0, dy, h/2+.25-dy*SIDE/2)
    rgb = image.convert("RGB").transform((SIDE,SIDE), Image.Transform.AFFINE,
                                         affine, Image.Resampling.BILINEAR)
    r,g,b = np.asarray(rgb, dtype=F).transpose(2,0,1)
    light = .30*r + .48*g + .22*b
    denom = (r+g+b)/3 + 14
    red = (r - .64*g - .36*b)/denom
    blue = (b - .8*r - .2*g)/denom
    yellow = (.42*r + .58*g - b)/denom
    return np.stack((np.sqrt(light+6),red,blue,yellow)).reshape(4,-1)


def box(a, radius):
    """Depthwise uniform convolution with replicate padding."""
    for axis in (-1,-2):
        pad = [(0,0)]*a.ndim
        pad[axis] = (radius+1, radius)
        s = np.pad(a,pad,mode="edge").cumsum(axis=axis)
        n = radius*2+1
        a = (s[...,n:]-s[...,:-n] if axis == -1 else s[...,n:,:]-s[...,:-n,:])/n
    return a


def features(a):
    # Contrast response at two spatial frequencies. a is [pose, height, width].
    residual = a - .65*box(a,4) - .35*box(a,2)
    scale = a.std(axis=(1,2), keepdims=True)
    detail = np.tanh(residual/(.45*scale+.035))
    return (a.reshape(len(a),-1), detail.reshape(len(a),-1))


def grid(n, rect):
    l,t,r,b = rect
    z = (np.arange(n, dtype=F)+.5)/n
    return np.meshgrid(l+(r-l)*z, t+(b-t)*z)


class PosePool:
    """Fixed bilinear sampling before shared convolutions over pose channels."""
    def __init__(self, n, rect, fine):
        if fine:
            shifts = (-.056,-.028,0,.028,.056)
            poses = list(product(shifts,shifts,(.92,1,1.08),(-12,-6,0,6,12),(0,)))
            poses += list(product((-.025,0,.025),(-.025,0,.025),(1,),(-6,0,6),(-.16,.16)))
        else:
            poses = list(product((-.043,0,.043),(-.043,0,.043),(.91,1,1.09),(-9,0,9),(0,)))
        u,v,s,angle,skew = np.array(poses,dtype=F).T[:,:,None]
        self.penalty = (.015*((u/.05)**2+(v/.05)**2) + .014*((s-1)/.09)**2
                        + .014*(angle/10)**2 + .011*(skew/.16)**2)
        self.n = n
        xx,yy = grid(n,rect)
        x,y = xx.reshape(1,-1)-.5, yy.reshape(1,-1)-.5
        co,si = np.cos(np.deg2rad(angle))*s, np.sin(np.deg2rad(angle))*s
        px = (u+co*x+(skew-si)*y)*SIDE/FIELD + SIDE/2-.5
        py = (v+si*x+co*y)*SIDE/FIELD + SIDE/2-.5
        px,py = (np.clip(a,0,SIDE-1.001) for a in (px,py))
        ix,iy = px.astype(np.int32), py.astype(np.int32)
        self.index = iy*SIDE+ix
        self.ax = px-ix.astype(F)
        self.ay = py-iy.astype(F)

    def __call__(self, channel):
        k = self.index
        top = (1-self.ax)*channel[k]+self.ax*channel[k+1]
        bottom = (1-self.ax)*channel[k+SIDE]+self.ax*channel[k+SIDE+1]
        return (1-self.ay)*top+self.ay*bottom

    def maps(self, channel):
        return features(self(channel).reshape(-1,self.n,self.n))


def unit(a, eps):
    a = a-a.mean(axis=1,keepdims=True)
    return a/np.sqrt(np.sum(a*a,axis=1,keepdims=True)+a.shape[1]*eps**2)


class Filters:
    """Full-window convolutions with masked contrast normalization and maxout."""
    def __init__(self, group, n, rect, mask, inner=False, left=False):
        self.columns = np.flatnonzero(mask)
        self.count = len(group)
        weights = []
        for c in group:
            for style in (0,1):
                stencil = draw(c,style,border=not inner)
                crop = tuple(round(z*stencil.width) for z in rect)
                for sigma in (.012,.035):
                    im = stencil.filter(ImageFilter.GaussianBlur(sigma*stencil.width))
                    im = im.crop(crop).resize((n,n),Image.Resampling.LANCZOS)
                    weights.append(np.sqrt(np.asarray(im,dtype=F)+6))
        tensors = features(np.stack(weights))
        self.kernels = [np.ascontiguousarray(unit(a[:,self.columns],1e-5).T)
                        for a in tensors]
        self.mix = (.54,.46) if inner else (.71,.29)
        if left:
            self.mix = (.48,.52)

    def __call__(self, maps):
        z = 0
        for a,w,alpha,eps in zip(maps,self.kernels,self.mix,(.044,.023)):
            z = z + alpha*(unit(a[:,self.columns],eps) @ w)
        return z.reshape(len(z), self.count, 4)


def region(a, mask):
    return a[:,mask.ravel()].mean(axis=1,keepdims=True)


def sat(a):
    return np.clip(a,0,1)


def triangle(x, y):
    return (abs(x-.5)<.506*y-.01) & (y<.965)


def inside(group, x, y):
    if group == WARN:
        return (abs(x-.5)<.503*(y-.206)) & (y<.858) & (y>.28)
    if group == ROUND:
        return np.hypot(x-.5,y-.5)<.322
    return np.hypot(x-.5,y-.5)<.435


class Coarse:
    def __init__(self):
        n,rect = 24,(0,0,1,1)
        self.pool = PosePool(n,rect,False)
        x,y = grid(n,rect)
        r = np.hypot(x-.5,y-.5)
        d = abs(x-.5)+abs(y-.5)
        self.faces = (r<.459, triangle(x,y), r<.447, r<.443, d<.465,
                      triangle(x,1-y), r<.459, r<.459)
        self.r,self.d = r,d
        self.core = (inside(ROUND,x,y),inside(WARN,x,y),inside(WARN,x,1-y))
        self.full = [Filters(g,n,rect,m) for g,m in zip(GROUPS,self.faces)]
        self.symbol = [Filters(g,n,rect,m,inner=True) for g,m in zip(GROUPS,self.core[:2])]

    def colors(self, rgb):
        red,blue,yellow = (self.pool(a) for a in rgb)
        r,d = self.r,self.d
        def border(face, core):
            outer = region(red, face & ~core)
            delta = outer-region(red,core)
            return .16*sat(delta/.29)+.065*sat(outer/.29)
        circle = border(self.faces[0],self.core[0])
        upright = border(self.faces[1],self.core[1])
        inverted = border(self.faces[5],self.core[2])
        b = region(blue,r<.426)
        y = region(yellow,d<.27)
        contrast = y-region(yellow,(d>.32)&(d<.45))
        fill = region(red,r<.42)
        blue_score = .23*sat((b-.045)/.44) - .09*sat(fill/.24)
        gold_score = .17*sat(y/.28)+.14*sat(contrast/.28)
        return (circle,upright,blue_score,-.51*circle,gold_score,inverted,
                .24*sat(fill/.39)-.12*sat(b/.32),circle)

    def __call__(self, pixels):
        maps = self.pool.maps(pixels[0])
        colors = self.colors(pixels[1:])
        scores = np.empty(43,dtype=F)
        for i,g in enumerate(GROUPS):
            a = self.full[i](maps)
            if i in (0,1):
                inner = self.symbol[i](maps)
                a = .735*a+.265*inner
            response = a.max(axis=2)
            if g == (15,):
                response = .94*response-.05
            elif g == (13,):
                response = .96*response-.02
            elif g == END:
                response = .97*response+.033
            elif g == (12,):
                response = .94*response+.012
            elif g == ARROW:
                response = response+.025
            scores[list(g)] = (response+colors[i]-self.pool.penalty).max(axis=0)
        return scores


class Fine:
    """Within-family high-resolution expert, including a left-digit branch."""
    def __init__(self, group):
        self.group = group
        rect = {ROUND:(.16,.16,.84,.84), WARN:(.16,.24,.84,.92),
                ARROW:(.04,.04,.96,.96), END:(.04,.04,.96,.96),
                (14,17):(.04,.04,.96,.96)}[group]
        n = 26
        self.pool = PosePool(n,rect,True)
        x,y = grid(n,rect)
        face = inside(group,x,y)
        self.all = Filters(group,n,rect,face,inner=True)
        if group == ROUND:
            self.left = Filters(group[:6],n,rect,face & (x<.497) & (x>.185)
                                & (abs(y-.5)<.24),inner=True,left=True)
        if group == WARN:
            self.signal = [(np.hypot(x-.50,y-v)<.065) for v in (.43,.60,.77)]

    def __call__(self,pixels):
        maps = self.pool.maps(pixels[0])
        z = self.all(maps)
        joint = z.max(axis=2)-self.pool.penalty
        fine = joint.max(axis=0)
        if self.group == ROUND:
            # Compare the first digit only after matching the entire numeral.
            left = self.left(maps)
            local = (.71*z[:,:6]+.29*left).max(axis=2)-self.pool.penalty
            fine[:6] += .78*(local.max(axis=0)-fine[:6])
        elif self.group == WARN:
            k = self.group.index(26)
            pose = joint[:,k].argmax()
            red = self.pool(pixels[1])[pose:pose+1]
            a,b,c = (region(red,m).item() for m in self.signal)
            fine[k] += .16*sat((a-c-.05)/.44)+.04*sat((b-c)/.24)
        return fine


class SignNet:
    """Output indices are GTSRB ClassId values. Scores are not probabilities."""
    def __init__(self):
        self.coarse = Coarse()
        self.fine = {g:Fine(g) for g in GROUPS if len(g)>1}

    def __call__(self,image):
        pixels = encode(image)
        scores = self.coarse(pixels)
        winner = int(scores.argmax())
        group = next(g for g in GROUPS if winner in g)
        if group in self.fine:
            ids = list(group)
            detail = self.fine[group](pixels)
            alpha = .81 if group in (ROUND,WARN) else .63
            joint = (1-alpha)*scores[ids]+alpha*detail
            scores[ids] = scores[winner]+(joint-joint.max())
        return scores

    def predict(self,image):
        return int(self(image).argmax())
