"""Fixed convolutional network for 28 x 28 Kannada digits. No dataset I/O."""

from itertools import product
from math import pi, sqrt

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from strokes import GLYPHS


def pen_paths(line):
    """Round corners twice, retaining both endpoints and pen lifts."""
    paths = []
    for part in line.split("/"):
        p = np.array(part.split(), dtype=np.float64).reshape(-1, 2)
        for _ in range(2):
            a, b = p[:-1], p[1:]
            q = np.stack((0.75*a + 0.25*b, 0.25*a + 0.75*b), axis=1)
            p = np.concatenate((p[:1], q.reshape(-1, 2), p[-1:]))
        paths.append(p - (10, 10))
    return paths


def draw_filters():
    """Expand only the hand-specified coefficients, independently of inputs."""
    raster, cost = [], []
    for block in GLYPHS:
        styles = block.strip().splitlines()
        assert len(styles) == 14
        for line in styles:
            paths = pen_paths(line)
            for sx, sy in product((-0.24, -0.12, 0., 0.12, 0.24), (-0.15, 0., 0.15)):
                transform = np.array([[1., sy], [sx, 1.]])
                points = [np.rint((p @ transform + 20)*6).astype(int).tolist()
                          for p in paths]
                for width in (8, 13):
                    canvas = Image.new("L", (240, 240))
                    pen = ImageDraw.Draw(canvas)
                    for coords in points:
                        pen.line([tuple(pt) for pt in coords], fill=255, width=width,
                                 joint="curve")
                        r = width // 2
                        for x, y in (coords[0], coords[-1]):
                            pen.ellipse((x-r, y-r, x+r, y+r), fill=255)
                    raster.append(np.asarray(canvas.resize((40, 40), Image.Resampling.BOX)))
                    cost.append(0.012*(sx/0.24)**2 + 0.008*(sy/0.15)**2)
    return torch.from_numpy(np.stack(raster)), torch.tensor(cost)


def interval(mass):
    # Interpolate across the border pixel. Ignore isolated faint specks.
    def edge(m):
        q = 0.009 * m.sum(1, keepdim=True)
        total = m.cumsum(1)
        i = (total < q).sum(1, keepdim=True)
        rem = total.gather(1, i) - q
        return i.float() + 0.5 - rem / m.gather(1, i).clamp_min(1e-6)

    lo = edge(mass)
    hi = mass.size(1) - 1 - edge(mass.flip(1))
    return (hi + lo)*0.5, (hi - lo).clamp_min(3.)


def canonical(x):
    """Per-image contrast and alignment. Keep aspect ratio for the readout."""
    x = x.float()
    x = (x / x.amax((1, 2), keepdim=True).clamp_min(1e-6)).clamp(0, 1)
    x = ((x - 0.045) / 0.955).relu().pow(0.78)
    cx, w = interval(x.sum(1))
    cy, h = interval(x.sum(2))
    t = torch.arange(32, device=x.device, dtype=x.dtype) - 15.5
    gx = (cx + w * t / 20) * (2 / (x.size(2)-1)) - 1
    gy = (cy + h * t / 24) * (2 / (x.size(1)-1)) - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)
    return F.grid_sample(x[:, None], grid, align_corners=True), (w / h).log()


def derivative_bank():
    """First derivatives and negative Hessian of isotropic Gaussians."""
    u = torch.arange(-4, 5, dtype=torch.float32)
    y, x = torch.meshgrid(u, u, indexing="ij")
    g = torch.exp(-(x*x+y*y) / (2*0.91**2))
    s = 1.35
    h = torch.exp(-(x*x+y*y) / (2*s*s))
    kernels = torch.stack([x*g, y*g, (1-x*x/s**2)*h, -x*y*h/s**2, (1-y*y/s**2)*h])
    kernels -= kernels.mean((1, 2), keepdim=True)
    return kernels[:, None]


def pooling_matrix(n, sigma):
    x = torch.arange(32, dtype=torch.float32)
    centers = (torch.arange(n, dtype=torch.float32) + 0.5)*32/n - 0.5
    return torch.softmax(-0.5*((centers[:, None]-x)/sigma)**2, dim=1)


class PenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filters", derivative_bank())
        angle = torch.arange(6) * (pi / 6)
        c, s = angle.cos(), angle.sin()
        self.register_buffer("edges", torch.stack([c, s], 1)[:, :, None, None])
        self.register_buffer("ridges", torch.stack([c*c, 2*c*s, s*s], 1)[:, :, None, None])
        self.register_buffer("ink_pool", pooling_matrix(12, 1.38))
        self.register_buffer("fine", pooling_matrix(8, 1.95))
        self.register_buffer("coarse", pooling_matrix(6, 3.15))

    @staticmethod
    def pool(x, p):
        # Separable Gaussian pooling and local divisive normalization.
        z = (p @ x) @ p.T
        density = z.sum(1, keepdim=True)
        return z / (density + 0.45*density.mean((2, 3), keepdim=True) + 1e-7).sqrt()

    def forward(self, x):
        ink, ratio = canonical(x)
        d = F.conv2d(ink, self.filters, padding=4)
        mag = torch.linalg.vector_norm(d[:, :2], dim=1, keepdim=True)
        edge = F.relu(F.conv2d(d[:, :2], self.edges).abs() - 0.76*mag)
        line = F.conv2d(d[:, 2:], self.ridges)
        line = F.relu(line - 0.48*line.amax(1, keepdim=True).relu())
        maps = [(self.pool(ink, self.ink_pool), 0.31),
                (self.pool(edge, self.fine), 0.30),
                (self.pool(edge, self.coarse), 0.16),
                (self.pool(line, self.fine), 0.23)]

        # Output one full descriptor and two independently normalized parts.
        parts = [[], [], []]
        for a, gain in maps:
            top, bottom = a.chunk(2, dim=2)
            for out, z in zip(parts, (a, top, bottom)):
                out.append(sqrt(gain)*F.normalize(z.flatten(1), dim=1))
        return tuple(torch.cat(out, 1) for out in parts), ratio, ink


class KannadaNet(nn.Module):
    """Cosine classifier with shared convolutional layers and max-like pooling."""
    def __init__(self):
        super().__init__()
        self.encoder = PenEncoder()
        pen, cost = draw_filters()
        codes = [self.encoder(b)[:2] for b in pen.split(192)]
        for j, name in enumerate(("whole", "upper", "lower")):
            self.register_buffer(name, torch.cat([z[j] for z, _ in codes], 0))
        self.register_buffer("log_ratio", torch.cat([r for _, r in codes], 0).T)
        self.register_buffer("cost", cost)
        self.register_buffer("bias", torch.tensor(
            [-0.006, -0.006, 0.002, 0.012, 0.008, 0.016, 0., 0., 0.010, 0.]))

    @staticmethod
    def readout(x, weights, penalty):
        z = F.linear(x, weights) - penalty
        best = z.reshape(len(x), 10, -1).topk(4, dim=2).values
        return 0.6*best[:, :, 0] + 0.4*best.mean(2)

    @staticmethod
    def pair_margin(scores, left, right, delta):
        # Change the margin within one pair, keeping its maximum fixed.
        a, b = scores[:, left], scores[:, right]
        peak = torch.maximum(a, b)
        margin = a - b + delta
        scores[:, left] = peak - F.relu(-margin)
        scores[:, right] = peak - F.relu(margin)

    def forward(self, images):
        """[B,28,28] bright-on-dark pixels -> [B,10] scores, higher is better."""
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("Expected [batch,28,28]")
        (whole, upper, lower), ratio, ink = self.encoder(images)
        penalty = self.cost + (0.245*(ratio - self.log_ratio).square()).clamp_max(0.15)
        scores = (0.68*self.readout(whole, self.whole, penalty)
                  + 0.16*self.readout(upper, self.upper, penalty)
                  + 0.16*self.readout(lower, self.lower, penalty) + self.bias)
        # 0 vs 1: look for a stroke joining the legs at bottom center.
        bridge = ink[:, 0, 23:30, 13:19].amax((1, 2))
        self.pair_margin(scores, 0, 1, 0.085*(2*bridge - 0.82).clamp(-1, 1))

        # 6 vs 9: compare the horizontal reach of the two ends of the glyph.
        def span(band):
            on = band.amax(1) > 0.25
            pos = torch.arange(32, device=band.device)
            return (on*pos).amax(1) + (on*(31-pos)).amax(1) - 31

        diff = span(ink[:, 0, 20:]) - span(ink[:, 0, :12])
        self.pair_margin(scores, 6, 9, 0.11*(diff.float()/6).clamp(-1, 1))
        return scores
