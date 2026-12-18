"""Fixed, hand-written convolutional network for uint8 CIFAR-10 images.

Only NumPy is needed. No file access, reference examples or batch statistics.
"""

import numpy as np


CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def _mean(x):
    return x.mean(axis=(1, 2))


def _sd(x):
    return x.std(axis=(1, 2))


def _ramp(x, lo, hi):
    """Saturating linear unit, equivalently two shifted ReLUs."""
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _features(x):
    r, g, b = x.astype(np.float32).transpose(3, 0, 1, 2)
    # 1x1 colour filters, in intensity units 0..255.
    y = .30*r + .60*g + .10*b
    rg, gb = r - g, g - b
    leaf = gb - rg
    blue = _ramp(b - r, 0, 24)
    green = _ramp(leaf, 6, 30)
    gray = _ramp(22 - abs(rg) - abs(gb), 0, 16)
    dark = _ramp(60 - y, 0, 30)
    light = _ramp(y, 190, 220)

    # Valid 2x2 convolutions. The two responses share a pixel centre.
    a = y[:, 1:, 1:] - y[:, :-1, :-1]
    d = y[:, 1:, :-1] - y[:, :-1, 1:]
    dx, dy = .5*(a - d), .5*(a + d)
    vx, hy = abs(dx), abs(dy)
    power = dx*dx + dy*dy
    mag = np.sqrt(power)
    # Magnitude-weighted cos(4 theta) distinguishes axes from diagonals.
    axial = mag * (1 - 8*(dx*dy)**2 / (power + .01)**2)
    level, contrast, energy = _mean(y), _sd(y), _mean(mag)
    scale = energy + .1

    top = np.s_[:, :8, :]
    body = np.s_[:, 9:20, 5:26]
    core = np.s_[:, 11:21, 6:26]
    low = np.s_[:, 20:28, 5:26]
    base = np.s_[:, 27:, :]
    all_pixels = np.s_[:, :, :]

    def balance(region):
        h, v = _mean(hy[region]), _mean(vx[region])
        return (h - v) / (h + v + .1)

    def alignment(region):
        return _mean(axial[region]) / (_mean(mag[region]) + .1)

    def sides(t):
        return .5*(_mean(t[:, :, :5]) + _mean(t[:, :, -5:]))

    def relative(t):
        return _mean(t) - level

    flank = .5*(_sd(y[:, 8:24, :4]) + _sd(y[:, 8:24, -4:]))
    centre = _mean(mag[:, 9:22, 9:22]) / scale
    layout = (y.mean(2).std(1) - y.mean(1).std(1)) / (contrast + 1)
    # Each tuple defines the input, offset and scale of one hard-tanh unit.
    channels = (
        (_mean(blue),                                      .15, .21),
        (_mean(green),                                     .15, .19),
        (_mean(gray[:, 21:]),                              .23, .23),
        (_mean(np.clip(rg + .4*gb, -30, 35)),                6, 12),
        (_mean(gb[core]),                                    9, 17),
        (_mean(gb[:, 24:]) - _mean(gb[:, :10]),              5, 20),
        (_mean(rg[core]) - sides(rg[:, 9:22]),                4, 13),
        (_mean((b-r)[top]),                                 -2, 26),
        (_sd(rg) + .5*_sd(leaf),                            21, 11),
        (_mean(light),                                     .05, .09),
        (level,                                            122, 31),
        (contrast,                                          48, 14),
        (energy,                                            21,  6),
        (energy / (contrast + 1),                          .45, .10),
        (_sd(mag) / scale,                                 .96, .21),
        (alignment(all_pixels),                            .16, .11),
        (balance(all_pixels),                              .06, .14),
        (balance(low),                                     .04, .24),
        (balance(base),                                    .13, .25),
        (alignment(low),                                   .16, .17),
        (layout,                                           .18, .23),
        (_mean(mag[top]) / scale,                          .80, .28),
        (centre - sides(mag) / scale,                      .38, .42),
        (_mean(mag[:, 25:]) / scale,                       .85, .25),
        (relative(y[:, :6]),                                 8, 32),
        (relative(y[core]),                                 -3, 29),
        (relative(y[:, 21:27, 4:28]),                       -9, 26),
        (relative(y[:, 28:]),                               -3, 33),
        (_mean(dark[low]) - .55*_mean(dark[:, :16]),       .04, .12),
        (_sd(y[top]),                                       34, 20),
        (flank,                                             30, 16),
        (_sd(y[:, 28:]),                                    29, 16),
        (_mean(blue[:, 26:]) - _mean(blue[top]),          -.10, .38),
        (balance(body),                                    .06, .22),
        (alignment(body),                                  .15, .18),
        (_mean(light[:, :6]),                              .11, .20),
        (_mean(dark[:, :8]),                               .07, .13),
        (_mean(y[:, 7:23, 9:23]) - sides(y[:, 7:23]),        2, 37),
        (_mean(mag[:, 5:15, 7:24]) / scale,               1.12, .32),
        (_mean(green[:, 24:]) - _mean(green[core]),        .04, .24),
    )
    return np.clip(np.stack([(v - bias)/width for v, bias, width in channels],
                            axis=1), -1.65, 1.65)


# Seven shared scores, then three signed pairwise discriminants.
# Each row corresponds to one channel above. All entries are literal weights.
_W = np.array([
    # sky   road  bird   pet  deer  frog horse | plane  auto   dog
    [ .52,  .14, -.04, -.08, -.14, -.20, -.08,   .00,  .02,  .00],  # blue
    [-.20, -.10,  .21, -.25,  .32,  .10,  .10,  -.03,  .05,  .24],
    [-.06,  .52, -.05,  .04, -.12, -.10, -.20,   .03,  .00, -.06],
    [-.25, -.06, -.10,  .28, -.03,  .24,  .06,   .00,  .02, -.09],
    [-.20, -.14,  .04,  .00,  .08,  .28, -.07,  -.02, -.13,  .00],
    [ .00, -.03, -.10, -.10,  .23, -.20,  .42,   .10, -.02,  .03],
    [-.10,  .00, -.05, -.08,  .30, -.12,  .20,   .04,  .03,  .08],
    [ .16,  .03,  .04, -.08, -.10, -.12,  .14,   .10, -.22,  .07],
    [-.15,  .17,  .02, -.08,  .12, -.06,  .18,  -.12, -.18,  .23],
    [ .00,  .12, -.10,  .02, -.18, -.20,  .08,   .02, -.05,  .05],
    [ .10, -.13,  .00, -.04,  .02, -.09,  .05,   .19, -.09, -.02],  # level
    [-.05,  .32, -.28,  .30, -.40, -.12,  .22,  -.15, -.04,  .00],
    [-.08,  .32, -.26, -.05, -.10,  .19,  .18,  -.03,  .04,  .00],
    [-.10,  .08,  .08, -.21,  .20,  .52,  .04,   .06,  .05, -.03],
    [ .20, -.12,  .20,  .06, -.24, -.46,  .08,   .05, -.03,  .00],
    [ .00,  .42, -.28, -.10,  .06, -.66,  .24,  -.30, -.20, -.14],  # axis
    [ .28,  .20, -.01, -.25, -.07,  .04, -.20,  -.03,  .12, -.03],
    [ .12,  .14,  .05,  .00, -.10,  .14, -.32,  -.20,  .08, -.05],
    [ .00,  .38, -.06, -.11, -.09, -.05,  .04,   .03,  .00, -.03],
    [ .00,  .16, -.13, -.08,  .08, -.18,  .32,  -.07,  .16,  .00],
    [ .18,  .09, -.27, -.21,  .24, -.12,  .19,  -.07, -.05, -.06],  # layout
    [-.43,  .00, -.12,  .12,  .15,  .07,  .11,   .02,  .09, -.01],
    [ .25, -.12,  .32, -.04, -.06, -.12, -.19,   .10,  .05,  .09],
    [-.14, -.05,  .14, -.03,  .02,  .14, -.12,  -.32, -.16, -.14],
    [ .00,  .25, -.02, -.18, -.12, -.04,  .10,  -.06, -.34, -.12],
    [-.02,  .00, -.12,  .16, -.08,  .16, -.30,  -.37,  .23,  .04],
    [-.08, -.36,  .04,  .11,  .05, -.12,  .15,   .06,  .02,  .02],
    [-.14,  .07, -.04,  .02,  .12,  .02,  .09,   .55, -.04, -.08],
    [-.12,  .51, -.14, -.11, -.09,  .04, -.17,  -.07,  .02, -.01],
    [-.26,  .11, -.06,  .11, -.04,  .00,  .01,   .02,  .02,  .08],
    [ .02,  .18, -.46, -.03, -.12,  .06,  .15,  -.15, -.03, -.11],
    [-.17,  .10,  .07,  .16, -.14,  .12, -.15,  -.18, -.11, -.11],
    [ .04, -.08,  .00,  .01,  .00,  .00, -.03,  -.36,  .02,  .01],  # blue below
    [ .10,  .07, -.04, -.13,  .00,  .03, -.08,  -.01,  .45, -.05],
    [ .00,  .11, -.05,  .01,  .04, -.09,  .02,  -.09, -.29,  .00],
    [ .01,  .08, -.04, -.03, -.08, -.05,  .08,   .00, -.30,  .08],
    [-.12,  .04, -.02,  .13,  .02,  .02, -.03,   .00,  .27,  .08],
    [ .00,  .00, -.08,  .13, -.04,  .02, -.11,  -.15,  .02,  .32],
    [-.03,  .02,  .02,  .07,  .00, -.08,  .10,   .18,  .12,  .27],
    [ .02, -.02, -.06, -.05,  .19, -.18,  .15,   .00,  .01,  .04],
], dtype=np.float32)
_BIAS = np.array([-1.95, -2.05, -.86, -.51, -.99, -1.55, -1.10,
                  .04, -.02, -.04], dtype=np.float32)


def logits(images):
    """Return N x 10 scores for a batch of N x 32 x 32 x 3 uint8 RGB images."""
    x = np.asarray(images)
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3) or x.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB input of shape (N, 32, 32, 3)")
    hidden = _features(x) @ _W + _BIAS
    sky, road, bird, pet, deer, frog, horse = hidden[:, :7].T
    plane, car, dog = np.tanh(hidden[:, 7:]).T
    # Sparse linear readout in the order from batches.meta.
    return np.stack((sky + .58*plane, road + .58*car, bird,
                     pet - .40*dog, deer, pet + .40*dog, frog,
                     horse, sky - .58*plane, road - .58*car), axis=1)


def predict(images):
    return logits(images).argmax(axis=1)
