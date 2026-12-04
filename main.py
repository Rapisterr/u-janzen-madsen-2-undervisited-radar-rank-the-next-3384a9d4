"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from MAKEFUN_INPUT_DIR/<id>.in and writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out.

Method: for every eligible game (visits < 25,000) fit a log-linear trend to
its 14 daily visit counts, then predict its average daily visits over the
30 days after the snapshot with an ensemble fitted on the 12 public
practice snapshots: a ridge regression and 150 gradient-boosted depth-2
trees, averaged. The features are the recent visit level, the growth slope,
the drift-adjusted slope, acceleration, pace toward 100k, favorites share,
session length, age, history length, a spike-fade flag, the last-day ratio,
trend noise and the share of total visits inside the window, plus
interactions for the ridge part. A game's breakout probability is the
normal-tail probability that its predicted future daily average clears
(100,000 - visits) / 30.

The platform's median growth slope over all games in the snapshot reveals
the week kind (viral weeks drift up, quiet weeks drift down, nothing weeks
drift down hardest), which sets how many picks to list: nothing weeks get
an empty list (any pick scores 0 there), quiet weeks get at most 3 picks,
normal weeks at most 4, viral weeks at most 10. Only games with a breakout
probability above 0.10 are listed. Deterministic: no randomness anywhere.
"""

import json
import math
import os

# Ridge regression fitted on the 12 public practice snapshots (eligible games
# only). Feature order:
#   loglvl, slope, slope_adj, accel, pace, favshare, sess, age, nz,
#   spike_fade, lastday_ratio, resid_sd, sum14_ratio,
#   x1=slope_adj*favshare*10, x2=slope_adj*sess/10,
#   x3=slope_adj*spike_fade, x4=loglvl*spike_fade,
#   x5=pace*slope_adj*10, x6=favshare*sess/10
# then the intercept. MU/SD standardise each feature; SIGMA is the residual
# standard deviation of log10(future daily visits).
W = [-0.310325, 0.390826, -0.191637, -0.098627, 0.951693, 0.047333,
     0.051403, -0.076507, 0.004256, 0.119869, 0.282647, -0.199516,
     -0.014143, 0.021064, 0.035861, -0.048128, -0.094254, 0.021984,
     -0.041863, 2.000797]
MU = [1.98096, 0.01549, 0.014112, 0.009577, -1.500969, 0.052467,
      13.89871, 1.551636, 11.931613, 0.077419, 0.058787, 0.24353,
      0.547756, 0.007664, 0.021517, 0.00938, 0.198374, -0.072702,
      0.086782]
SD = [0.740625, 0.081932, 0.078209, 0.144453, 0.725806, 0.029847,
      7.748136, 0.686942, 4.02776, 0.267256, 0.41068, 0.203834,
      0.369869, 0.046741, 0.123574, 0.0391, 0.691096, 0.886524,
      0.08429]
SIGMA = 0.258417
# Gradient-boosted trees (150 depth-2 trees, learning rate 0.06), fitted on
# the same 12 practice snapshots over the first 13 features, standardised
# with MU[:13]/SD[:13]. Each tree is one flat list:
#   [f0, t0, fL, tL, vLL, vLR, fR, tR, vRL, vRR]
# f0/t0 split the root; fL/tL split the left child (or -1 for a leaf, whose
# value is vLL); fR/tR split the right child (or -1 for a leaf, value vRL).
# A split child takes its left value when x[feat] <= thr, else its right.
GBM_BASE = 2.000797
GBM_LR = 0.06
TREES = [[0,-0.0488,4,-0.7439,-0.8881,-0.2672,0,0.6453,0.1711,0.7232],[0,-0.275,7,-1.3451,0.6166,-0.7698,0,0.8614,0.152,0.7396],[0,-0.0784,10,4.2392,-0.6081,0.7176,0,0.9374,0.2082,0.7541],[0,-0.3911,7,-1.4733,0.5554,-0.7464,0,0.6339,0.0515,0.5892],[0,-0.047,4,-0.8096,-0.7299,-0.1892,0,0.8998,0.1988,0.6526],[0,-0.3911,10,0.366,-0.6804,0.591,0,0.4595,-0.0007,0.4837],[0,0.1795,0,-0.7842,-0.658,-0.1304,11,0.835,0.465,-0.0484],[0,0.1831,0,-0.791,-0.622,-0.1287,0,1.0718,0.2253,0.657],[4,-0.4221,10,4.1925,-0.5763,0.708,0,0.6414,0.0405,0.4531],[4,-0.5524,10,0.3518,-0.6104,0.6221,0,0.733,0.0286,0.4632],[0,-0.0154,0,-1.049,-0.6053,-0.1611,9,1.5812,0.3301,-0.1884],[0,0.1789,0,-1.0041,-0.5925,-0.1241,9,1.5812,0.3603,-0.1533],[0,0.1929,10,4.8324,-0.2727,0.9032,9,1.5812,0.3408,-0.1495],[0,-0.5438,10,4.2317,-0.5131,0.7814,0,0.9371,0.0446,0.4558],[0,-0.5706,10,4.4781,-0.4851,0.6405,0,1.0486,0.0622,0.4732],[0,0.3467,0,-1.049,-0.4754,-0.0697,11,0.835,0.3671,-0.0933],[0,-0.5706,10,4.8324,-0.4325,0.7673,0,0.6414,-0.0022,0.3094],[0,0.3212,0,-1.049,-0.4161,-0.0672,9,1.5812,0.2948,-0.1515],[7,0.3555,1,-0.3183,-0.1269,0.3029,4,-1.3621,-0.6406,-0.1185],[0,-0.5706,10,4.2317,-0.3896,0.5682,0,1.0708,0.0329,0.376],[4,0.4224,4,-1.1804,-0.3862,-0.0586,11,0.835,0.2837,-0.0852],[7,0.5462,1,-0.3631,-0.1287,0.2442,0,-1.3347,-0.5782,-0.1227],[12,0.0456,0,-1.3347,-0.5686,-0.0573,1,-0.3783,-0.1194,0.2676],[7,0.4317,1,-0.3783,-0.1243,0.2362,4,-1.6636,-0.5968,-0.1228],[0,0.3007,10,6.1175,-0.1409,0.9285,11,0.835,0.2293,-0.1216],[0,0.4552,10,5.0746,-0.1269,0.6603,9,1.5812,0.2397,-0.1491],[4,0.6371,4,-1.1718,-0.295,-0.0213,9,1.5812,0.275,-0.1426],[7,0.4317,1,-0.3155,-0.1076,0.2081,0,-1.4639,-0.4866,-0.0802],[4,0.6338,10,5.6491,-0.0976,0.7914,11,1.515,0.2707,-0.0957],[7,0.7653,1,-0.3647,-0.1159,0.1642,0,-1.4513,-0.4492,-0.1045],[0,1.14,4,-1.0248,-0.2397,0.0087,11,0.8649,0.3755,-0.0769],[0,1.0683,10,5.4221,-0.0534,0.7502,11,0.8649,0.337,-0.0611],[1,0.5183,10,6.2304,-0.0677,0.703,11,0.0766,0.4384,-0.1293],[0,-0.0449,10,4.2392,-0.15,0.4379,11,1.5079,0.1444,-0.1355],[4,-0.853,10,4.2317,-0.2599,0.4204,1,-0.7445,-0.1458,0.1012],[0,-1.02,10,4.6265,-0.2975,0.4315,1,-0.5466,-0.115,0.0928],[0,-1.0041,10,1.9717,-0.2915,0.3648,2,-0.8018,-0.1334,0.0841],[4,0.3367,10,6.1017,-0.0884,0.5999,11,1.515,0.1591,-0.1109],[1,0.8235,4,-1.2602,-0.2035,-0.0123,11,0.4927,0.4215,-0.1348],[4,-0.5226,10,4.2317,-0.1755,0.3545,1,-0.745,-0.12,0.1026],[0,1.3445,0,-1.2186,-0.1941,0.0056,11,-0.0706,0.4321,0.1036],[0,1.14,4,-1.2711,-0.2008,-0.0011,1,1.0303,0.1348,0.3893],[1,0.8675,4,0.1149,-0.0859,0.0378,11,0.7526,0.3975,-0.1205],[0,1.2696,10,2.1753,-0.0333,0.3342,11,0.1152,0.3673,0.0634],[1,-0.1897,0,-1.5547,-0.3669,-0.0618,7,0.2331,0.145,-0.0679],[1,0.45,10,5.4221,-0.0488,0.4888,11,0.1052,0.2912,-0.1112],[4,0.6325,10,3.8106,-0.0567,0.306,11,2.8689,0.1426,-0.1382],[1,-0.1897,0,-1.5634,-0.3373,-0.0482,7,0.3852,0.1333,-0.0633],[0,1.3445,1,-0.3095,-0.0926,0.0277,2,1.154,0.1509,0.5107],[1,0.7688,10,6.1175,-0.0356,0.5073,11,0.7217,0.3335,-0.1507],[4,-1.2076,10,2.1964,-0.2233,0.2756,1,-1.1306,-0.1449,0.0474],[0,-1.3351,0,-2.3956,0.1971,-0.2425,1,-1.1306,-0.1456,0.0509],[4,-1.3578,11,0.2456,-0.226,0.2205,1,-0.9794,-0.1159,0.0431],[4,0.5881,1,1.8875,-0.0467,0.3276,9,1.5812,0.1176,-0.1192],[6,-0.1353,4,-1.7117,-0.2537,-0.0413,1,-0.2194,-0.0451,0.1258],[0,-1.5904,10,1.9717,-0.2864,0.1432,9,1.5812,0.0323,-0.1626],[1,1.0792,4,-1.496,-0.1406,-0.0044,11,0.4752,0.343,-0.1148],[0,1.3427,10,5.7865,-0.0196,0.4417,5,0.5119,0.1134,0.4111],[0,-0.3766,10,0.366,-0.0905,0.166,9,1.5812,0.0564,-0.1474],[0,0.9194,10,5.3791,-0.0346,0.3225,5,-0.208,0.019,0.2028],[1,1.178,4,-1.5294,-0.1283,-0.0023,11,-0.0264,0.3236,-0.0843],[0,1.3456,6,-0.0063,-0.0604,0.0328,5,0.432,0.1021,0.3451],[6,-0.1353,4,1.2744,-0.0626,0.1163,1,-0.1897,-0.0373,0.1169],[1,1.0416,10,5.7865,-0.0277,0.3433,11,1.51,0.3003,-0.1067],[6,-0.2773,11,0.0293,-0.0266,-0.1542,10,2.2082,0.0226,0.3865],[1,1.8866,4,0.6086,-0.0375,0.0463,11,-0.1026,0.4677,-0.1476],[0,-0.2541,10,5.9859,-0.0722,0.3769,11,1.5079,0.0624,-0.1231],[1,1.8211,4,-1.694,-0.1328,0.005,11,-0.059,0.4449,-0.1254],[0,1.2696,10,1.8472,-0.0293,0.1792,1,0.8741,0.0719,0.2853],[1,-0.3341,0,-1.6105,-0.2507,-0.0382,6,-0.3031,-0.029,0.0833],[6,-0.8839,4,-1.7117,-0.2328,-0.0634,1,-0.3091,-0.0368,0.0688],[10,-0.7933,4,1.1896,-0.2406,0.021,1,0.9538,-0.0124,0.1425],[5,-0.1752,4,-1.7951,-0.2137,-0.0231,1,1.0472,0.0143,0.1843],[1,-1.2429,4,0.1907,-0.1718,-0.1027,9,1.5812,0.0241,-0.1363],[10,-0.6236,5,-0.421,-0.2184,-0.0855,1,0.5836,-0.01,0.1163],[5,-0.7825,11,0.0241,-0.0378,-0.1727,1,-1.1432,-0.1148,0.034],[0,0.5399,1,1.9483,-0.0318,0.2623,11,2.8689,0.0774,-0.1118],[1,-1.2329,7,-1.1836,-0.0435,-0.1385,0,-1.0622,-0.0791,0.0311],[1,-1.2429,12,0.1693,-0.0325,-0.1375,7,0.7963,0.0447,-0.043],[0,1.3445,5,-0.1752,-0.0483,0.0229,4,1.4281,0.3202,0.1052],[5,-0.6903,11,0.0293,-0.0314,-0.1416,1,-0.3341,-0.0446,0.0514],[10,6.1175,4,-1.6665,-0.1287,0.0086,-1,0.0,0.3812,0.0],[10,5.7865,4,-1.71,-0.1631,0.0082,-1,0.0,0.3354,0.0],[11,2.7579,1,1.9612,-0.0098,0.2657,2,1.9215,-0.1104,-0.2245],[5,0.5619,0,-1.6513,-0.1333,-0.0124,1,-0.3886,-0.0251,0.0936],[4,0.7241,10,6.1175,-0.0209,0.3256,11,2.7623,0.0875,-0.0875],[4,1.2753,10,2.3259,-0.0163,0.1866,11,-0.0551,0.1706,0.0071],[1,-1.1338,12,0.014,-0.034,-0.1135,10,-0.6542,-0.1266,0.0226],[1,2.0192,1,-1.4425,-0.1183,-0.0003,11,-0.1026,0.339,-0.1182],[10,6.1175,4,-1.6933,-0.1455,0.0065,-1,0.0,0.2873,0.0],[5,0.658,0,-1.6722,-0.1255,-0.0102,4,-0.413,-0.0269,0.0993],[11,2.5918,1,1.7592,-0.0035,0.2131,12,-0.3297,-0.0279,-0.1736],[4,0.3086,11,1.7132,-0.0183,-0.2289,11,3.2205,0.048,-0.1506],[10,2.4525,0,-1.7414,-0.2062,0.0072,6,-0.0321,0.0283,0.375],[6,-0.3031,11,0.1569,-0.0187,-0.1175,1,1.0459,0.0068,0.1285],[10,2.2082,0,-1.8698,-0.2535,-0.0001,5,-0.36,0.0087,0.3427],[1,-0.776,1,-1.4617,-0.1194,-0.0388,0,-0.216,-0.0306,0.0429],[1,1.0195,10,0.2322,-0.019,0.0987,11,0.4745,0.1782,-0.0837],[6,-0.9097,7,-0.263,-0.1059,-0.0192,10,2.2082,0.0096,0.2123],[1,1.7805,1,-0.9429,-0.0705,0.0064,11,-0.1812,0.3263,-0.109],[0,1.3445,11,1.5164,0.0011,-0.0971,5,0.432,0.064,0.2247],[4,0.7241,6,-0.1095,-0.0507,0.0067,11,0.1548,0.0743,-0.0219],[6,-0.1353,11,0.2548,-0.01,-0.1081,7,-1.4733,0.1926,0.008],[6,-0.1353,11,0.1571,-0.0079,-0.102,7,-1.6924,0.2391,0.0206],[5,-0.8551,12,-0.0941,-0.0039,-0.1104,1,-0.3424,-0.0319,0.0365],[4,1.1142,10,1.8472,-0.0146,0.1258,11,-0.0651,0.1178,-0.0141],[0,-0.9724,10,0.243,-0.0773,0.1141,1,-0.7818,-0.0553,0.0307],[0,0.5391,11,1.5114,-0.0156,-0.1558,11,0.1571,0.066,-0.0348],[0,-1.4424,0,-2.3956,0.0846,-0.1101,2,-0.8037,-0.0489,0.0202],[5,-0.8537,12,-0.4478,0.0102,-0.0861,1,1.0472,0.003,0.0833],[11,1.5079,1,1.7592,0.0003,0.2327,10,1.8472,-0.1177,0.093],[6,-0.8968,7,0.2451,-0.0812,-0.0004,11,1.51,0.0264,-0.0794],[4,-1.3621,10,1.9717,-0.0997,0.0955,2,-0.8018,-0.0446,0.0226],[4,1.2986,10,5.4221,-0.0121,0.2373,1,0.9032,0.0269,0.1705],[1,1.178,4,-1.6665,-0.0747,-0.0002,11,-0.1968,0.1691,-0.0287],[0,1.3232,10,-0.491,-0.1026,-0.0016,1,1.139,0.0417,0.187],[6,-0.9097,12,-0.5269,0.0105,-0.0863,11,0.2836,0.0184,-0.0675],[1,-1.4632,6,-0.8452,-0.0465,-0.121,0,-1.6506,-0.0723,0.0116],[10,2.3259,4,-1.9623,-0.181,0.0022,6,0.2712,0.0458,0.3158],[6,0.1873,11,0.0174,-0.0037,-0.0646,7,0.7963,0.0543,-0.0451],[5,-0.9044,12,-0.0941,0.0067,-0.0996,10,2.2743,0.0047,0.1415],[1,-0.776,12,-0.4302,0.0028,-0.0659,0,-0.2541,-0.0254,0.0336],[1,2.145,10,0.2322,-0.0122,0.07,11,2.1268,0.3034,-0.0952],[11,1.8427,1,1.7603,0.0009,0.2065,2,1.9215,-0.0316,-0.1618],[9,1.5812,1,1.0418,-0.0016,0.0961,4,0.3827,-0.1653,-0.0451],[5,0.8061,2,2.655,-0.0115,-0.1948,11,1.4313,0.0641,-0.1117],[1,-1.4632,4,0.104,-0.1254,-0.0708,3,-0.5974,-0.0636,0.0135],[4,-1.6665,10,6.1017,-0.1037,0.1376,7,-0.263,-0.0259,0.0265],[4,0.3063,2,-0.0426,-0.0045,-0.0723,5,-0.8563,-0.0409,0.0428],[4,-1.504,10,4.8324,-0.0888,0.0912,7,-0.263,-0.0276,0.0219],[0,1.3445,7,-0.263,-0.0353,0.011,4,1.4252,0.209,0.0593],[0,-0.2556,7,-1.4733,0.1027,-0.034,11,0.1548,0.0414,-0.0357],[0,0.9902,2,-0.117,0.0112,-0.0312,5,0.4284,0.0102,0.1379],[0,0.5399,3,-0.9687,-0.1718,-0.0097,3,3.4768,0.0444,-0.1711],[3,3.4768,5,-0.8539,-0.0338,0.0163,-1,0.0,-0.1797,0.0],[4,-1.6665,10,6.1175,-0.0875,0.1421,2,-0.7132,-0.0363,0.0187],[3,3.0776,1,-0.0871,-0.0156,0.0266,-1,0.0,-0.1443,0.0],[11,3.2225,1,1.7603,0.0006,0.1026,11,3.5694,-0.1905,-0.0699],[1,0.0368,10,0.2327,-0.0213,0.1207,11,0.1569,0.0601,-0.0421],[5,0.8096,0,-1.7641,-0.086,-0.0077,11,-0.6691,-0.1463,0.0475],[0,-0.132,2,-0.1381,-0.0028,-0.0693,11,2.7579,0.0246,-0.0826],[1,-1.5162,5,-0.4727,-0.0525,-0.1162,11,-0.0718,0.0193,-0.0324],[7,-0.263,10,0.0199,-0.0465,0.0519,12,0.7627,0.0069,0.224],[10,-0.4466,11,0.1571,0.0054,-0.0891,1,1.0418,-0.004,0.0716],[1,-0.3295,4,-1.9613,-0.1475,-0.0209,2,-0.1755,0.0929,-0.008],[2,2.7483,1,1.8983,-0.006,0.0799,-1,0.0,-0.1843,0.0],[0,1.3445,10,1.9938,-0.0083,0.0989,2,0.5064,0.0316,0.1369],[0,-1.0873,2,-0.5061,0.1421,-0.0609,1,-1.0538,-0.0461,0.0162],[10,1.8472,4,-1.9623,-0.1559,0.0028,2,-0.1671,0.2963,0.0282],[2,-0.0979,1,-0.3424,-0.0135,0.077,1,-0.0796,-0.1002,-0.0001]]
PROB_MIN = 0.10
BREAKOUT_TARGET = 100000
ELIGIBLE_MAX = 25000
FUTURE_DAYS = 30


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (float(s[mid - 1]) + float(s[mid])) / 2.0


def linfit(xs, ys):
    """Least-squares slope/intercept of ys on xs (both non-empty)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def raw_slope(daily):
    """Log-linear growth slope over the nonzero days (0 if too few)."""
    nz = [i for i, v in enumerate(daily) if v > 0]
    if len(nz) < 4:
        return 0.0
    xs = [float(i) for i in nz]
    ys = [math.log(daily[i]) for i in nz]
    slope, _ = linfit(xs, ys)
    return slope


def seg_slope(daily, lo, hi, fallback):
    idx = [i for i in range(lo, hi) if 0 <= i < len(daily) and daily[i] > 0]
    if len(idx) < 3:
        return fallback
    xs = [float(i) for i in idx]
    ys = [math.log(daily[i]) for i in idx]
    slope, _ = linfit(xs, ys)
    return slope


def game_features(g, med_slope):
    dv = [float(v) for v in g.get("daily_visits") or []]
    n = len(dv)
    visits = float(g.get("visits") or 0)
    nz = [i for i, v in enumerate(dv) if v > 0]
    slope = 0.0
    lvl = median(dv[-3:]) if n else 0.0
    resid_sd = 0.3
    if len(nz) >= 4:
        xs = [float(i) for i in nz]
        ys = [math.log(dv[i]) for i in nz]
        slope, intercept = linfit(xs, ys)
        lvl = math.exp(intercept + slope * (n - 1))
        res = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
        mean_r = sum(res) / len(res)
        resid_sd = math.sqrt(sum((r - mean_r) ** 2 for r in res) / len(res))
    s_last = seg_slope(dv, n - 7, n, slope)
    s_first = seg_slope(dv, 0, 7, slope)
    med_all = median(dv) if n else 0.0
    mx = max(dv) if n else 0.0
    imax = dv.index(mx) if n else 0
    post = median(dv[imax + 1:]) if imax < n - 1 else (dv[-1] if n else 0.0)
    spike_fade = 1.0 if (mx > 4.0 * max(1.0, med_all) and post < 0.5 * mx) else 0.0
    need = BREAKOUT_TARGET - visits
    pace = 30.0 * lvl / max(1.0, need)
    favshare = float(g.get("favorites") or 0) / max(1.0, visits)
    loglvl = math.log10(max(1.0, lvl))
    slope_adj = slope - med_slope
    feats = [
        loglvl,
        slope,
        slope_adj,
        s_last - s_first,
        math.log10(max(1e-3, pace)),
        favshare,
        float(g.get("avg_session_min") or 0.0),
        math.log10(max(1.0, float(g.get("days_since_release") or 1))),
        float(len(nz)),
        spike_fade,
        math.log10(max(1e-3, (dv[-1] if n else 0.0) / max(1.0, lvl))),
        resid_sd,
        (sum(dv) / max(1.0, visits)) if n else 0.0,
    ]
    feats += [
        slope_adj * favshare * 10.0,
        slope_adj * float(g.get("avg_session_min") or 0.0) / 10.0,
        slope_adj * spike_fade,
        loglvl * spike_fade,
        math.log10(max(1e-3, pace)) * slope_adj * 10.0,
        favshare * float(g.get("avg_session_min") or 0.0) / 10.0,
    ]
    return feats, need


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tree_value(t, x):
    f0, t0, fL, tL, vLL, vLR, fR, tR, vRL, vRR = t
    if f0 < 0:
        return vLL
    if x[f0] <= t0:
        if fL < 0:
            return vLL
        return vLL if x[fL] <= tL else vLR
    if fR < 0:
        return vRL
    return vRL if x[fR] <= tR else vRR


def predict_logfut(feats):
    """Ensemble forecast of log10(average daily visits over the next 30 days):
    the mean of the ridge regression (all 19 features) and the boosted
    trees (first 13 features, standardised)."""
    pred_ols = W[-1]
    for w, mu, sd, f in zip(W[:-1], MU, SD, feats):
        pred_ols += w * (f - mu) / sd
    xg = [(f - mu) / sd for f, mu, sd in zip(feats[:13], MU[:13], SD[:13])]
    pred_gbm = GBM_BASE
    for t in TREES:
        pred_gbm += GBM_LR * tree_value(t, xg)
    return 0.5 * pred_ols + 0.5 * pred_gbm


def rank_snapshot(snap):
    games = snap.get("games") or []
    if not games:
        return []
    med_slope = median([raw_slope([float(v) for v in (g.get("daily_visits") or [])])
                        for g in games])
    scored = []
    for g in games:
        visits = g.get("visits")
        if visits is None or visits >= ELIGIBLE_MAX:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        feats, need = game_features(g, med_slope)
        pred = predict_logfut(feats)
        thr = math.log10(max(1.0, need / float(FUTURE_DAYS)))
        prob = norm_cdf((pred - thr) / max(0.05, SIGMA))
        scored.append((prob, gid))
    # Highest probability first; id breaks ties so the order is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if med_slope <= -0.015:
        limit = 0  # nothing-broke-out week: any pick scores 0
    elif med_slope <= -0.004:
        limit = 3  # quiet week: 2-4 breakouts
    elif med_slope <= 0.012:
        limit = 4  # normal week: 4-8 breakouts
    else:
        limit = 10  # viral week: 11-18 breakouts
    picks = [gid for prob, gid in scored if prob > PROB_MIN][:limit]
    return picks


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(inp))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(inp, name)
        out_path = os.path.join(out, name[:-3] + ".out")
        picks = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            picks = rank_snapshot(snap)
        except Exception:
            picks = []
        try:
            os.makedirs(out, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}))
        except OSError:
            pass


if __name__ == "__main__":
    main()
