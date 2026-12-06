"""لوحة تقدير سعر الذهب الآن + نطاق متوقع لأي تاريخ.
التشغيل:   pip install yfinance pandas numpy scikit-learn
           python gold_dashboard.py          (بيانات حقيقية، يتحدث كل دقيقة)
"""
import sys, time, json, webbrowser, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor

GOLD = "GC=F"
# المدخلات: أسواق تصل أسعارها من Yahoo أسرع من عقود الذهب (العملات والبيتكوين).
# العقود الآجلة الأخرى (الفضة، الأسهم، السندات) متأخرة مثل الذهب تقريباً،
# وإدخالها يجعل دقة الاختبار أعلى من الواقع.
FEATS = ["EURUSD=X","JPY=X","GBPUSD=X","AUDUSD=X","CHF=X","CNY=X","BTC-USD"]
OUT = pathlib.Path(__file__).with_name("site") / "index.html"

def real_data():
    import yfinance as yf
    raw = yf.download([GOLD]+FEATS, period="60d", interval="5m", progress=False, auto_adjust=False)["Close"]
    raw.index = raw.index.tz_convert("UTC")
    # حذف الشمعة غير المكتملة
    raw = raw[raw.index + pd.Timedelta("5min") <= pd.Timestamp.now(tz="UTC")]
    daily = yf.download(GOLD, period="10y", interval="1d", progress=False, auto_adjust=False)["Close"]
    return raw, daily.squeeze().dropna()

def money(v):
    """القيمة الأصلية بالدولار للأونصة، والمتصفح يحولها للوحدة المختارة"""
    return f"<span data-u='{v:.4f}'>{v:,.1f}</span>"

def egp_rate():
    """سعر الدولار بالجنيه من Yahoo، ويرجع None لو غير متاح"""
    try:
        import yfinance as yf
        c = yf.download("EGP=X", period="1mo", interval="1d", progress=False, auto_adjust=False)["Close"]
        r = float(c.squeeze(axis=1).dropna().iloc[-1]) if getattr(c, "ndim", 1) == 2 else float(c.dropna().iloc[-1])
        return r if 10 < r < 500 else None
    except Exception as e:
        print("تعذر جلب سعر الدولار:", repr(e))
        return None

SOURCES = [  # (الاسم، الرابط، نمط عيار 21)
    ("goldpricedata.com", "https://www.goldpricedata.com/en/gold-rates/egypt",
     r"([\d,]{4,7}\.\d{2})\s*(?:<[^>]*>\s*)*Egyptian Pound\s*/\s*Gram\s*21K"),
    ("gold21price.com", "https://gold21price.com/en/gold-prices-egypt/",
     r"Karat 21[^0-9]{0,120}?([\d,]{4,7}\.\d{2})\s*(?:<[^>]*>\s*)*EGP"),
]

def local_price(intl_g21):
    """سعر جرام عيار 21 الفعلي في مصر من مواقع أسعار الصاغة. نرفض أي رقم يبعد أكثر من 12% عن الحساب العالمي"""
    import re, urllib.request, statistics
    got = []
    for name, url, pat in SOURCES:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/124 Safari/537.36",
                                                       "Accept-Language": "en"})
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
            m = re.search(pat, html, re.S)
            v = float(m.group(1).replace(",", "")) if m else None
            ok = v is not None and (not intl_g21 or abs(v/intl_g21-1) < .12)
            print("مصدر السعر المحلي", name, v, "مقبول" if ok else "مرفوض")
            if ok: got.append((name, v))
        except Exception as e:
            print("تعذر", name, repr(e)[:120])
    if not got: return None
    return dict(g21=statistics.median(v for _, v in got), sources=[n for n, _ in got])

def build(px, h):
    """الهدف: تغير الذهب خلال آخر h شمعة، والمدخلات: تغير باقي الأسواق في نفس الفترة"""
    lp = np.log(px.ffill(limit=3))
    X = lp[[c for c in FEATS if c in lp]].diff(h).fillna(0)
    X = X.join(lp[X.columns].diff(1).fillna(0).add_suffix("_last"))
    X["gold_prev"] = lp[GOLD].diff(3).shift(h).fillna(0)
    y = lp[GOLD].diff(h)
    # نستخدم فقط اللحظات التي للذهب فيها سعر حقيقي في طرفي الفترة
    ok = px[GOLD].notna() & px[GOLD].shift(h).notna() & y.notna()
    return X, y, ok

def ridge(X, y):
    s = X.std().replace(0, 1); sy = y.std()
    m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X/s, y/sy)
    return lambda Z: m.predict(Z/s)*sy

def boost(X, y):
    sy = y.std()
    m = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, learning_rate=.04,
                                      max_iter=200, min_samples_leaf=80, random_state=0).fit(X, y/sy)
    return lambda Z: m.predict(Z)*sy

def mix(X, y):
    a, b = ridge(X, y), boost(X, y)
    return lambda Z: (a(Z)+b(Z))/2

MODELS = {"Ridge": ridge, "Boosting": boost, "Ensemble": mix}

def volatility(y, h):
    """تقلب الذهب الأخير (من الماضي فقط) لتوسيع النطاق أو تضييقه"""
    v = y.shift(h).rolling(96, min_periods=10).std()
    return v.fillna(y.expanding().std().shift(h)).bfill().clip(lower=1e-5)

def walk_forward(X, y, v, h):
    """أول 3 فترات لاختيار النموذج وضبط النطاق، وآخر 3 للتقييم فقط"""
    n = len(y); cut = np.linspace(int(n*.4), n, 7).astype(int)
    P = {k: [] for k in MODELS}
    for a, b in zip(cut[:-1], cut[1:]):
        for k, f in MODELS.items():
            P[k].append(f(X.iloc[:a-h], y.iloc[:a-h])(X.iloc[a:b]))
    sel, test = slice(cut[0], cut[3]), slice(cut[3], n)
    ys, yt = y.iloc[sel].values, y.iloc[test].values
    # الوزن w يسحب التوقع نحو "لا تغيير" إذا كان النموذج ضعيفاً
    name, w = min(((k, w) for k in MODELS for w in (0, .25, .5, .75, 1)),
                  key=lambda c: np.abs(ys - c[1]*np.concatenate(P[c[0]][:3])).mean())
    ps = w*np.concatenate(P[name][:3]); p = w*np.concatenate(P[name][3:])
    lo, hi = np.quantile((ys-ps)/v.iloc[sel].values, [.1, .9])
    z = (yt-p)/v.iloc[test].values
    nz = yt != 0; up = (yt[nz] > 0).mean()
    st = dict(n=len(yt), acc=float(((p > 0) == (yt > 0))[nz].mean()), major=float(max(up, 1-up)),
              skill=float(1-np.abs(yt-p).mean()/np.abs(yt).mean()),
              cover=float(((z >= lo) & (z <= hi)).mean()), model=name, w=w)
    return st, lo, hi

def svg(a, b, lo, hi):
    W, H = 900, 360
    a = a[a.index >= b.index[0]]
    v = pd.concat([a, b, lo, hi]).dropna(); pad = (v.max()-v.min())*.08+1e-9; mn, mx = v.min()-pad, v.max()+pad
    t0, t1 = b.index[0], b.index[-1]
    X = lambda t: 62+(t-t0)/(t1-t0)*(W-80)
    Y = lambda y: 14+(mx-y)/(mx-mn)*(H-50)
    def curve(s):  # منحنى ناعم يمر بكل النقاط بدون مبالغة
        q = [(X(t), Y(y)) for t, y in s.dropna().items()]
        d = f"M{q[0][0]:.1f},{q[0][1]:.1f}"
        for (x0, y0), (x1, y1) in zip(q, q[1:]):
            c = (x0+x1)/2; d += f" C{c:.1f},{y0:.1f} {c:.1f},{y1:.1f} {x1:.1f},{y1:.1f}"
        return d
    back = curve(lo.iloc[::-1])
    area = curve(b)+f" L{X(t1):.1f},{H-36} L{X(t0):.1f},{H-36}Z"
    band = curve(hi)+" L"+back[1:]+"Z"
    grid = "".join(f'<line x1="62" x2="{W-18}" y1="{Y(y):.0f}" y2="{Y(y):.0f}" stroke="#ffffff14" stroke-dasharray="3 5"/><text x="4" y="{Y(y)+4:.0f}" data-u="{y:.4f}">{y:,.0f}</text>' for y in np.linspace(mn+pad, mx-pad, 4))
    times = "".join(f'<text text-anchor="middle" x="{X(t):.0f}" y="{H-8}">{t.tz_convert("Africa/Cairo"):%H:%M}</text>' for t in (t0+(t1-t0)*k/4 for k in range(5)))
    times = times.replace('text-anchor="middle" x="62"', 'text-anchor="start" x="62"').replace(f'text-anchor="middle" x="{W-18}"', f'text-anchor="end" x="{W-18}"')
    ex, ey = X(t1), Y(b.iloc[-1])
    pts = json.dumps([[round(X(t),1), round(Y(y),1), f"{t.tz_convert('Africa/Cairo'):%H:%M}", round(float(y),1),
                       round(float(a[t]),1) if t in a.index else None] for t, y in b.items()])
    return (f'<div id="tip">👆 مرّر على المنحنى عشان تشوف السعر في أي وقت</div><svg id="ch" data-p=\'{pts}\' viewBox="0 0 {W} {H}" direction="ltr"><defs><linearGradient id="gf" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="#fbbf24" stop-opacity=".45"/><stop offset="1" stop-color="#fbbf24" stop-opacity="0"/></linearGradient></defs>'
            f'{grid}{times}<path class="fade" d="{area}" fill="url(#gf)"/><path class="fade" d="{band}" fill="#38bdf826"/>'
            f'<path class="draw" pathLength="1" d="{curve(a)}" fill="none" stroke="#e2e8f0" stroke-width="2" stroke-linecap="round"/>'
            f'<path class="draw glow" pathLength="1" d="{curve(b)}" fill="none" stroke="#fbbf24" stroke-width="3.5" stroke-linecap="round"/>'
            f'<circle class="pulse" cx="{ex:.1f}" cy="{ey:.1f}" r="6" fill="#fbbf24"/><circle cx="{ex:.1f}" cy="{ey:.1f}" r="5" fill="#fde68a"/><line id="vl" y1="14" y2="{H-36}" stroke="#fff8" opacity="0"/><circle id="vd" r="6" fill="#fff" opacity="0"/></svg>')

LOG = pathlib.Path(__file__).with_name("forecast_log.json")
RESULTS = LOG.with_name("results.csv")
BAR = pd.Timedelta("5min"); HOUR = pd.Timedelta("1h")

def track(gold, price_now, sig, tradable):
    """يسجل توقع كل ساعة قبلها بحوالي ساعة، ثم يقارنه بالسعر الذي حدث فعلاً"""
    now = pd.Timestamp.now(tz="UTC")
    log = json.loads(LOG.read_text()) if LOG.exists() else {}
    target = (now+pd.Timedelta("30min")).ceil("h"); mins = (target-now).total_seconds()/60
    # نسجل فقط والسوق شغال: آخر سعر ذهب عمره أقل من 40 دقيقة
    if now-gold.index[-1] <= pd.Timedelta("40min") and target.isoformat() not in log:
        w = 1.2816*sig*mins**.5
        log[target.isoformat()] = dict(pred=price_now, lo=price_now*np.exp(-w), hi=price_now*np.exp(w),
                                       naive=float(gold.iloc[-1]), made=now.isoformat(timespec="seconds"))
    for key, r in log.items():
        bar = pd.Timestamp(key)-BAR
        if "real" not in r and bar in gold.index: r["real"] = float(gold[bar])
    LOG.write_text(json.dumps(log, indent=1))
    table = pd.DataFrame([{
        "hour_cairo": f"{pd.Timestamp(k).tz_convert('Africa/Cairo'):%Y-%m-%d %H:%M}",
        "recorded_utc": r.get("made"), "forecast": round(r["pred"], 2), "low": round(r["lo"], 2), "high": round(r["hi"], 2),
        "no_change_guess": round(r["naive"], 2) if "naive" in r else None,
        "actual": round(r["real"], 2) if "real" in r else None,
        "error": round(r["pred"]-r["real"], 2) if "real" in r else None,
        "inside_range": r["lo"] <= r["real"] <= r["hi"] if "real" in r else None} for k, r in sorted(log.items())],
        columns=["hour_cairo","recorded_utc","forecast","low","high","no_change_guess","actual","error","inside_range"])
    table.to_csv(RESULTS, index=False)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT.parent / "results.csv", index=False)
    done = [(pd.Timestamp(k), r) for k, r in sorted(log.items(), reverse=True) if "real" in r]
    if not done:
        return ("<div class='c'><h3>📋 التوقع مقابل الحقيقة</h3>لسه مفيش نتائج. سيب البرنامج شغال والسوق مفتوح، "
                "وأول مقارنة هتظهر بعد ساعة إلى ساعتين.</div>")
    errs = [abs(r["pred"]-r["real"]) for _, r in done]
    hits = sum(r["lo"] <= r["real"] <= r["hi"] for _, r in done)
    naive = np.mean([abs(r.get("naive", r["pred"])-r["real"]) for _, r in done])
    rows = ""
    for t, r in done[:24]:
        e = r["pred"]-r["real"]; inside = r["lo"] <= r["real"] <= r["hi"]
        rows += (f"<tr><td>{t.tz_convert('Africa/Cairo'):%d/%m %H:%M}</td><td class='gold'>{money(r['pred'])}</td>"
                 f"<td>{money(r['real'])}</td><td>{money(abs(e))} {'أعلى' if e>0 else 'أقل'}</td>"
                 f"<td>{100*(1-abs(e)/r['real']):.2f}%</td><td>{'✅' if inside else '❌'}</td></tr>")
    return (f"<div class='c'><h3>📋 التوقع مقابل الحقيقة</h3>"
            f"<p>متوسط الفرق: <strong>{money(np.mean(errs))}</strong> — لو قلنا \"السعر مش هيتغير\": <strong>{money(naive)}</strong> — داخل المدى: <strong>{hits} من {len(done)}</strong></p>"
            "<p><a href='results.csv' download style='color:#fde68a'>⬇️ نزّل كل النتائج المحفوظة</a></p>"
            "<div class='x'><table><tr><th>الساعة (القاهرة)</th><th>توقعنا</th><th>اللي حصل</th><th>الفرق (توقعنا)</th>"
            f"<th>القرب</th><th>داخل المدى؟</th></tr>{rows}</table></div>"
            "<small>التوقع مسجل قبل الساعة بنصف ساعة إلى ساعة ونصف. نسبة القرب بتطلع عالية دايماً لأن الذهب حركته صغيرة مقارنة بسعره، "
            "فاحكم بالفرق بالفلوس.</small></div>")

def replay(px, gold, name, w):
    """يعيد توقع آخر ساعات تداول حقيقية: النموذج يتدرب على ما قبلها، وكل توقع يرى ما كان متاحاً وقتها فقط"""
    ends = gold.index + BAR
    hours = [t for t in ends[ends.minute == 0] if t-BAR in gold.index][-12:]
    if not hours: return ""
    X, y, ok = build(px, 2)
    train = ok & (X.index < hours[0]-2*HOUR)
    model = MODELS[name](X[train], y[train])
    rows = []
    for t in hours:
        made = t-HOUR; k1 = made-BAR; k0 = k1-2*BAR   # آخر سعر ذهب متاح متأخر حوالي 10 دقائق
        if k1 not in X.index or k0 not in gold.index: continue
        pred = float(gold[k0]*np.exp(w*model(X.loc[[k1]])[0]))
        past = np.log(gold[:k0]).diff().dropna().iloc[-576:]
        width = 1.2816*float(past.std()/np.sqrt(5))*60**.5
        rows.append((t, pred, float(gold[t-BAR]), float(gold[k0]), width))
    if not rows: return ""
    err = np.mean([abs(p-r) for _, p, r, _, _ in rows])
    naive = np.mean([abs(n-r) for _, _, r, n, _ in rows])
    hits = sum(p*np.exp(-d) <= r <= p*np.exp(d) for _, p, r, _, d in rows)
    body = "".join(
        f"<tr><td>{t.tz_convert('Africa/Cairo'):%d/%m %H:%M}</td><td class='gold'>{money(p)}</td><td>{money(r)}</td>"
        f"<td>{money(abs(p-r))} {'أعلى' if p>r else 'أقل'}</td><td>{100*(1-abs(p-r)/r):.2f}%</td>"
        f"<td>{'✅' if p*np.exp(-d) <= r <= p*np.exp(d) else '❌'}</td></tr>" for t, p, r, _, d in reversed(rows))
    print("replay", len(rows), "err", round(float(err), 2), "naive", round(float(naive), 2), "hits", int(hits))
    return ("<div class='c'><h3>🔁 اختبار على آخر ساعات تداول حقيقية</h3>"
            f"<p>متوسط فرق توقعنا: <strong>{money(err)}</strong> — لو قلنا \"السعر مش هيتغير\": <strong>{money(naive)}</strong>"
            f" — داخل المدى: <strong>{hits} من {len(rows)}</strong></p>"
            "<div class='x'><table><tr><th>الساعة (القاهرة)</th><th>توقعنا</th><th>اللي حصل</th><th>الفرق (توقعنا)</th>"
            f"<th>القرب</th><th>داخل المدى؟</th></tr>{body}</table></div>"
            "<small>أسعار حقيقية، لكن التوقعات محسوبة الآن بأثر رجعي (كأننا قبل كل ساعة بساعة)، وليست مسجلة وقتها. "
            "السجل الحي في الجدول المنفصل.</small></div>")

def run():
    px, daily = real_data()
    gold = px[GOLD].dropna()
    gold = gold.iloc[:-1]; px.loc[px.index > gold.index[-1], GOLD] = np.nan
    gap = int((px.index > gold.index[-1]).sum()); h = min(max(gap, 1), 6)
    # وقت قفل الذهب تستمر أسواق مثل البيتكوين، فنقص البيانات بعد آخر سعر ذهب بنصف ساعة
    px = px.loc[:gold.index[-1] + pd.Timedelta("30min")]
    X, y, ok = build(px, h)
    v = volatility(y.where(ok).fillna(0), h)
    stats, lo, hi = walk_forward(X[ok], y[ok], v[ok], h)
    model = MODELS[stats["model"]](X[ok], y[ok])
    f = lambda Z: stats["w"]*model(Z)
    base = px[GOLD].ffill().shift(h)
    if gap: base.loc[base.index > gold.index[-1]] = gold.iloc[-1]
    pred = pd.Series(f(X), index=X.index)
    est = (base*np.exp(pred)).iloc[-36:].dropna()
    lower, upper = est*np.exp(lo*v[est.index]), est*np.exp(hi*v[est.index])
    stale = gap == 0 or gap > 6 or (pd.Timestamp.now(tz="UTC")-px.index[-1] > pd.Timedelta("30min"))
    useful = stats["skill"] > 0 and stats["acc"] > stats["major"] and not stale
    verdict = ("النموذج تفوق على التخمين في الاختبار التاريخي" if useful else
               "تحذير: لا توجد أفضلية مثبتة الآن (السوق مغلق/البيانات قديمة/النموذج لا يتفوق على التخمين)")
    # نطاق التاريخ: توزيع تحركات الذهب التاريخية، بدون ادعاء معرفة الاتجاه
    ld = np.log(daily.values[-1260:])
    q = [[float(np.exp(v)) for v in np.quantile(ld[k:]-ld[:-k], [.1,.5,.9]) ] for k in range(1, 253)]
    q = [[a/m, 1, b/m] for a, m, b in q]   # توسيط النطاق حول السعر الحالي
    price = float(gold.iloc[-1])
    diff = est.iloc[-1]-price
    now = float(est.iloc[-1])
    def table(title, series, steps):
        lg = np.log(np.asarray(series, float)); rows = ""
        for label, k in steps:
            m = lg[k:]-lg[:-k]; a, mid, b = np.quantile(m, [.1, .5, .9])
            rows += (f"<tr><td>{label}</td><td class='gold'>{money(now)}</td>"
                     f"<td>{money(now*np.exp(a-mid))}</td><td>{money(now*np.exp(b-mid))}</td></tr>")
        return (f"<div class='c'><h3>{title}</h3><table><tr><th>بعد</th><th>السعر المرجّح</th>"
                f"<th>أدنى محتمل</th><th>أعلى محتمل</th></tr>{rows}</table></div>")
    # كل ساعة تداول = 12 شمعة من فئة 5 دقائق
    hours = table("جدول الساعات (ساعات تداول)", gold, [(n, h_*12) for n, h_ in
            [("ساعة",1),("ساعتين",2),("3 ساعات",3),("4 ساعات",4),("6 ساعات",6),("10 ساعات",10),("12 ساعة",12)]])
    days = table("جدول الأيام (أيام تداول)", daily.values[-1260:],
            [("يوم",1),("يومين",2),("3 أيام",3),("أسبوع",5),("أسبوعين",10),("شهر",21),("3 شهور",63),("6 شهور",126),("سنة",252)])
    sig = float(np.diff(np.log(gold.values))[-576:].std()/np.sqrt(5))  # تقلب الدقيقة الواحدة
    clock = ("<div class='c'><h3>⏰ الساعات الجاية</h3><p id='clk'></p><div id='live' class='hrs'></div>"
             "<small>الخط تحت كل ساعة هو اتساع المدى: كل ما الساعة أبعد، التأكد أقل.</small></div>")
    clock += f"""<script>
(()=>{{const P={now},S={sig};
const f=(t,o)=>new Date(t).toLocaleString("ar-EG-u-nu-latn",{{timeZone:"Africa/Cairo",...o}});
const ny=new Intl.DateTimeFormat("en-US",{{timeZone:"America/New_York",weekday:"short",hour:"numeric",hourCycle:"h23"}});
// سوق عقود الذهب: مغلق من الجمعة 5م إلى الأحد 6م، وساعة يومياً من 5م (نيويورك)
const open=t=>{{const o=Object.fromEntries(ny.formatToParts(t).map(x=>[x.type,x.value])),d=o.weekday,h=+o.hour;
return !(d=="Sat"||(d=="Fri"&&h>=17)||(d=="Sun"&&h<18)||h==17)}};
function tick(){{const n=Date.now();let rows="",t=(Math.floor(n/36e5)+1)*36e5;
document.getElementById("clk").textContent="الآن: "+f(n,{{weekday:"long",hour:"numeric",minute:"2-digit",second:"2-digit"}})+(open(n)?" — السوق مفتوح":" — السوق مغلق");
for(let i=0;i<6;i++,t+=36e5){{let m=0;for(let u=n;u<t;u+=6e4)if(open(u))m+=Math.min(1,(t-u)/6e4);
const w=1.2816*S*Math.sqrt(m),sec=Math.floor((t-n)/1000),left=Math.floor(sec/3600)+":"+String(Math.floor(sec/60)%60).padStart(2,"0")+":"+String(sec%60).padStart(2,"0");
const lo=m_(P*Math.exp(-w)),hi=m_(P*Math.exp(w)),W=Math.min(100,w/(1.2816*S*Math.sqrt(360))*100);
rows+=`<div class="h ${{open(t-1)?"":"off"}}"><span>${{f(t,{{hour:"numeric",minute:"2-digit"}})}}</span>`+(open(t-1)?`<strong>${{m_(P)}}</strong><small>من ${{lo}} إلى ${{hi}}</small><i><u style="width:${{W}}%"></u></i>`:`<strong>😴</strong><small>السوق مغلق</small>`)+`<small dir="ltr">⏳ ${{left}}</small></div>`}}
document.getElementById("live").innerHTML=rows;
let x=(Math.floor(n/36e5)+1)*36e5,k=0;while(!open(x-1)&&k++<100)x+=36e5;
const soon=x-n<=12*36e5&&open(n);let m=0;for(let u=n;u<x;u+=6e4)if(open(u))m+=Math.min(1,(x-u)/6e4);const w=1.2816*S*Math.sqrt(m);
document.getElementById("htitle").textContent=soon?"🎯 توقعنا لسعر "+UNAME+" الساعة "+f(x,{{hour:"numeric",minute:"2-digit"}}):"😴 السوق مقفول دلوقتي — آخر تقدير للسعر";
document.getElementById("prog").style.width=(soon?(n%36e5)/36e4:0)+"%";
document.getElementById("hprice").textContent=m_(P)+" "+USIGN;
document.getElementById("hrange").textContent=soon?"غالباً (8 من 10) هيكون بين "+m_(P*Math.exp(-w))+" و "+m_(P*Math.exp(w)):"التوقعات بالساعة ترجع مع فتح السوق"}}
tick();setInterval(tick,1000)}})();
</script>"""
    record = track(gold, now, sig, not stale)
    record += replay(px, gold, stats["model"], stats["w"])
    hero = f"<div class='c hero'><small>آخر تحديث للبيانات: {pd.Timestamp.now(tz='Africa/Cairo'):%d/%m %H:%M} بتوقيت القاهرة — تجربة تعليمية وليست نصيحة استثمارية</small><div id='htitle'>...</div><b id='hprice' class='gold'></b><div id='hrange'></div><div class='bar'><u id='prog'></u></div><small>الشريط بيتملي كل ما الساعة تقرّب</small></div>"
    tables = clock + hours + days + "<div class='c warn'>السعر المرجّح ثابت عمداً: لا يوجد اتجاه مثبت للمستقبل. المفيد هو المدى، وهو يتسع كلما بعدت المدة (احتمال تقريبي 80%).</div>"
    good = "ok" if useful else "warn"
    rate = egp_rate()
    intl21 = now/31.1034768*.875*rate if rate else None
    loc = local_price(intl21)
    if loc:   # سعر الدولار الضمني: يجعل عيار 21 المحسوب = سعر الصاغة الفعلي، فتتحرك كل الأرقام معه
        rate_used = loc["g21"]/(.875*now/31.1034768)
        stamp = pd.Timestamp.now(tz="Africa/Cairo")
        info = (f"<p class='note'>✅ سعر حقيقي: عيار 21 = <strong>{loc['g21']:,.0f} جنيه</strong> حسب {' + '.join(loc['sources'])} "
                f"(جُلب {stamp:%d/%m %H:%M} القاهرة). باقي الأعيرة والتوقعات محسوبة بنفس نسبة السوق المصري إلى العالمي، "
                f"وتتحرك مع الذهب العالمي. سعر محل الصاغة قد يختلف بالمصنعية.</p>")
    elif rate:
        rate_used = rate
        info = (f"<p class='note'>⚠️ تعذر جلب سعر الصاغة الفعلي، فالسعر محسوب من العالمي وسعر الدولار {rate:,.2f} (Yahoo)، "
                "وقد يقل أو يزيد عن السوق المصري.</p>")
    else:
        rate_used = None; info = "<p class='note'>سعر الدولار والسعر المحلي غير متاحين الآن، فالأسعار بالدولار للأونصة.</p>"
    rate = rate_used
    units = ("<div class='units'><button data-unit='21'>جرام 21</button><button data-unit='24'>جرام 24</button>"
             "<button data-unit='18'>جرام 18</button><button data-unit='oz'>أونصة $</button></div>" + info)
    html = f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap" rel="stylesheet">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>لوحة الذهب</title>
<style>
*{{box-sizing:border-box}}html{{background:#0b1026}}body{{margin:0;min-height:100vh;font-family:Cairo,"Segoe UI",Tahoma,Arial;color:#f8fafc;background:linear-gradient(135deg,#0b1026,#241246 50%,#06302f);padding:20px}}
body:before,body:after{{content:"";position:fixed;width:420px;height:420px;border-radius:50%;filter:blur(90px);opacity:.45;z-index:-1;animation:m 14s ease-in-out infinite alternate}}
body:before{{background:#f59e0b;top:-120px;right:-80px}}body:after{{background:#06b6d4;bottom:-140px;left:-100px;animation-delay:-7s}}
@keyframes m{{to{{transform:translate(60px,50px) scale(1.15)}}}}@media(prefers-reduced-motion:reduce){{body:before,body:after{{animation:none}}}}
main{{max-width:980px;margin:auto}}h1{{font-size:1.7em;background:linear-gradient(90deg,#fde68a,#f59e0b);-webkit-background-clip:text;color:transparent}}
.c{{background:#ffffff12;border:1px solid #ffffff2e;border-radius:22px;padding:18px;margin:14px 0;backdrop-filter:blur(18px) saturate(150%);-webkit-backdrop-filter:blur(18px) saturate(150%);box-shadow:0 10px 36px #0006,inset 0 1px 0 #ffffff30}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}}.g .c{{margin:0}}
b{{display:block;font-size:2em;margin:6px 0;direction:ltr;text-align:right}}.gold{{color:#fcd34d}}small{{color:#cbd5e1}}
.ok{{border-color:#34d399aa}}.warn{{border-color:#fb923caa;background:#fb923c1f}}
svg{{width:100%}}text{{font-size:11px;fill:#cbd5e1}}h3{{margin-top:0}}.hero>small{{display:block;margin-bottom:8px;font-size:.75em}}.hero{{text-align:center;font-size:1.15em;border-color:#fcd34d88}}.hero b{{font-size:3.2em;text-align:center}}summary{{cursor:pointer}}.x{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;text-align:center}}td,th{{padding:10px 4px;border-bottom:1px solid #ffffff1c}}th{{color:#cbd5e1;font-weight:normal}}td.gold{{font-weight:bold}}
input{{padding:12px;font-size:1em;border-radius:12px;border:1px solid #ffffff40;background:#ffffff18;color:#fff;color-scheme:dark}}
.c{{transition:transform .35s,box-shadow .35s,border-color .35s}}.c:hover{{transform:translateY(-3px);border-color:#fde68a66;box-shadow:0 18px 44px #0008,inset 0 1px 0 #ffffff40}}
.draw{{stroke-dasharray:1;animation:draw 1.8s ease-out both}}@keyframes draw{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
.glow{{filter:drop-shadow(0 0 6px #f59e0baa)}}.fade{{animation:fade 2s both}}@keyframes fade{{from{{opacity:0}}}}
.pulse{{transform-box:fill-box;transform-origin:center;animation:p 1.6s ease-out infinite}}@keyframes p{{from{{opacity:.8}}to{{opacity:0;transform:scale(3.5)}}}}
@keyframes up{{from{{opacity:0;transform:translateY(18px)}}}}
section{{display:none}}section.on{{display:block;animation:up .45s cubic-bezier(.2,.8,.2,1) both}}
nav{{position:sticky;top:10px;z-index:9;display:flex;gap:6px;padding:7px;border-radius:20px;background:#17143aCC;border:1px solid #ffffff2e;backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px)}}
nav a{{flex:1;display:flex;justify-content:center;align-items:center;gap:6px;padding:10px 4px;border-radius:14px;color:#e2e8f0;text-decoration:none;transition:background .3s,color .3s}}
nav a:hover{{background:#ffffff1c}}nav a.on{{background:linear-gradient(90deg,#fde68a,#f59e0b);color:#241246;font-weight:800}}
@media(max-width:600px){{nav{{position:fixed;top:auto;bottom:10px;left:10px;right:10px}}nav a{{flex-direction:column;gap:0;font-size:.8em;padding:6px 2px}}main{{padding-bottom:90px}}}}
.hrs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px}}
.h{{display:flex;flex-direction:column;align-items:center;gap:4px;padding:14px 8px;border-radius:18px;background:#ffffff10;border:1px solid #ffffff24;transition:transform .4s cubic-bezier(.2,.8,.2,1),background .4s}}
.h:hover{{transform:translateY(-5px) scale(1.03);background:#ffffff22}}.h strong{{font-size:1.5em;color:#fcd34d}}.off{{opacity:.55}}
.h i,.bar{{display:block;width:100%;height:6px;border-radius:9px;background:#ffffff1c;overflow:hidden}}.bar{{margin:14px auto 4px;max-width:420px}}
u{{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#22d3ee,#fbbf24);transition:width 1s linear;text-decoration:none}}
#tip{{text-align:center;min-height:2em;color:#fde68a}}#ch{{touch-action:pan-y;cursor:crosshair}}#vl,#vd{{transition:all .15s ease-out}}
main{{transition:opacity .5s}}.c:hover{{transform:none!important}}
@media(max-width:600px){{body{{padding:12px}}.x table{{font-size:.82em}}.x td:nth-child(5),.x th:nth-child(5){{display:none}}#ch text{{font-size:22px}}}}
.seen *{{animation-duration:0s!important;animation-delay:0s!important}}.seen .pulse{{animation-duration:1.6s!important}}
@media(prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
.units{{display:flex;gap:6px;margin:12px 0 0}}.units button{{flex:1;font:inherit;color:#e2e8f0;padding:9px 4px;border-radius:14px;border:1px solid #ffffff2e;background:#ffffff12;cursor:pointer;transition:background .3s}}
.units button.on{{background:#fde68a;color:#241246;font-weight:800}}.note{{font-size:.75em;color:#cbd5e1;margin:8px 4px}}
</style><script>const RATE={rate or 0};let UNIT="21";try{{UNIT=localStorage.unit||"21"}}catch(e){{}}
if(!RATE||!["21","24","18","oz"].includes(UNIT))UNIT=RATE?"21":"oz";
const FACTOR=UNIT=="oz"?1:RATE/31.1034768*(+UNIT/24),USIGN=UNIT=="oz"?"$":"جنيه",UNAME=UNIT=="oz"?"الأونصة":"جرام عيار "+UNIT;
function m_(v){{const x=v*FACTOR,d=Math.abs(x)>=1000?0:1;return x.toLocaleString("en-US",{{minimumFractionDigits:d,maximumFractionDigits:d}})}}
</script><script>try{{if(sessionStorage.s)document.documentElement.className="seen";sessionStorage.s=1}}catch(x){{}}</script><main><h1>✨ لوحة الذهب</h1>
<nav><a href="#home"><span>🏠</span>الرئيسية</a><a href="#next"><span>⏰</span>التوقعات</a><a href="#results"><span>📋</span>النتائج</a><a href="#accuracy"><span>🎯</span>الدقة</a></nav>
{units}
<section id="p-home">
{hero}
<div class="c {good}">{verdict}</div>
<div class="c"><h3>📈 المنحنى (آخر 3 ساعات)</h3>{svg(gold, est, lower, upper)}<small>⚪ السعر المنشور &nbsp; 🟡 تقديرنا &nbsp; 🔵 المدى المحتمل</small></div>
</section>
<section id="p-next">
{clock}
<div class="c"><h3>📅 اختار تاريخ</h3><input type="date" id="d"><p id="r"></p><small>مدى تقلب تاريخي حول السعر الحالي، وليس توقعاً للاتجاه.</small></div>
{hours}{days}<div class='c warn'>السعر المرجّح ثابت لأن مفيش اتجاه مثبت للمستقبل؛ المفيد هو المدى.</div>
</section>
<section id="p-results">
{record}
</section>
<section id="p-accuracy">
<div class="g"><div class="c">آخر سعر منشور<b>{money(price)}</b><small dir="ltr">{gold.index[-1]:%Y-%m-%d %H:%M} UTC</small></div>
<div class="c">التقدير الآن<b class="gold">{money(est.iloc[-1])}</b><small>الفرق: <span dir="ltr">{money(diff)}</span></small></div>
<div class="c">نطاق 80%<b style="font-size:1.4em">{money(lower.iloc[-1])} – {money(upper.iloc[-1])}</b><small>يتسع مع زيادة التقلب</small></div></div>
<div class="g" style="margin-top:14px"><div class="c">صحة الاتجاه<b>{stats["acc"]:.1%}</b><small>تخمين الأغلبية: {stats["major"]:.1%}</small></div>
<div class="c">تحسن الخطأ عن "لا تغيير"<b>{stats["skill"]:+.1%}</b><small>الموجب أفضل</small></div>
<div class="c">إصابة نطاق 80%<b>{stats["cover"]:.1%}</b><small>المطلوب قريب من 80%</small></div>
<div class="c">النموذج المختار<b>{stats["model"]}</b><small>وزنه {stats["w"]:.0%} — اختبارات: {stats["n"]}</small></div></div>
<div class="c"><h3>الأرقام دي معناها إيه؟</h3>دي دقة تقدير السعر <strong>الحالي</strong> المتأخر نشره، في اختبار على الماضي. دقة توقع الساعة الجاية تشوفها في صفحة النتائج.</div>
</section></main>
<script>const q={json.dumps(q)},p={price},s=new Date("{gold.index[-1]:%Y-%m-%d}");
d.onchange=()=>{{let e=new Date(d.value),n=0,c=new Date(s);while(c<e&&n<=252){{c.setUTCDate(c.getUTCDate()+1);if(c.getUTCDay()%6)n++}}
r.textContent=(n<1||n>252)?"اختر تاريخاً مستقبلياً خلال سنة":"باحتمال تقريبي 80%: من "+m_(p*q[n-1][0])+" إلى "+m_(p*q[n-1][2])+" "+USIGN}};
const secs=[...document.querySelectorAll("section")],links=[...document.querySelectorAll("nav a")];
function show(){{let id=location.hash.slice(1);if(!document.getElementById("p-"+id))id="home";
secs.forEach(x=>x.classList.toggle("on",x.id=="p-"+id));links.forEach(a=>a.classList.toggle("on",a.hash=="#"+id))}}
addEventListener("hashchange",()=>{{document.documentElement.className="";show();scrollTo(0,0)}});show();
try{{d.value=localStorage.d||"";if(d.value)d.onchange()}}catch(x){{}}
d.addEventListener("change",()=>{{try{{localStorage.d=d.value}}catch(x){{}}}})</script><script>
const ch=document.getElementById("ch"),P2=JSON.parse(ch.dataset.p),vl=document.getElementById("vl"),vd=document.getElementById("vd"),tip=document.getElementById("tip");
ch.onpointermove=ch.onpointerdown=e=>{{const r=ch.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*900;
const q=P2.reduce((a,c)=>Math.abs(c[0]-x)<Math.abs(a[0]-x)?c:a);vl.setAttribute("x1",q[0]);vl.setAttribute("x2",q[0]);vd.setAttribute("cx",q[0]);vd.setAttribute("cy",q[1]);vl.style.opacity=vd.style.opacity=1;
tip.textContent="الساعة "+q[2]+" — تقديرنا "+m_(q[3])+(q[4]===null?" — السعر لسه مانزلش":" — المنشور "+m_(q[4]))}};
document.querySelectorAll("[data-u]").forEach(x=>x.textContent=m_(+x.dataset.u));
document.querySelectorAll("[data-unit]").forEach(x=>{{x.classList.toggle("on",x.dataset.unit==UNIT);x.onclick=()=>{{try{{localStorage.unit=x.dataset.unit}}catch(e){{}}location.reload()}}}});
setTimeout(()=>{{document.querySelector("main").style.opacity=.35;setTimeout(()=>location.reload(),500)}},60000);
</script></html>"""
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(verdict, stats)

if __name__ == "__main__":
    first = True
    while True:
        try:
            run()
            if first and "--once" not in sys.argv: webbrowser.open(OUT.resolve().as_uri()); first = False
        except Exception as e:
            print("خطأ:", repr(e))
            if "--once" in sys.argv: raise
        if "--once" in sys.argv: break
        time.sleep(60)
