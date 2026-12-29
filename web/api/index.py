from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import json, re, io
import numpy as np
import pandas as pd

FEATURES = ['Open','High','Low','Close','Volume','SMA_10','SMA_50','RSI','Return']
def forest_score(x,y,sample):
    # Bootstrap ensemble of randomized CART trees; depth and leaf size constrain overfitting.
    rng = np.random.default_rng(42)
    def tree(a,b,depth):
        p = float(b.mean())
        if depth >= 5 or len(b) < 12 or p in (0.0,1.0):
            return p
        best = None
        best_gain = 0.0
        for f in rng.choice(a.shape[1],size=3,replace=False):
            for cut in np.unique(np.quantile(a[:,f],[.2,.4,.6,.8])):
                mask = a[:,f] <= cut
                n = int(mask.sum())
                if n < 5 or len(b)-n < 5: continue
                pl = float(b[mask].mean()); pr = float(b[~mask].mean())
                gain = p*(1-p) - (n*pl*(1-pl)+(len(b)-n)*pr*(1-pr))/len(b)
                if gain > best_gain:
                    best_gain = gain; best = f,cut,mask
        if best is None: return p
        f,cut,mask = best
        return tree(a[mask],b[mask],depth+1) if sample[f] <= cut else tree(a[~mask],b[~mask],depth+1)
    scores=[]
    for _ in range(60):
        ix=rng.integers(0,len(y),size=len(y))
        scores.append(tree(x[ix],y[ix],0))
    return float(np.mean(scores))

def analyze(df, symbol, source, currency='quote units'):
    df = df.copy()
    if not all(c in df.columns for c in FEATURES[:5]):
        raise ValueError('Missing OHLCV columns.')
    df = df[FEATURES[:5]].apply(pd.to_numeric, errors='coerce').sort_index()
    df = df[~df.index.duplicated(keep='last')].dropna()
    df = df[(df.Close > 0) & (df.Open > 0) & (df.Low > 0) & (df.High >= df.Low) & (df.Volume >= 0)]
    if len(df) < 100:
        raise ValueError('At least 100 valid daily observations are needed.')
    df['SMA_10'] = df.Close.rolling(10).mean()
    df['SMA_50'] = df.Close.rolling(50).mean()
    delta = df.Close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI'] = (100 - 100/(1 + gain/loss.replace(0,np.nan))).where(loss > 0, 100).where((gain+loss)>0,50)
    df['Return'] = df.Close.pct_change()
    x = df[FEATURES].replace([np.inf,-np.inf],np.nan)
    valid = x.dropna()
    if len(valid) < 50 or valid.index[-1] != df.index[-1]:
        raise ValueError('Insufficient usable indicators.')
    future = df.Close.shift(-1)
    train = valid.loc[valid.index.intersection(future.dropna().index)]
    y = (future.loc[train.index] > df.Close.loc[train.index]).astype(int)
    if y.nunique() < 2:
        raise ValueError('Both rising and non-rising sessions are required to fit the model.')
    prob = forest_score(train.to_numpy(dtype=float),y.to_numpy(dtype=float),valid.iloc[-1].to_numpy(dtype=float))
    model_label = 'Ticker-specific lightweight random forest'
    v = valid.iloc[-1]
    series = df.Close.iloc[-180:]
    return dict(symbol=symbol,source=source,currency=currency,date=str(df.index[-1])[:10],observations=len(df),price=float(v.Close),change=float(v.Return*100),sma10=float(v.SMA_10),sma50=float(v.SMA_50),rsi=float(v.RSI),up=prob,model=model_label,history=[dict(date=str(k)[:10],close=float(p)) for k,p in series.items()])

def live(symbol,period):
    import yfinance as yf
    ticker=yf.Ticker(symbol)
    df=ticker.history(period=period,interval='1d',auto_adjust=True,timeout=12)
    if df.empty: raise ValueError('Market provider returned no data. Check the ticker or upload historical CSV.')
    try: currency=ticker.history_metadata.get('currency') or 'quote units'
    except Exception: currency='quote units'
    return analyze(df,symbol,'Yahoo Finance historical daily data',currency)

HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Stock Analysis AI • Nikhil Kumar</title><style>
*{box-sizing:border-box}body{margin:0;background:#0b1120;color:#edf3fd;font:15px system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:32px 24px}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #26344b;padding-bottom:20px}h1{font-size:32px;letter-spacing:-1px;margin:0}h2{font-size:18px;margin:0 0 14px}p,.muted{color:#9eafc8}a{color:#67e5cf}form,.panel,.metric{border:1px solid #26344b;background:#121d31;border-radius:14px;padding:20px;margin-top:16px}form{display:flex;flex-wrap:wrap;gap:12px;align-items:end}label{display:grid;gap:7px;color:#bdcbe0}input,select,button{font:inherit;border-radius:8px;padding:11px 13px;border:1px solid #344863;background:#0b1425;color:#fff}button{background:#36c4ac;color:#061d1b;font-weight:700;cursor:pointer;border:0}button:disabled{opacity:.5}small{color:#9eafc8}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.metric strong{display:block;font-size:25px;margin:10px 0 0}.split{display:grid;grid-template-columns:2fr 1fr;gap:16px}.progress{height:12px;background:#354359;border-radius:8px;overflow:hidden}.progress span{display:block;background:#36c4ac;height:100%}canvas{width:100%;height:280px}#status{min-height:22px;color:#a7cada}footer{margin-top:28px;border-top:1px solid #26344b;padding-top:16px;color:#9eafc8}@media(max-width:750px){.grid{grid-template-columns:1fr 1fr}.split{grid-template-columns:1fr}header{align-items:start;gap:10px;flex-direction:column}main{padding:20px 14px}h1{font-size:27px}}
</style></head><body><main><header><div><h1>Stock Analysis AI</h1><p style="margin:6px 0 0">Market intelligence · Machine learning</p></div><a href="https://github.com/viRAJ357/STOCK_ANLYSIS-AI">GitHub project ↗</a></header>
<form id="query"><label>Stock ticker<input id="ticker" value="RELIANCE.NS" required maxlength="20" placeholder="AAPL or TCS.NS"></label><label>History<select id="period"><option value="1y">1 year</option><option value="2y">2 years</option><option value="5y">5 years</option></select></label><button id="run">Analyze stock</button></form>
<p id="status" role="status">Enter a ticker to retrieve historical market data.</p>
<section id="result" hidden><div id="meta" class="muted"></div><div class="grid"><div class="metric">Last adjusted close<strong id="price"></strong><small id="change"></small></div><div class="metric">RSI (14)<strong id="rsi"></strong></div><div class="metric">SMA (10)<strong id="sma10"></strong></div><div class="metric">SMA (50)<strong id="sma50"></strong></div></div><div class="split"><div class="panel"><h2>Historical closing prices</h2><canvas id="chart" aria-label="Historical closing price chart"></canvas><small id="dates"></small></div><div class="panel"><h2>Next-session model score</h2><strong id="direction" style="font-size:28px"></strong><p id="prob"></p><div class="progress"><span id="bar"></span></div><p id="model"></p><small>This score is not measured accuracy or a guaranteed market outcome.</small></div></div></section>
<div class="panel"><h2>Analyze your own market data</h2><p>Upload a CSV with Date, Open, High, Low, Close, Volume columns (at least 100 daily observations).</p><input type="file" id="csv" accept=".csv,text/csv"><button id="upload" type="button">Analyze CSV</button></div>
<div class="panel"><h2>Hypothetical return calculator</h2><div style="display:flex;gap:12px;flex-wrap:wrap"><label>Initial amount<input type="number" min="0" id="amount" value="10000"></label><label>Assumed change (%)<input type="number" min="-100" id="return" value="5"></label></div><p id="scenario"></p></div><footer>Developed by Nikhil Kumar · Educational research project. Not investment advice. Market data can be delayed or unavailable.</footer></main><script>
const $=id=>document.getElementById(id);let records=[];function fmt(n){return Number(n).toLocaleString(undefined,{maximumFractionDigits:2})}
function draw(){if(!records.length)return;const c=$('chart'),w=c.clientWidth,h=280,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);const vals=records.map(x=>x.close),lo=Math.min(...vals),hi=Math.max(...vals),range=hi-lo||1,pad=42;ctx.font='12px system-ui';for(let i=0;i<=4;i++){let y=20+(h-45)*i/4;ctx.strokeStyle='#28364b';ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-10,y);ctx.stroke();ctx.fillStyle='#9eafc8';ctx.fillText(fmt(hi-range*i/4),0,y+4)}ctx.strokeStyle='#36c4ac';ctx.lineWidth=2.3;ctx.beginPath();vals.forEach((v,i)=>{let x=pad+(w-pad-10)*i/Math.max(vals.length-1,1),y=20+(h-45)*(hi-v)/range;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}
function show(d){$('result').hidden=false;$('meta').textContent=d.symbol+' · '+d.source+' · '+d.date+' · '+d.observations+' observations';$('price').textContent=fmt(d.price)+' '+d.currency;$('change').textContent=fmt(d.change)+'% daily change';for(let k of ['rsi','sma10','sma50'])$(k).textContent=fmt(d[k]);$('direction').textContent=d.up>=.5?'Rise':'No rise';$('prob').textContent=fmt(d.up*100)+'% model score for a rise';$('bar').style.width=(d.up*100)+'%';$('model').textContent=d.model;records=d.history;$('dates').textContent=records[0].date+' — '+records.at(-1).date;draw()}
async function execute(url,options){$('status').textContent='Analyzing data…';$('run').disabled=true;$('upload').disabled=true;$('result').hidden=true;try{const res=await fetch(url,options);const d=await res.json();if(!res.ok||d.error)throw new Error(d.error||'Analysis unavailable');show(d);$('status').textContent='Analysis complete.'}catch(e){$('status').textContent=e.message+' — no fabricated market data is shown.'}finally{$('run').disabled=false;$('upload').disabled=false}}
$('query').onsubmit=e=>{e.preventDefault();execute('/api/index?symbol='+encodeURIComponent($('ticker').value.trim())+'&period='+$('period').value)};$('upload').onclick=async()=>{const f=$('csv').files[0];if(!f||f.size>1000000){$('status').textContent='Select a CSV up to 1 MB.';return}execute('/api/index',{method:'POST',headers:{'Content-Type':'text/csv'},body:await f.text()})};function calc(){const a=Number($('amount').value),r=Number($('return').value);$('scenario').textContent=a>=0&&r>=-100?'Hypothetical ending value: '+fmt(a*(1+r/100))+' · change: '+fmt(a*r/100):'Enter a valid nonnegative amount and change of at least -100%.'} $('amount').oninput=$('return').oninput=calc;calc();window.addEventListener('resize',draw);
</script></body></html>'''

class handler(BaseHTTPRequestHandler):
    def respond(self,status,data,html=False):
        body=(data if html else json.dumps(data,allow_nan=False)).encode()
        self.send_response(status)
        self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        q=parse_qs(urlparse(self.path).query)
        if 'health' in q:return self.respond(200,{'status':'ok'})
        if 'symbol' not in q:return self.respond(200,HTML,True)
        symbol=q['symbol'][0].strip().upper()
        period=q.get('period',['1y'])[0]
        if not re.fullmatch(r'[A-Z0-9.^=\-]{1,20}',symbol) or period not in ('1y','2y','5y'):
            return self.respond(400,{'error':'Invalid ticker or history period.'})
        try:return self.respond(200,live(symbol,period))
        except ValueError as e:return self.respond(422,{'error':str(e)})
        except Exception:return self.respond(503,{'error':'Market data is currently unavailable. Try again or upload a historical CSV.'})
    def do_POST(self):
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=1000000:return self.respond(413,{'error':'CSV must be under 1 MB.'})
            df=pd.read_csv(io.BytesIO(self.rfile.read(size)),parse_dates=['Date']).set_index('Date')
            if not isinstance(df.index,pd.DatetimeIndex) or df.index.hasnans:raise ValueError('Invalid CSV dates.')
            return self.respond(200,analyze(df,'CSV','User-provided historical data'))
        except ValueError as e:return self.respond(422,{'error':str(e)})
        except Exception:return self.respond(422,{'error':'Invalid CSV. Use Date, Open, High, Low, Close, Volume.'})

if __name__=='__main__':
    HTTPServer(('127.0.0.1',8000),handler).serve_forever()
