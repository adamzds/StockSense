import os, re, json, time, getpass, pathlib, threading, webbrowser
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "gemini-3.5-flash-lite"
TIME_BUDGET = 25
PORT = 8765

DATA = json.loads((HERE / "demo_data.json").read_text())
PROMPTS = json.loads((HERE / "demo_prompts.json").read_text())
PAGE = (HERE / "StockSense_Demo.html").read_bytes()
POOL = ThreadPoolExecutor(max_workers=4)


def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def describe(r):
    return "\n".join([f"Revenue growth: {pct(r['revenue_growth'])}", f"Net margin: {pct(r['net_margin'])}",
                      f"Operating margin: {pct(r['op_margin'])}", f"Gross margin: {pct(r['gross_margin'])}",
                      f"Liabilities / assets: {pct(r['debt_to_assets'])}", f"Return on equity: {pct(r['roe'])}",
                      f"EPS growth: {pct(r['eps_growth'])}", f"Earnings yield (EPS / price): {pct(r['earnings_yield'])}",
                      f"Share price change over the previous 6 months: {pct(r['momentum_6m'])}"])


def build_prompt(y):
    ev = "\n\n".join(f"[{i}] ({p['section']}) {p['text']}" for i, p in enumerate(y["passages"], 1))
    return "\n\n".join([
        "You are an equity analyst. Rate an anonymous large US-listed company using ONLY the evidence below, as known on the day its annual report (10-K) was filed.",
        "Financial ratios from the 10-K:\n" + describe(y["ratios"]),
        f"A statistical model trained on other companies gives a {y['xgb_prob']:.0%} probability that this stock beats the S&P 500 over the next 12 months.",
        "Passages from the 10-K:\n" + (ev or "(none)"),
        """Will this stock beat the S&P 500 over the next 12 months? Give one rating:
- "Attractive" if you expect it to beat the S&P 500
- "Risky" if you expect it to underperform
- "Neutral" if the evidence is missing, too thin or contradictory
Give 2 or 3 reasons. Every reason must cite the passage numbers it relies on, like [2]; a reason based only on the ratios or the model cites [].
Reply in JSON only: {"rating": "Attractive" | "Neutral" | "Risky", "reasons": [{"text": "...", "cite": [1]}]}"""])


def parse(text, n):
    d = json.loads(text)
    if isinstance(d, list):
        d = next((x for x in d if isinstance(x, dict)), {})
    rating = str(d.get("rating", "")).strip().capitalize()
    if rating not in ("Attractive", "Neutral", "Risky"):
        raise ValueError("no valid rating")
    reasons = []
    for x in d.get("reasons") or []:
        if isinstance(x, dict):
            cite = [int(c) for c in (x.get("cite") or []) if str(c).isdigit() and 1 <= int(c) <= n]
            reasons.append({"text": str(x.get("text", "")).strip(), "cite": cite})
        elif x:
            reasons.append({"text": str(x), "cite": []})
    return rating, reasons


KEY = os.environ.get("GEMINI_API_KEY") or getpass.getpass("Gemini API key (Enter = saved answers only): ").strip()
client = None
if KEY:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=KEY)


def ask_gemini(prompt, deadline):
    last = None
    while time.time() < deadline - 2:
        try:
            r = client.models.generate_content(model=MODEL, contents=prompt,
                                               config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"))
            return r.text
        except Exception as e:
            last = e
            time.sleep(min(3, max(0, deadline - time.time() - 2)))
    raise RuntimeError(str(last)[:120] if last else "timeout")


def live_rating(t, fy):
    c = DATA["companies"][t]
    y = next(v for v in c["years"] if v["fiscal_year"] == fy)
    key = f"{t}_{fy}"
    prompt = PROMPTS[key]["prompt"] if key in PROMPTS else build_prompt(y)
    t0 = time.time()
    if client is None:
        return {"source": "saved", "note": "no API key"}
    fut = POOL.submit(ask_gemini, prompt, t0 + TIME_BUDGET)
    try:
        text = fut.result(timeout=TIME_BUDGET)
        rating, reasons = parse(text, len(y["passages"]))
        return {"source": "live", "seconds": time.time() - t0, "rating": rating, "reasons": reasons}
    except TimeoutError:
        return {"source": "saved", "note": f"no reply in {TIME_BUDGET} s"}
    except Exception as e:
        return {"source": "saved", "note": str(e)[:80]}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/api/gemini":
            q = parse_qs(u.query)
            t, fy = q.get("t", [""])[0], int(q.get("fy", ["0"])[0] or 0)
            if t not in DATA["companies"]:
                return self.send(404, b'{"source":"saved","note":"unknown ticker"}', "application/json")
            res = live_rating(t, fy)
            print(f"{t} FY{fy}: {res['source']}" + (f" in {res['seconds']:.1f} s -> {res['rating']}" if res["source"] == "live" else f" ({res.get('note')})"))
            return self.send(200, json.dumps(res).encode(), "application/json")
        self.send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"StockSense demo running at {url}  (Gemini {'live, ' + str(TIME_BUDGET) + ' s budget' if client else 'off: saved answers'})  Ctrl+C to stop")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
