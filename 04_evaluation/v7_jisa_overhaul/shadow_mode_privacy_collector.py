"""Privacy-Preserving Non-Blocking Shadow-Mode WAF Mirror Daemon for Live University/Enterprise Traffic (PDPA/GDPR Safe)."""
import hashlib, json, os, re, sys, time, urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
from cascade_sql_engine_v5 import CascadeSQLEngineV5

SALT = os.environ.get("SHADOW_ANONYMIZER_SALT", "ROTATING_EPHEMERAL_SALT_CHANGE_IN_PROD")
PII_EMAIL_RX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PII_DIGITS_RX = re.compile(r"\b\d{6,16}\b")

def anonymize_structural_signature(val: str) -> str:
    s = PII_EMAIL_RX.sub("<EMAIL>", val)
    s = PII_DIGITS_RX.sub("<NUM>", s)
    return s[:256]

def start_shadow_daemon(host: str = "127.0.0.1", port: int = 19090, log_path: str = "shadow_audit_anonymized.jsonl") -> None:
    eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
    out_f = Path(log_path)

    class ShadowMirrorHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args): return
        def do_POST(self):
            clen = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(clen).decode("utf-8", errors="replace")
            t0 = time.perf_counter_ns()
            params = urllib.parse.parse_qsl(raw, keep_blank_values=True)
            flagged = False
            route = "fast_benign"
            for _, v in (params or [("body", raw)]):
                r = eng.inspect(f"SELECT 1 WHERE x = '{v}'", dialect="postgresql")
                if int(r["pred"]) == 1:
                    flagged = True; route = r["route"]; break
            dt_ms = round((time.perf_counter_ns() - t0) / 1e6, 4)
            rec = {
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "req_sha256_salted": hashlib.sha256((SALT + raw).encode("utf-8")).hexdigest()[:24],
                "would_block": flagged,
                "route": route,
                "latency_ms": dt_ms,
                "redacted_preview": anonymize_structural_signature(raw) if flagged else None,
            }
            with out_f.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.send_response(204)
            self.end_headers()

    ThreadingHTTPServer((host, port), ShadowMirrorHandler).serve_forever()

if __name__ == "__main__":
    start_shadow_daemon()


# === V8_STRICT_ZERO_PII_ANON ===
_V8_SQL_WHITELIST = frozenset({
    "SELECT", "UNION", "ALL", "FROM", "WHERE", "AND", "OR", "NOT", "NULL",
    "INSERT", "UPDATE", "DELETE", "DROP", "EXEC", "DECLARE", "WAITFOR", "DELAY",
    "SLEEP", "BENCHMARK", "PG_SLEEP", "CASE", "WHEN", "THEN", "ELSE", "END",
    "HAVING", "GROUP", "ORDER", "BY", "LIMIT", "CAST", "CONVERT", "BETWEEN", "LIKE", "RLIKE",
})
_V8_WORD_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)

def anonymize_structural_signature(val: str) -> str:
    def _sub(m: re.Match) -> str:
        tok = m.group(0)
        up = tok.upper()
        if up in _V8_SQL_WHITELIST:
            return up
        return "N" if tok.isdigit() else "W"
    out = _V8_WORD_RE.sub(_sub, str(val))
    out = re.sub(r"\s+", " ", out).strip()
    return out[:96]

