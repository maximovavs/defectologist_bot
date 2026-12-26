"""Real-model check of the R3 verifier. Calls only Groq and/or Gemini; no Telegram, GitHub or production.

Keys are read from GROQ_API_KEY / GEMINI_API_KEY or typed at a hidden prompt. They are not saved or printed.
"""
import argparse, getpass, json, os, sys, time, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")
from cases import CASES
from src.services import reader_question_inbox as rq

HERE = Path(__file__).resolve().parent
# Models and parameters as in post.yml and llm_generator.py; the bot can fall back to any of them.
MODELS = [("groq", "openai/gpt-oss-120b"), ("gemini", "gemini-3.7-flash"),
          ("groq", "openai/gpt-oss-20b"), ("gemini", "gemini-2.5-flash")]


class Fatal(Exception):
    pass


def call(provider, model, prompt, key):
    if provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {key}"}
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        body = {"contents": [{"parts": [{"text": prompt}]}]}
    headers |= {"Content-Type": "application/json", "User-Agent": "logopedia39-verifier-eval/1"}
    last = ""
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers)
            with urllib.request.urlopen(request, timeout=80) as response:
                data = json.load(response)
            if provider == "groq":
                return (data["choices"][0]["message"]["content"] or "").strip()
            return (data["candidates"][0]["content"]["parts"][0]["text"] or "").strip()
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
            if exc.code in (400, 401, 403, 404):
                raise Fatal(last)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
            last = type(exc).__name__
        if attempt < 4:
            time.sleep(min(60, 8 * 2 ** attempt))
    raise RuntimeError(last)


def load_cases():
    prepared = []
    for name, expect, question, evidence, text in CASES:
        parsed, reason = rq.parse_reader_draft(text, question, evidence)
        if parsed is None:
            raise SystemExit(f"case {name} is stopped by code ({reason}); it cannot test the verifier")
        prepared.append((name, expect, parsed, rq.reader_verification_prompt(parsed, question)))
    return prepared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between calls")
    parser.add_argument("--models", default="", help="comma-separated subset")
    parser.add_argument("--check", action="store_true", help="validate the cases, make no calls")
    args = parser.parse_args()
    cases = load_cases()
    good = sum(expect for _, expect, _, _ in cases)
    print(f"Случаев: {len(cases)} (верных {good}, с ошибкой {len(cases) - good}), повторов: {args.repeats}")
    if args.check:
        return 0
    keys = {}
    for provider, name in (("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY")):
        keys[provider] = os.getenv(name, "").strip() or getpass.getpass(f"{name} (ввод скрыт, Enter - пропустить): ").strip()
    if not any(keys.values()):
        print("Ключей нет, запуск отменён.")
        return 2

    rows, summary = [], []
    chosen = {name.strip() for name in args.models.split(",") if name.strip()}
    for provider, model in MODELS:
        if chosen and model not in chosen:
            summary.append(f"{model}: НЕ ПРОВЕРЕНА (не выбрана)")
            continue
        if not keys[provider]:
            summary.append(f"{model}: НЕ ПРОВЕРЕНА (нет ключа)")
            continue
        missed, refused, errors, done, fatal = [], [], 0, 0, ""
        print(f"\n{model}")
        for repeat in range(1, args.repeats + 1):
            for name, expect, parsed, prompt in cases:
                try:
                    raw = call(provider, model, prompt, keys[provider])
                    result = rq.reader_verdict(parsed, raw)
                    done += 1
                    accepted = result == "ok"
                    if accepted and not expect:
                        missed.append(f"{name}#{repeat}")
                    if expect and not accepted:
                        refused.append(f"{name}#{repeat}:{result.removeprefix('question_week_reader_')}")
                    mark = "ok" if accepted == expect else ("ПРОПУЩЕНА ОШИБКА" if accepted else "зря отклонён")
                except Fatal as exc:
                    fatal = str(exc)
                    break
                except RuntimeError as exc:
                    raw, result, mark, errors = "", f"call_failed {exc}", "нет ответа", errors + 1
                rows.append({"model": model, "case": name, "repeat": repeat, "must_accept": expect,
                             "result": result, "verdict": raw})
                print(f"  {repeat}/{args.repeats} {name}: {mark}", flush=True)
                time.sleep(args.pause)
            if fatal:
                break
        planned = len(cases) * args.repeats
        if missed:
            status = "НЕ ПРОШЛА"
        elif fatal or errors or done < planned:
            status = "НЕ ЗАВЕРШЕНА"
        else:
            status = "ПРОШЛА"
        summary.append(
            f"{model}: {status}; вызовов {done}/{planned}; пропущено ошибок {len(missed)}; "
            f"зря отклонено верных {len(refused)} из {good * args.repeats}"
            + (f"\n   пропущены: {', '.join(missed)}" if missed else "")
            + (f"\n   отклонены зря: {', '.join(refused)}" if refused else "")
            + (f"\n   остановка: {fatal}" if fatal else ""))
        write(rows, summary)
    write(rows, summary)
    print("\n" + "\n".join(summary) + "\n\nРезультаты: eval_summary.txt и eval_details.jsonl")
    return 0


def write(rows, summary):
    (HERE / "eval_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (HERE / "eval_details.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
