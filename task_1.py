import argparse
import glob
import io
import os
import re
import sys
import time
import json
from typing import List, Dict, Iterable
from collections import defaultdict

# ------------------------- УТИЛІТИ -------------------------

def expand_files(sources: List[str]) -> List[str]:
    """Розгортає шляхи та glob-шаблони у відсортований унікальний список файлів."""
    files: List[str] = []
    for src in sources:
        matched = glob.glob(src, recursive=True)
        if not matched and os.path.isfile(src):
            matched = [src]
        for p in matched:
            if os.path.isfile(p):
                files.append(p)
    # унікалізація зі збереженням порядку + стабільне сортування
    files = sorted(list(dict.fromkeys(files)))
    return files

def chunkify(items: List[str], n_chunks: int) -> List[List[str]]:
    n = max(1, n_chunks)
    chunks = [[] for _ in range(n)]
    for i, it in enumerate(items):
        chunks[i % n].append(it)
    return [c for c in chunks if c]

def compile_patterns(keywords: List[str], ignore_case: bool, whole_word: bool) -> Dict[str, re.Pattern]:
    flags = re.IGNORECASE if ignore_case else 0
    patterns: Dict[str, re.Pattern] = {}
    for kw in keywords:
        pat = re.escape(kw)
        if whole_word:
            pat = rf"\b{pat}\b"
        patterns[kw] = re.compile(pat, flags)
    return patterns

def keywords_found_in_file(path: str, patterns: Dict[str, re.Pattern]) -> List[str]:
    """
    Читає файл та повертає список КЛЮЧОВИХ СЛІВ, які були знайдені хоча б один раз у файлі.
    Обробляє помилки читання — у разі збою повертає порожній список і пише попередження у stderr.
    """
    found = set()
    try:
        with io.open(path, "r", encoding="utf-8", errors="ignore") as f:
            # Оптимізація: якщо слово вже знайдено в цьому файлі — не шукаємо його вдруге.
            active = dict(patterns)
            for line in f:
                if not active:
                    break
                for kw, pat in list(active.items()):
                    if pat.search(line):
                        found.add(kw)
                        active.pop(kw)
    except Exception as e:
        print(f"[WARN] Cannot read {path}: {e}", file=sys.stderr)
        return []
    return list(found)

def dict_sort_lists(d: Dict[str, Iterable[str]]) -> Dict[str, List[str]]:
    return {k: sorted(list(set(v))) for k, v in d.items()}

# ------------------------- THREADING -------------------------

def run_threading(files: List[str], keywords: List[str], workers: int,
                  ignore_case: bool, whole_word: bool) -> Dict[str, List[str]]:
    """
    Повертає словник: {ключове_слово: [список_файлів]}.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    patterns = compile_patterns(keywords, ignore_case, whole_word)
    result: Dict[str, List[str]] = defaultdict(list)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(keywords_found_in_file, f, patterns): f for f in files}
        for fut in as_completed(futs):
            fpath = futs[fut]
            try:
                kws = fut.result()
                for kw in kws:
                    result[kw].append(fpath)
            except Exception as e:
                # Не даємо впасти всій програмі
                print(f"[WARN] Worker failed on {fpath}: {e}", file=sys.stderr)

    return dict_sort_lists(result)

# ------------------------- MULTIPROCESSING -------------------------

def _mp_worker(file_chunk: List[str], keywords: List[str], ignore_case: bool, whole_word: bool, out_q):
    """
    Процес-воркер: для свого чанка файлів формує частковий словник {kw: [files]} і кладе в чергу.
    """
    try:
        patterns = compile_patterns(keywords, ignore_case, whole_word)
        local: Dict[str, List[str]] = defaultdict(list)
        for f in file_chunk:
            kws = keywords_found_in_file(f, patterns)
            for kw in kws:
                local[kw].append(f)
        out_q.put(local)
    except Exception as e:
        # навіть у разі фатальної помилки повертаємо "порожній" внесок + лог
        print(f"[WARN] Process worker failed: {e}", file=sys.stderr)
        out_q.put(defaultdict(list))

def run_multiprocessing(files: List[str], keywords: List[str], workers: int,
                        ignore_case: bool, whole_word: bool) -> Dict[str, List[str]]:
    """
    Повертає словник: {ключове_слово: [список_файлів]}.
    """
    import multiprocessing as mp

    chunks = chunkify(files, max(1, workers))
    out_q: "mp.Queue" = mp.Queue()
    procs: List["mp.Process"] = []

    for chunk in chunks:
        p = mp.Process(target=_mp_worker, args=(chunk, keywords, ignore_case, whole_word, out_q))
        p.start()
        procs.append(p)

    # Агрегація з черги
    result: Dict[str, List[str]] = defaultdict(list)
    for _ in procs:
        partial = out_q.get()  # блокуюче, але процесів рівно стільки, скільки очікуємо
        for kw, paths in partial.items():
            result[kw].extend(paths)

    for p in procs:
        p.join()

    return dict_sort_lists(result)

# ------------------------- CLI та ВИМІР ЧАСУ -------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Паралельний пошук ключових слів у текстових файлах (threading/multiprocessing). "
                    "Повертає словник {ключове_слово: [файли]} та друкує час виконання."
    )
    ap.add_argument("sources", nargs="+", help="Файли або glob-шаблони (напр. data/*.txt або docs/**/*.log)")
    ap.add_argument("-k", "--keywords", nargs="+", required=True, help="Ключові слова (через пробіл)")
    ap.add_argument("--mode", choices=["threading", "multiprocessing"], default="threading",
                    help="Режим паралелізації (за замовчуванням: threading)")
    ap.add_argument("-w", "--workers", type=int, default=os.cpu_count() or 4,
                    help="К-ть потоків/процесів (за замовчуванням: число CPU)")
    ap.add_argument("--ignore-case", action="store_true", help="Ігнорувати регістр")
    ap.add_argument("--whole-word", action="store_true", help="Лишe цілі слова")
    ap.add_argument("--json", action="store_true", help="Вивести результат у форматі JSON")
    return ap.parse_args()

def main():
    args = parse_args()

    files = expand_files(args.sources)
    if not files:
        print("Не знайдено жодного файлу за вказаними шляхами/шаблонами.", file=sys.stderr)
        sys.exit(2)

    # запуск + вимір часу
    t0 = time.perf_counter()
    if args.mode == "threading":
        result = run_threading(files, args.keywords, args.workers, args.ignore_case, args.whole_word)
    else:
        result = run_multiprocessing(files, args.keywords, args.workers, args.ignore_case, args.whole_word)
    elapsed = time.perf_counter() - t0

    # Вивід часу виконання для обраної версії
    print(f"Mode: {args.mode} | Workers: {args.workers} | Elapsed: {elapsed:.3f}s")

    # Вивід словника-результату
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        # читабельний текстовий формат
        print("\nРезультат (слово -> файли):")
        if not result:
            print("  (порожньо)")
        for kw in sorted(result.keys()):
            print(f"  '{kw}':")
            for p in result[kw]:
                print(f"    - {p}")

if __name__ == "__main__":
    main()
