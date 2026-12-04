from pathlib import Path
import argparse
import concurrent.futures
import csv
import hashlib
import json
import platform
import subprocess
import threading
import time

import httpx
import psutil

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8097'
CONFIGS = {'cpu_q4': ('Q4_K_M', '0'), 'gpu_q4': ('Q4_K_M', '99'), 'gpu_q8': ('Q8_0', '99')}
CASES = [('base', 100, 128, 1), ('long_input', 3072, 128, 1), ('long_output', 100, 512, 1), ('parallel_2', 100, 128, 2), ('parallel_3', 100, 128, 3)]


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_prompts(client):
    paragraph = 'A public library stores books, maps and local records. Readers can borrow books, use computers and study in quiet rooms. The staff help visitors find reliable information. Digital catalogues describe the author, title and subject of each book. Libraries also organise lectures and reading groups. '
    text = 'Continue the following factual text in English. Write a detailed continuation.\n\n' + paragraph * 120
    tokens = client.post('/tokenize', json={'content': text, 'add_special': False}).json()['tokens']
    prompts = {str(size): tokens[:size] for size in [100, 3072]}
    for size, ids in prompts.items():
        response = client.post('/detokenize', json={'tokens': ids})
        response.raise_for_status()
        (ROOT / 'prompts' / (size + '.txt')).write_text(response.json()['content'], encoding='utf-8')
    target = ROOT / 'prompts' / 'tokens.json'
    if target.exists():
        assert json.loads(target.read_text('utf-8')) == prompts, 'tokenizer changed'
    save_json(target, prompts)
    return prompts


def request(client, prompt, output, slot, cache, barrier, events_path):
    body = {'prompt': prompt, 'n_predict': output, 'temperature': 0, 'seed': 42, 'stream': True, 'return_tokens': True, 'cache_prompt': cache, 'id_slot': slot, 'ignore_eos': True, 'repeat_penalty': 1.0, 'top_k': 1}
    if barrier:
        barrier.wait()
    start = time.perf_counter()
    started_unix = time.time()
    first = None
    last = None
    events = []
    final = None
    generated = []
    with client.stream('POST', '/completion', json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith('data: '):
                continue
            payload = line[6:]
            if payload == '[DONE]':
                continue
            value = json.loads(payload)
            elapsed = time.perf_counter() - start
            events.append({'seconds': elapsed, 'data': value})
            if value.get('error'):
                raise RuntimeError(value['error'])
            if value.get('stop'):
                final = value
            elif value.get('tokens'):
                generated.extend(value['tokens'])
                if first is None:
                    first = elapsed
                last = elapsed
    end = time.perf_counter()
    save_json(events_path, events)
    assert final is not None and first is not None and last is not None, 'incomplete stream'
    timing = final['timings']
    count = timing['predicted_n']
    assert count == output, (count, output)
    assert len(generated) == count, (len(generated), count)
    assert not final.get('truncated', False), 'context truncated'
    duration = end - start
    decode = last - first
    return {'slot': slot, 'input_tokens': len(prompt), 'output_tokens': count, 'started_unix': started_unix, 'finished_unix': started_unix + duration, 'ttft_ms': first * 1000, 'tpot_ms': decode * 1000 / (count - 1), 'latency_ms': duration * 1000, 'output_tps': (count - 1) / decode, 'end_to_end_tps': count / duration, 'server_prompt_tokens': timing.get('prompt_n'), 'server_prompt_ms': timing.get('prompt_ms'), 'server_output_tps': timing.get('predicted_per_second'), 'tokens_cached': final.get('tokens_cached'), 'stop_type': final.get('stop_type'), 'response_sha256': hashlib.sha256(json.dumps(generated).encode()).hexdigest()}


def run_group(client, process, config, case, repeat, prompt, output, parallel, cache, folder):
    done = threading.Event()
    samples = []
    def monitor():
        while not done.is_set():
            samples.append({'time': time.time(), 'rss_bytes': process.memory_info().rss})
            done.wait(0.02)
    thread = threading.Thread(target=monitor)
    thread.start()
    barrier = threading.Barrier(parallel + 1)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            jobs = [pool.submit(request, client, prompt, output, slot, cache, barrier, folder / f'{case}_{repeat}_{slot}.json') for slot in range(parallel)]
            start = time.perf_counter()
            barrier.wait()
            rows = [job.result() for job in jobs]
            elapsed = time.perf_counter() - start
    finally:
        done.set()
        thread.join()
    for row in rows:
        row.update(config=config, case=case, repeat=repeat, parallel=parallel, cache_prompt=cache)
    request_elapsed = max(row['finished_unix'] for row in rows) - min(row['started_unix'] for row in rows)
    group = {'config': config, 'case': case, 'repeat': repeat, 'parallel': parallel, 'input_tokens': len(prompt), 'output_tokens_each': output, 'wall_ms': elapsed * 1000, 'request_wall_ms': request_elapsed * 1000, 'throughput_tps': sum(r['output_tokens'] for r in rows) / request_elapsed, 'rss_peak_mib': max(s['rss_bytes'] for s in samples) / 1024**2, 'rss_before_mib': samples[0]['rss_bytes'] / 1024**2, 'rss_after_mib': samples[-1]['rss_bytes'] / 1024**2}
    save_json(folder / f'{case}_{repeat}_memory.json', samples)
    print(config, case, repeat, 'ready', round(group['wall_ms']), 'ms', flush=True)
    return rows, group


def run_config(name, repeats):
    quant, layers = CONFIGS[name]
    folder = ROOT / 'results' / name
    folder.mkdir(parents=True, exist_ok=True)
    executable = next((ROOT / 'bin').rglob('llama-server.exe'))
    model = ROOT / 'models' / f'Qwen3.5-4B-{quant}.gguf'
    command = [str(executable.relative_to(ROOT)), '-m', str(model.relative_to(ROOT)), '--host', '127.0.0.1', '--port', '8097', '-ngl', layers, '-c', '15360', '-np', '3', '-t', '8', '-tb', '8', '-b', '512', '-ub', '512', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '--cache-ram', '0', '--slots', '--no-webui', '--temp', '0', '--seed', '42']
    save_json(folder / 'command.json', command)
    log = (folder / 'server.log').open('w', encoding='utf-8')
    server = subprocess.Popen(command, executable=str(executable), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    rows = []
    groups = []
    try:
        with httpx.Client(base_url=URL, timeout=600, trust_env=False) as client:
            for i in range(240):
                if server.poll() is not None:
                    raise RuntimeError('server stopped: ' + str(folder / 'server.log'))
                try:
                    if client.get('/health', timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError('server startup timeout')
            save_json(folder / 'props.json', client.get('/props').json())
            prompts = make_prompts(client)
            request(client, prompts['100'], 16, 0, False, None, folder / 'warmup.json')
            process = psutil.Process(server.pid)
            for case, size, output, parallel in CASES:
                for repeat in range(1, repeats + 1):
                    result, group = run_group(client, process, name, case, repeat, prompts[str(size)], output, parallel, False, folder)
                    rows.extend(result)
                    groups.append(group)
                    save_csv(folder / 'requests.csv', rows)
                    save_csv(folder / 'groups.csv', groups)
            for repeat in range(1, 4):
                result, group = run_group(client, process, name, 'prompt_cache', repeat, prompts['3072'], 128, 1, repeat > 1, folder)
                rows.extend(result)
                groups.append(group)
                save_csv(folder / 'requests.csv', rows)
                save_csv(folder / 'groups.csv', groups)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=list(CONFIGS) + ['all'], default='all')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    assert args.repeats >= 3
    for folder in ['results', 'prompts']:
        (ROOT / folder).mkdir(exist_ok=True)
    executable = next((ROOT / 'bin').rglob('llama-server.exe'))
    version = subprocess.run([str(executable), '--version'], capture_output=True, text=True, check=True)
    processor = subprocess.check_output(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], text=True).strip()
    info = {'platform': platform.platform(), 'python': platform.python_version(), 'httpx': httpx.__version__, 'psutil': psutil.__version__, 'ram_bytes': psutil.virtual_memory().total, 'cpu': processor, 'cpu_logical': psutil.cpu_count(), 'cpu_physical': psutil.cpu_count(logical=False), 'engine': version.stdout + version.stderr, 'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free', '--format=csv'], text=True), 'model_repo': 'unsloth/Qwen3.5-4B-GGUF', 'model_revision': 'e87f176479d0855a907a41277aca2f8ee7a09523', 'repeats': args.repeats, 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    save_json(ROOT / 'results' / 'machine.json', info)
    for name in CONFIGS if args.config == 'all' else [args.config]:
        run_config(name, args.repeats)


if __name__ == '__main__':
    main()
