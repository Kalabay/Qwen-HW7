from pathlib import Path
import concurrent.futures
import hashlib
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
REVISION = 'e87f176479d0855a907a41277aca2f8ee7a09523'
ENGINE = 'b12986'
HASHES = {'Qwen3.5-4B-Q4_K_M.gguf': '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4', 'Qwen3.5-4B-Q8_0.gguf': '10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1'}


def download(url, path, size):
    if path.exists() and path.stat().st_size == size:
        return
    parts = ROOT / '.downloads' / (path.name + '.parts')
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 16 * 1024 * 1024
    def get_part(start):
        end = min(size, start + chunk) - 1
        part = parts / str(start)
        for attempt in range(10):
            offset = part.stat().st_size if part.exists() else 0
            if offset == end - start + 1:
                break
            tail = parts / (str(start) + '.tail')
            result = subprocess.run(['curl.exe', '-L', '--fail', '--silent', '--show-error', '--range', f'{start + offset}-{end}', '--connect-timeout', '8', '--max-time', '60', '-o', str(tail), url], capture_output=True)
            if result.returncode not in [0, 18, 28, 56]:
                raise RuntimeError(result.stderr.decode())
            if tail.exists():
                with part.open('ab') as target, tail.open('rb') as source:
                    while data := source.read(1024 * 1024):
                        target.write(data)
                tail.unlink()
        assert part.stat().st_size == end - start + 1
        return part
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        files = list(pool.map(get_part, range(0, size, chunk)))
    with path.open('wb') as output:
        for part in files:
            with part.open('rb') as source:
                while data := source.read(1024 * 1024):
                    output.write(data)
            part.unlink()
    parts.rmdir()


def main():
    for folder in ['models', 'bin', '.downloads']:
        (ROOT / folder).mkdir(exist_ok=True)
    archives = [('cudart-llama-bin-win-cuda-12.4-x64.zip', 391443627), ('llama-b12986-bin-win-cuda-12.4-x64.zip', 375588565)]
    for name, size in archives:
        path = ROOT / '.downloads' / name
        download(f'https://github.com/ggml-org/llama.cpp/releases/download/{ENGINE}/{name}', path, size)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(ROOT / 'bin')
        print('ready', name)
    manifest = []
    for name, size in [('Qwen3.5-4B-Q4_K_M.gguf', 2740937888), ('Qwen3.5-4B-Q8_0.gguf', 4482403488)]:
        path = ROOT / 'models' / name
        url = f'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}/{name}'
        download(url, path, size)
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        assert digest == HASHES[name], 'file checksum mismatch: ' + name
        manifest.append({'file': name, 'bytes': size, 'sha256': digest, 'url': url})
        print('ready', name)
    (ROOT / 'models.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
