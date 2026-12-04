from pathlib import Path
import csv
import json
import statistics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    index = int(position)
    if index == len(values) - 1:
        return values[index]
    return values[index] + (values[index + 1] - values[index]) * (position - index)


def main():
    requests = []
    groups = []
    summary = []
    cache = []
    memory = []
    for config in ['cpu_q4', 'gpu_q4', 'gpu_q8']:
        rows = read(RESULTS / config / 'requests.csv')
        batches = read(RESULTS / config / 'groups.csv')
        expected = {'base': (100, 128, 1), 'long_input': (3072, 128, 1), 'long_output': (100, 512, 1), 'parallel_2': (100, 128, 2), 'parallel_3': (100, 128, 3), 'prompt_cache': (3072, 128, 1)}
        for row in rows:
            assert tuple(int(row[key]) for key in ['input_tokens', 'output_tokens', 'parallel']) == expected[row['case']]
            assert float(row['latency_ms']) >= float(row['ttft_ms']) > 0
            assert abs(float(row['output_tps']) * float(row['tpot_ms']) - 1000) < 0.001
            if row['case'] != 'prompt_cache' or row['repeat'] == '1':
                assert int(row['server_prompt_tokens']) == int(row['input_tokens'])
        for batch in batches:
            same = [row for row in rows if row['case'] == batch['case'] and row['repeat'] == batch['repeat']]
            assert max(float(row['started_unix']) for row in same) < min(float(row['finished_unix']) for row in same)
            elapsed = max(float(row['finished_unix']) for row in same) - min(float(row['started_unix']) for row in same)
            batch['request_wall_ms'] = elapsed * 1000
            batch['throughput_tps'] = sum(int(row['output_tokens']) for row in same) / elapsed
        write(RESULTS / config / 'groups.csv', batches)
        assert len([row for row in rows if row['case'] == 'prompt_cache']) == 3
        requests.extend(rows)
        groups.extend(batches)
        for case in ['base', 'long_input', 'long_output', 'parallel_2', 'parallel_3']:
            selected = [row for row in rows if row['case'] == case]
            selected_batches = [row for row in batches if row['case'] == case]
            assert len(selected_batches) >= 3
            assert len(selected) == len(selected_batches) * int(selected[0]['parallel'])
            row = {key: selected[0][key] for key in ['config', 'case', 'input_tokens', 'output_tokens', 'parallel']}
            row.update(repeats=len(selected_batches), requests=len(selected))
            for metric in ['ttft_ms', 'tpot_ms', 'latency_ms', 'output_tps', 'end_to_end_tps']:
                values = [float(item[metric]) for item in selected]
                row[metric + '_mean'] = statistics.mean(values)
                row[metric + '_median'] = statistics.median(values)
            for metric in ['latency_ms', 'ttft_ms']:
                values = [float(item[metric]) for item in selected]
                row[metric + '_p50'] = percentile(values, 0.5)
                row[metric + '_p95'] = percentile(values, 0.95)
            for metric in ['throughput_tps', 'rss_peak_mib']:
                values = [float(item[metric]) for item in selected_batches]
                row[metric + '_mean'] = statistics.mean(values)
                row[metric + '_median'] = statistics.median(values)
            summary.append(row)
            if case in ['base', 'long_input']:
                memory.append({key: row[key] for key in ['config', 'case', 'input_tokens', 'rss_peak_mib_mean', 'rss_peak_mib_median']})
        for row in rows:
            if row['case'] == 'prompt_cache':
                cache.append({key: row[key] for key in ['config', 'repeat', 'input_tokens', 'server_prompt_tokens', 'server_prompt_ms', 'tokens_cached', 'ttft_ms', 'latency_ms', 'output_tps']})
    write(RESULTS / 'requests.csv', requests)
    write(RESULTS / 'groups.csv', groups)
    write(RESULTS / 'summary.csv', summary)
    write(RESULTS / 'cache.csv', cache)
    write(RESULTS / 'memory.csv', memory)
    (RESULTS / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('tables ready', len(summary), 'rows', len(requests), 'requests')


if __name__ == '__main__':
    main()
