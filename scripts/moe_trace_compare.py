"""Compare MoE routing traces (MCT1) of two models: concentration and LRU hit rate.

Usage: python moe_trace_compare.py trace_a.mct trace_b.mct [slots] [expert_mib]
"""
import struct, sys, collections

def read_header(f):
    assert f.read(4) == b'MCT1'
    n_layer, n_used, n_group = struct.unpack('<III', f.read(12))
    groups = []
    for _ in range(n_group):
        gid, n_expert, n_layers = struct.unpack('<III', f.read(12))
        layers = struct.unpack('<%dI' % n_layers, f.read(4*n_layers))
        split, split_sum = struct.unpack('<dd', f.read(16))
        host, dev, align = struct.unpack('<QQQ', f.read(24))
        n_t = struct.unpack('<I', f.read(4))[0]
        sizes = struct.unpack('<%dQ' % n_t, f.read(8*n_t))
        groups.append(dict(id=gid, n_expert=n_expert, layers=layers, sizes=sizes))
    return n_layer, n_used, groups

def read_records(f):
    data = f.read()
    recs = []
    i = 0
    while i + 12 <= len(data):
        il, n_used, n_ids = struct.unpack_from('<iii', data, i)
        i += 12
        if i + 4*n_ids > len(data):   # the process was killed mid-write
            break
        ids = struct.unpack_from('<%di' % n_ids, data, i)
        i += 4*n_ids
        recs.append((il, n_used, ids))
    return recs

def lru_hit(steps, n_slots):
    cache = collections.OrderedDict()
    hit = tot = 0
    for step in steps:
        for k in step:
            tot += 1
            if k in cache:
                hit += 1
                cache.move_to_end(k)
            else:
                cache[k] = 1
                if len(cache) > n_slots:
                    cache.popitem(last=False)
    return hit/tot, tot

def analyze(path, n_slots, expert_mib):
    with open(path,'rb') as f:
        n_layer, n_used, groups = read_header(f)
        recs = read_records(f)
    print('== %s ==' % path)
    print('layers %d, experts/layer %d, used/token %d, records %d' %
          (n_layer, groups[0]['n_expert'], n_used, len(recs)))

    # records arrive layer 0..N-1; each carries n_ids = n_tokens * n_used experts
    steps = []
    pending = {}
    n_tok = 0
    for il, nu, ids in recs:
        chunks = [ids[j:j+nu] for j in range(0, len(ids), nu)]
        pending[il] = chunks
        n_tok = len(chunks)
        if len(pending) == n_layer:
            for t in range(n_tok):
                steps.append([('L%d' % l, e) for l in range(n_layer)
                              for e in (pending[l][t] if t < len(pending[l]) else [])])
            pending = {}
    print('decode steps: %d, lookups per step: %d' % (len(steps), len(steps[0]) if steps else 0))

    flat = [k for s in steps for k in s]
    cnt = collections.Counter(flat)
    total = len(flat)
    per_layer = collections.defaultdict(set)
    for (l, e) in cnt:
        per_layer[l].add(e)
    vals = sorted(len(v) for v in per_layer.values())
    print('distinct experts used per layer: median %d, min %d, max %d (of %d)' %
          (vals[len(vals)//2], vals[0], vals[-1], groups[0]['n_expert']))

    cum = 0
    targets = [0.5, 0.8, 0.9, 0.95]
    ti = 0
    npairs = n_layer*groups[0]['n_expert']
    for rank, (k, c) in enumerate(cnt.most_common(), 1):
        cum += c
        while ti < len(targets) and cum/total >= targets[ti]:
            print('  top %5d pairs (%.1f%% of %d) cover %.0f%% of lookups' %
                  (rank, 100*rank/npairs, npairs, 100*targets[ti]))
            ti += 1

    ov = []
    for a, b in zip(steps, steps[1:]):
        da, db = collections.defaultdict(set), collections.defaultdict(set)
        for l, e in a: da[l].add(e)
        for l, e in b: db[l].add(e)
        for l in da:
            ov.append(len(da[l] & db[l]) / len(da[l]))
    print('consecutive-token overlap within a layer: mean %.1f%%, min %.1f%%, max %.1f%%' %
          (100*sum(ov)/len(ov), 100*min(ov), 100*max(ov)))

    h, t = lru_hit(steps, n_slots)
    print('simulated global LRU, %d slots (~%.0f MB of experts, %.0f MB per slot): hit %.1f%%'
          % (n_slots, n_slots*expert_mib, expert_mib, 100*h))
    static = sum(c for _, c in cnt.most_common(n_slots))/total
    print('oracle static top-%d pairs: %.1f%%' % (n_slots, 100*static))
    print()

if __name__ == '__main__':
    a, b = sys.argv[1], sys.argv[2]
    slots = int(sys.argv[3]) if len(sys.argv) > 3 else 2730
    expert = float(sys.argv[4]) if len(sys.argv) > 4 else 1.77
    analyze(a, slots, expert)
    analyze(b, slots, expert)
