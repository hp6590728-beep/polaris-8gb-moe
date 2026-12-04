"""Read a GGUF header and print architecture keys plus router-related tensor names.

Only the header is read; tensor data is skipped. Used to compare the routing
design of two models without loading either one.
"""
import struct, sys, json

SCALAR = {0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),
          6:('f',4),7:('?',1),10:('Q',8),11:('q',8),12:('d',8)}

def rd(f, fmt, size):
    b = f.read(size)
    if len(b) != size:
        raise EOFError
    return struct.unpack('<'+fmt, b)[0]

def rd_str(f):
    n = rd(f,'Q',8)
    return f.read(n).decode('utf-8', 'replace')

def rd_val(f, t):
    if t in SCALAR:
        fmt,size = SCALAR[t]; return rd(f,fmt,size)
    if t == 8:
        return rd_str(f)
    if t == 9:
        et = rd(f,'I',4); n = rd(f,'Q',8)
        return [rd_val(f, et) for _ in range(n)]
    raise ValueError('type %d' % t)

def main(path):
    with open(path,'rb') as f:
        if f.read(4) != b'GGUF':
            raise SystemExit('not a gguf')
        ver = rd(f,'I',4); nt = rd(f,'Q',8); nkv = rd(f,'Q',8)
        kv = {}
        for _ in range(nkv):
            k = rd_str(f); t = rd(f,'I',4); kv[k] = rd_val(f,t)
        tensors = []
        for _ in range(nt):
            name = rd_str(f)
            nd = rd(f,'I',4)
            dims = [rd(f,'Q',8) for _ in range(nd)]
            tt = rd(f,'I',4); off = rd(f,'Q',8)
            tensors.append((name, dims, tt))
    print('== %s ==' % path)
    print('version %d, %d tensors, %d kv' % (ver, nt, nkv))
    for k in sorted(kv):
        if any(s in k for s in ('block_count','expert','head','embedding','rope','context','attention','ssm','linear','conv','state','full_attention','layer_types')):
            v = kv[k]
            if isinstance(v, list) and len(v) > 12:
                v = '%s...(%d)' % (v[:6], len(v))
            print('  %-40s %s' % (k, v))
    print('-- router / expert tensors --')
    for name, dims, tt in tensors:
        if 'inp' in name or 'exps' in name or 'router' in name or 'gate' in name and 'ffn' in name:
            print('  %-42s %s type=%d' % (name, dims, tt))
    # layer type histogram
    print('-- layer type histogram --')
    for k,v in kv.items():
        if k.endswith('layer_types') and isinstance(v,list):
            from collections import Counter
            print('  %s: %s' % (k, dict(Counter(v))))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('usage: gguf_probe.py <model.gguf> [more.gguf ...]')
    for p in sys.argv[1:]:
        main(p)
