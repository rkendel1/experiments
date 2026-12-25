#!/bin/bash
# The full corpus through the WebAssembly module in 3 processes, then compared with the oracle.
O=/home/user/lab/out; W=/home/user/lab/laya_engine.wasm; H=$(cd "$(dirname "$0")/.."; pwd)
for i in 0 1 2; do awk "NR%3==$i" $O/requests.jsonl | node $H/hosts/node.mjs $W /home/user/models/laya-f16.img ram > $O/w$i 2> $O/w$i.err & done; wait
python3 - <<'P'
O='/home/user/lab/out/'; s=[open(O+f'w{i}').read().split('\n')[:-1] for i in range(3)]; it=[iter(x) for x in s]
open(O+'wasm.out','w').write(''.join(next(it[n%3])+'\n' for n in range(1,sum(map(len,s))+1)))
P
python3 $H/scripts/compare.py $O/cases.oracle $O/wasm.out; cat $O/w?.err
