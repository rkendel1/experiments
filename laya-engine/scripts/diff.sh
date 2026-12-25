#!/bin/bash
# Full differential of the native engine against recorded oracle output: diff.sh [image]
L=${LAYA:-/home/user/lab/target-engine/release/laya}; O=/home/user/lab/out; I=${1:-/home/user/models/laya-f16.img}; H=$(dirname "$0")
$L render < $O/render.jsonl > $O/render.engine; cmp $O/render.oracle $O/render.engine && echo "RENDER IDENTICAL $(wc -l < $O/render.engine)"
$L tokens $I < $O/tokens.jsonl | tr -d ' ' > $O/tokens.engine; cmp $O/tokens.oracle $O/tokens.engine && echo "TOKENS IDENTICAL $(wc -l < $O/tokens.engine)"
$L $I < $O/requests.jsonl > $O/engine.out; python3 $H/compare.py $O/cases.oracle $O/engine.out
