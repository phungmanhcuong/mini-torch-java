#!/bin/sh
# Runs one example: ./run.sh FitLine | Xor | Digits [file to save the weights in] | TrainLoop [checkpoint file]
# (builds the code first when needed)
cd "$(dirname "$0")" || exit 1
[ -d target/classes ] || mvn -q -DskipTests compile || exit 1
example="${1:-Digits}"
[ $# -gt 0 ] && shift
# The two -XX switches make matrix products about 10% faster (docs/benchmarks.md, "Java switches that matter").
exec java -XX:ObjectAlignmentInBytes=16 -XX:LoopUnrollLimit=400 --add-modules jdk.incubator.vector \
     -cp target/classes "minitorch.examples.$example" "$@"
