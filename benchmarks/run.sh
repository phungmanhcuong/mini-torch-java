#!/bin/bash
# Runs the whole benchmark on this machine and writes benchmarks/results/NAME.jsonl (one line of JSON per case).
#   benchmarks/run.sh NAME [OLD_ENGINE_DIR]
# Needs: java 17+ and mvn on the PATH; python with torch on the PATH. OLD_ENGINE_DIR is a built checkout of
# small-llm-json-cpu's java folder (mvn -q -DskipTests package); without it that engine is left out.
# One engine runs at a time, so they do not take each other's cores.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; OLD=${2:-}
OUT=benchmarks/results/$NAME.jsonl
JAVA="java -Xmx8g --add-modules jdk.incubator.vector"
mvn -B -q -DskipTests compile
mkdir -p target/bench
javac -d target/bench -cp target/classes benchmarks/java/bench/Timer.java benchmarks/java/bench/Bench.java
python - > "$OUT" <<PY
import json, os, platform, subprocess, torch
lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout if os.path.exists("/proc/cpuinfo") else ""
cpu = next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name")), platform.processor())
java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0]
print(json.dumps({"machine": {"name": "$NAME", "system": platform.system() + " " + platform.machine(), "cpu": cpu,
                              "cores": os.cpu_count(), "java": java, "torch": torch.__version__,
                              "torch_threads_default": torch.get_num_threads(),
                              "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}}))
PY
for threads in 1 8; do
  # The 1-thread runs are held to one core where the system can do that (Linux: taskset). Otherwise PyTorch's
  # Linear and Conv2d layers still use several cores, whatever torch.set_num_threads says.
  ONE=""
  if [ "$threads" = 1 ] && command -v taskset > /dev/null; then ONE="taskset -c ${BENCH_CORE:-2}"; fi
  $ONE $JAVA -cp target/classes:target/bench bench.Bench $threads >> "$OUT" 2> >(grep -v incubator >&2)
  $ONE python benchmarks/bench_torch.py $threads >> "$OUT"
  if [ -n "$OLD" ]; then
    javac -d target/bench-old -cp "$OLD/math/target/classes:$OLD/llm/target/classes" benchmarks/java/bench/Timer.java benchmarks/java/bench/OldEngineBench.java
    $ONE $JAVA -cp "$OLD/math/target/classes:$OLD/llm/target/classes:target/bench-old" bench.OldEngineBench $threads >> "$OUT" 2> >(grep -v incubator >&2)
  fi
done
echo "BENCH DONE $(wc -l < "$OUT") lines in $OUT"
