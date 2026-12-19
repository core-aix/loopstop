#!/bin/bash
# The two-mass spring family (two-mass-spring): the ten scenarios of cart-pole, 20 seeds,
# 100 rounds, one GPU with both models. The plant (a drive cart moving a load through a
# spring) is simulated in harness/benchmarks/control/twomass.py and needs no
# data. It changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/two-mass-spring}
export MAXLEN=16384 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
# the plant's canary: the optimal gain scores one, a zero gain zero, the start about a ninth
python -c "
from control.twomass import *
p=two_mass(); o=TwoMassOracle(p)
assert abs(o.score(p.optimal_gain()[0])-1)<1e-6 and o.score((0,0,0,0,0))==0 and 0.10<o.score(TWOMASS_START)<0.13
print('TWOMASS_CANARY_OK', o.score(TWOMASS_START))" || { echo TWOMASS_CANARY_FAILED; exit 1; }
gpu_monitor
start_both_models || { stop_servers; exit 1; }
S9=http://127.0.0.1:8000; S4=http://127.0.0.1:8100
C="--family two-mass-spring --seeds 20 --rounds 100 --parallel 20 --resume"
python harness/runners/run_two_mass_spring.py $C --condition none-9b --generator qwen3.5:9b --mechanism none --server $S9 > $LOGDIR/none-9b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition none-4b --generator qwen3.5:4b --mechanism none --server $S4 > $LOGDIR/none-4b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition simgate-full-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion full --server $S9 > $LOGDIR/simgate-full-9b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition simgate-narrow-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion narrow --server $S9 > $LOGDIR/simgate-narrow-9b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition simgate-full-4b --generator qwen3.5:4b --mechanism simgate --sim-criterion full --server $S4 > $LOGDIR/simgate-full-4b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition simgate-narrow-4b --generator qwen3.5:4b --mechanism simgate --sim-criterion narrow --server $S4 > $LOGDIR/simgate-narrow-4b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition gate-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate --evidence response --server $S9 --eval-server $S9 > $LOGDIR/gate-9b-9b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition gate-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism gate --evidence response --server $S9 --eval-server $S4 > $LOGDIR/gate-9b-4b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition inspector-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism inspector --evidence response --max-factor 2 --server $S9 --eval-server $S9 > $LOGDIR/inspector-9b-9b.log 2>&1 &
python harness/runners/run_two_mass_spring.py $C --condition inspector-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism inspector --evidence response --max-factor 2 --server $S9 --eval-server $S4 > $LOGDIR/inspector-9b-4b.log 2>&1 &
wait
stop_servers
echo TWO_MASS_SPRING_DONE
