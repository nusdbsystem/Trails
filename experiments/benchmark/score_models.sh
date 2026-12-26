#!/bin/bash
# Score the models of a search space on one dataset with the two metrics of JacFlow, with the settings of the
# paper: the score tables of the benchmark. Run from the repository folder:
#   bash experiments/benchmark/score_models.sh <frappe|uci_diabetes|criteo|cifar10|cifar100|ImageNet16-120>
# Runs in the background on the CPU and writes experiments/out/score_<space>_<dataset>_batch_size_32_cpu.npz;
# a run that was interrupted continues from that file.
set -e
DS=$1
case $DS in
  # the tabular search space: all 160,000 models, on Criteo all 10,000
  frappe|uci_diabetes) OPTIONS="--filtering.tfmem=synflow,nas_wot --filtering.models_explore=159999"; PASSES=1 ;;
  criteo)              OPTIONS="--filtering.tfmem=synflow,nas_wot --filtering.models_explore=9999";   PASSES=1 ;;
  # NAS-Bench-201 (its file is expected in ../exp_data/data/): 1,200 models at a time, four times
  cifar10|cifar100|ImageNet16-120)
                       OPTIONS="--filtering.tfmem=jacflow --filtering.models_explore=1200 --is_simulate=False"; PASSES=4 ;;
  *) echo "usage: bash experiments/benchmark/score_models.sh <dataset>"; exit 1 ;;
esac
mkdir -p experiments/out
nohup bash -c "for pass in \$(seq $PASSES); do python experiments/benchmark/score_models.py \
  --dataset=$DS $OPTIONS \
  --device=cpu \
  --loader.batch_size=32 \
  --loader.workers=0 \
  --base_dir=../exp_data/ \
  --result_dir=./experiments/out/ \
  --log_folder=log_score_$DS \
  --log_name=score_models; done" > experiments/out/score_models_$DS.out 2>&1 &
echo "started; output in experiments/out/score_models_$DS.out"
