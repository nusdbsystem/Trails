#!/bin/bash
# Train every model of the tabular search space on one dataset, with the settings of the paper: the training
# results of the benchmark. Run from the repository folder:
#   bash experiments/benchmark/train_models.sh <frappe|uci_diabetes|criteo>
# starts the workers in the background, several on each GPU; each writes its own result and log file to
# experiments/out/. When all are done:
#   python experiments/benchmark/train_models.py --dataset <dataset> --merge
set -e
DS=$1
case $DS in
  frappe)       GPUS=8; PER_GPU=16; BATCH=512;  EPOCHS=20; ITERS=200  ;;
  uci_diabetes) GPUS=8; PER_GPU=4;  BATCH=1024; EPOCHS=40; ITERS=200  ;;
  criteo)       GPUS=9; PER_GPU=6;  BATCH=1024; EPOCHS=10; ITERS=2000 ;;
  *) echo "usage: bash experiments/benchmark/train_models.sh <frappe|uci_diabetes|criteo>"; exit 1 ;;
esac
WORKERS=$((GPUS * PER_GPU))
mkdir -p experiments/out
# the training reads the dataset files as tensors, stored next to them once per dataset
[ -f ../exp_data/data/$DS/decoded_valid_y.pt ] || python model_selection/src/data/libsvm_to_tensors.py --dataset $DS
for ((worker = 0; worker < WORKERS; ++worker)); do
  nohup python experiments/benchmark/train_models.py \
    --dataset=$DS \
    --device=cuda:$((worker / PER_GPU)) \
    --worker_id=$worker \
    --total_workers=$WORKERS \
    --loader.batch_size=$BATCH \
    --loader.workers=0 \
    --refinement.lr=0.001 \
    --refinement.epoch=$EPOCHS \
    --refinement.iter_per_epoch=$ITERS \
    --base_dir=../exp_data/ \
    --result_dir=./experiments/out/ \
    --log_folder=log_train_$DS \
    --log_name=train_models > experiments/out/train_models_${DS}_$worker.out 2>&1 &
  sleep 1
done
echo "$WORKERS workers started on $GPUS GPUs"
