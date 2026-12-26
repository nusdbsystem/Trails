use pgrx::prelude::*;
pgrx::pg_module_magic!();
use serde_json::json;

pub mod bindings;
extern crate serde_derive;

// Model selection. Every UDF hands its arguments as a JSON task to the Python function of the same name in
// model_selection/pg_interface.py and returns its JSON answer.
// The first argument of every UDF is the dataset (frappe, uci_diabetes or criteo), the last one the
// configuration file (model_selection/config/trails.ini). A mini-batch is the rows as JSON, every column a
// string in libsvm coding.
#[cfg(feature = "python")]
use crate::bindings::ms;

// the time to score one model
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "profiling_filtering_phase")]
pub fn profiling_filtering_phase(dataset: String, mini_batch: String, config_file: String) -> String {
    ms::call("profiling_filtering_phase", json!({
        "dataset": dataset, "mini_batch": mini_batch, "config_file": config_file}))
}

// the time to train one model for one epoch
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "profiling_refinement_phase")]
pub fn profiling_refinement_phase(dataset: String, mini_batch: String, config_file: String) -> String {
    ms::call("profiling_refinement_phase", json!({
        "dataset": dataset, "mini_batch": mini_batch, "config_file": config_file}))
}

// N, K and U for a time budget
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "coordinator")]
pub fn coordinator(dataset: String, time_score: String, time_train: String, time_budget: String,
                   only_filtering: bool, config_file: String) -> String {
    ms::call("coordinator", json!({
        "dataset": dataset,
        "budget": time_budget,
        "score_time_per_model": time_score,
        "train_time_per_epoch": time_train,
        "only_filtering": only_filtering.to_string(),
        "config_file": config_file}))
}

// the filtering phase: scores N models and answers the K best
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "filtering_phase")]
pub fn filtering_phase(dataset: String, mini_batch: String, n: i32, k: i32, config_file: String) -> String {
    ms::call("filtering_phase", json!({
        "dataset": dataset, "mini_batch": mini_batch, "n": n.to_string(), "k": k.to_string(),
        "config_file": config_file}))
}

// model selection from end to end, all of it in the UDF: for a time budget, or for given N and K.
// mini_batch holds the rows to score and train on, valid_batch the rows the trained models are validated on.
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "model_selection")]
pub fn model_selection(dataset: String, mini_batch: String, valid_batch: String, time_budget: String,
                       config_file: String) -> String {
    ms::call("model_selection", json!({
        "dataset": dataset, "mini_batch": mini_batch, "valid_batch": valid_batch, "budget": time_budget,
        "config_file": config_file}))
}

#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "model_selection_workloads")]
pub fn model_selection_workloads(dataset: String, mini_batch: String, valid_batch: String, n: i32, k: i32,
                                 config_file: String) -> String {
    ms::call("model_selection_workloads", json!({
        "dataset": dataset, "mini_batch": mini_batch, "valid_batch": valid_batch,
        "n": n.to_string(), "k": k.to_string(), "config_file": config_file}))
}

// the same two, with the filtering phase in the UDF and the refinement phase on the GPU server
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "model_selection_trails")]
pub fn model_selection_trails(dataset: String, mini_batch: String, time_budget: String, config_file: String) -> String {
    ms::call("model_selection_trails", json!({
        "dataset": dataset, "mini_batch": mini_batch, "budget": time_budget, "config_file": config_file}))
}

#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "model_selection_trails_workloads")]
pub fn model_selection_trails_workloads(dataset: String, mini_batch: String, n: i32, k: i32,
                                        config_file: String) -> String {
    ms::call("model_selection_trails_workloads", json!({
        "dataset": dataset, "mini_batch": mini_batch, "n": n.to_string(), "k": k.to_string(),
        "config_file": config_file}))
}

// Figure 11: the filtering phase with its times recorded; the rows are read through SPI
#[cfg(feature = "python")]
#[pg_extern(immutable, parallel_safe, name = "benchmark_filtering_latency_in_db")]
pub fn benchmark_filtering_latency_in_db(
    dataset: String, explore_models: i32, batch_size: i32, config_file: String) -> String {
    ms::benchmark_filtering_latency_in_db(&dataset, explore_models, batch_size, &config_file)
}
