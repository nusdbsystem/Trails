use crate::bindings::ml_register::{call_python, PY_MODULE};
use pgrx::prelude::*;
use serde_json::json;
use std::time::Instant;

/*
 Calls one function of model_selection/pg_interface.py. Task and answer are JSON.
 */
pub fn call(function: &str, task: serde_json::Value) -> String {
    call_python(&PY_MODULE, function, &task.to_string(), None)
}

fn failed(answer: &str) -> bool {
    answer.contains("\"Errored\"")
}

/*
 The batches are read in ascending order of id. After this id the reading starts again at the first row;
 reading outside the database does the same (FilteringEvaluator._retrievel_from_db_sql).
 */
const LAST_ROW_USED: i32 = 80000;

/*
 Decodes the rows of the query that SPI has just run into `batch`, one row of f32 per sample: the label,
 then feature id and value of every feature column (text "id:value"). The table has the columns
 id, label, feature columns. Returns the number of rows and the id of the last one.

 Each tuple is taken apart once with heap_deform_tuple. Asking SPI for one column at a time walks through
 the tuple again for every column, because the columns before it are of variable length.
 */
unsafe fn decode_rows(batch: &mut Vec<f32>) -> (usize, i32) {
    batch.clear();
    let table = pg_sys::SPI_tuptable;
    let rows = pg_sys::SPI_processed as usize;
    if table.is_null() || rows == 0 {
        return (0, 0);
    }
    let tupdesc = (*table).tupdesc;
    let columns = (*tupdesc).natts as usize;
    let mut values = vec![pg_sys::Datum::from(0usize); columns];
    let mut nulls = vec![false; columns];
    let mut last_id = 0;
    for &tuple in std::slice::from_raw_parts((*table).vals, rows) {
        pg_sys::heap_deform_tuple(tuple, tupdesc, values.as_mut_ptr(), nulls.as_mut_ptr());
        last_id = i32::from_datum(values[0], nulls[0]).expect("id is NULL");
        batch.push(i32::from_datum(values[1], nulls[1]).expect("label is NULL") as f32);
        for column in 2..columns {
            let cell = <&str>::from_datum(values[column], nulls[column]).expect("a feature is NULL");
            let (id, value) = cell.split_once(':').expect("a feature is not id:value");
            batch.push(id.parse::<f32>().expect("a feature id is not a number"));
            batch.push(value.parse::<f32>().expect("a feature value is not a number"));
        }
    }
    // SPI keeps the rows of every query until the connection is closed if they are not freed
    pg_sys::SPI_freetuptable(table);
    (rows, last_id)
}

/*
 Filtering phase inside PostgreSQL with its times recorded (Figure 11). For every model, one batch of rows is
 read through SPI and decoded here, and Python builds the next model and scores it on the batch. The state of
 the run (search space, embedding cache, recorded times) is kept by Python in the database session:
 in_db_filtering_begin creates it, in_db_filtering_end writes the times to the result folder of the config file.
 */
pub fn benchmark_filtering_latency_in_db(
    dataset: &str,
    explore_models: i32,
    batch_size: i32,
    config_file: &str,
) -> String {
    let task = json!({"dataset": dataset, "config_file": config_file, "rows": batch_size}).to_string();

    // what a call into Python costs, measured with a function that does nothing
    let begin = Instant::now();
    for _ in 0..5000 {
        call_python(&PY_MODULE, "measure_call_overheads", &task, None);
    }
    let call_time = begin.elapsed().as_secs_f64();

    let begin = Instant::now();
    let mut answer = call_python(&PY_MODULE, "in_db_filtering_begin", &task, None);
    if failed(&answer) {
        return answer;
    }

    // planned once, run for every model
    let query = format!(
        "SELECT * FROM {}_train WHERE id > $1 ORDER BY id ASC LIMIT {}",
        dataset, batch_size
    );
    let run: Result<String, pgrx::spi::Error> = Spi::connect(|client| {
        let statement = client.prepare(&query, Some(vec![PgBuiltInOids::INT4OID.oid()]))?;
        let mut answer = String::new();
        let mut batch: Vec<f32> = Vec::new();
        let mut last_id: i32 = 0;
        for _ in 0..explore_models {
            // 1. one batch through SPI, decoded
            let begin = Instant::now();
            client.select(&statement, None, Some(vec![last_id.into_datum()]))?;
            let (rows, id) = unsafe { decode_rows(&mut batch) };
            let spi_seconds = begin.elapsed().as_secs_f64();
            if rows == 0 {
                return Ok(json!({"Errored": format!("no rows after id {}", last_id)}).to_string());
            }
            last_id = if id > LAST_ROW_USED { 0 } else { id };

            // 2. the next model is built and scored on it in Python
            let bytes = unsafe { std::slice::from_raw_parts(batch.as_ptr() as *const u8, batch.len() * 4) };
            let task = json!({
                "dataset": dataset, "config_file": config_file, "rows": rows, "spi_seconds": spi_seconds})
            .to_string();
            answer = call_python(&PY_MODULE, "in_db_filtering_score", &task, Some(bytes));
            if failed(&answer) {
                break;
            }
        }
        Ok(answer)
    });
    answer = match run {
        Ok(answer) => answer,
        Err(e) => json!({"Errored": e.to_string()}).to_string(),
    };
    if failed(&answer) {
        return answer;
    }
    let overall_time = begin.elapsed().as_secs_f64();

    answer = call_python(&PY_MODULE, "in_db_filtering_end", &task, None);
    if failed(&answer) {
        return answer;
    }
    json!({"overall time usage": overall_time.to_string(), "call_time": call_time.to_string()}).to_string()
}
